#####
##### The substeps of a split-explicit free surface on all six panels at once
#####
##### The barotropic state of the six panels is copied to arrays with a panel index and one halo point. One kernel then
##### advances all panels, so a substep needs four launches: exchange the halo of η, advance U and V, exchange their halos,
##### advance η. The result is that of `barotropic_substep!` for `ForwardBackwardScheme()` with halos filled at every substep,
##### to roundoff.
#####
##### The divergence of the seven-face fluxes through the four faces of a cell reads six values of U and six of V. Their
##### weights are combined beforehand. The operator is linear and constant in time, so the time average of the fluxes is
##### computed once, from the average of U and V.
#####

module BarotropicSolvers

using KernelAbstractions: @kernel, @index

using Oceananigans.Architectures: CPU, architecture, convert_to_device, device, on_architecture
using Oceananigans.Forcings: zeroforcing
using Oceananigans.Grids: Center, Face, static_column_depthᶜᶠᵃ, static_column_depthᶠᶜᵃ
using Oceananigans.Operators
using Oceananigans.Utils: getregion

using ..PanelExchanges: exchange!, panel_exchange, halo_sources

struct BarotropicSolver{A, S, C, D, W, E, X}
    η :: A                    # (N+2) × (N+2) × 6, with one halo point
    U :: S                    # (N+2) × (N+2) × 6 × 2, for U and V
    U̅ :: S                    # averages with the averaging and with the transport weights
    Ũ :: S
    η̅ :: A
    slow_forcing :: C         # N × N × 6 × 2, constant in the substeps
    gradient :: C             # N × N × 6 × 2: depth over spacing
    divergence :: D           # N × N × 6 × 12
    flux_weights :: W         # those of the `StarVolumeFlux`, per panel
    displacement_halos :: E   # copies between points of `η`, and between points of `U`
    transport_halos :: E
    displacement_exchange :: X
    transport_exchange :: X
end

const vector_locations = ((Face, Center), (Center, Face))
const center_location = ((Center, Center),)

# Copies within an array of size (N+2, N+2, 6, number of fields)
function flat_copies(grid, locations)
    N = size(getregion(grid, 1), 1)
    index = LinearIndices((N + 2, N + 2, 6, length(locations)))
    entries = halo_sources(grid, locations; rings = 1)
    points = zeros(Int32, 2, length(entries))
    signs = zeros(eltype(grid), length(entries))
    for (q, ((i, j, p, n), (iˢ, jˢ, pˢ, nˢ), s)) in enumerate(entries)
        points[:, q] .= (index[i + 1, j + 1, p, n], index[iˢ + 1, jˢ + 1, pˢ, nˢ])
        signs[q] = s
    end
    arch = architecture(grid)
    return (points = on_architecture(arch, points), signs = on_architecture(arch, signs))
end

function BarotropicSolver(grid, flux_weights, displacement_exchange, transport_exchange)
    arch = architecture(grid)
    FT = eltype(grid)
    N = size(getregion(grid, 1), 1)
    gradient = zeros(FT, N, N, 6, 2)
    divergence = zeros(FT, N, N, 6, 12)

    for p in 1:6
        g = on_architecture(CPU(), getregion(grid, p))
        wu, wv = map(Array, flux_weights[p])
        for j in 1:N, i in 1:N
            gradient[i, j, p, 1] = static_column_depthᶠᶜᵃ(i, j, g) * Δx⁻¹ᶠᶜᶜ(i, j, 1, g)
            gradient[i, j, p, 2] = static_column_depthᶜᶠᵃ(i, j, g) * Δy⁻¹ᶜᶠᶜ(i, j, 1, g)

            a = zeros(2, 3)   # of U[i+m-1, j+n-2]
            b = zeros(3, 2)   # of V[i+m-2, j+n-1]
            for (m, s) in ((1, -1), (2, 1))
                w = view(wu, :, i + m - 1, j) .* (s * Δyᶠᶜᶜ(i + m - 1, j, 1, g))
                a[m, 2] += w[1]; a[m, 1] += w[2]; a[m, 3] += w[3]
                b[m, 1] += w[4]; b[m+1, 1] += w[5]; b[m, 2] += w[6]; b[m+1, 2] += w[7]
                w = view(wv, :, i, j + m - 1) .* (s * Δxᶜᶠᶜ(i, j + m - 1, 1, g))
                b[2, m] += w[1]; b[1, m] += w[2]; b[3, m] += w[3]
                a[1, m] += w[4]; a[1, m+1] += w[5]; a[2, m] += w[6]; a[2, m+1] += w[7]
            end
            divergence[i, j, p, 1:6] .= vec(a) .* Az⁻¹ᶜᶜᶜ(i, j, 1, g)
            divergence[i, j, p, 7:12] .= vec(b) .* Az⁻¹ᶜᶜᶜ(i, j, 1, g)
        end
    end

    state(n...) = on_architecture(arch, zeros(FT, N + 2, N + 2, 6, n...))
    return BarotropicSolver(state(), state(2), state(2), state(2), state(), on_architecture(arch, zeros(FT, N, N, 6, 2)),
                            on_architecture(arch, gradient), on_architecture(arch, divergence), flux_weights,
                            flat_copies(grid, center_location), flat_copies(grid, vector_locations),
                            displacement_exchange, transport_exchange)
end

#####
##### Kernels
#####

@kernel function _copy_halos!(q, points, signs)
    n = @index(Global, Linear)
    @inbounds q[points[1, n]] = signs[n] * q[points[2, n]]
end

@kernel function _load_panel!(η, U, U̅, Ũ, η̅, slow_forcing, p, k_top, ηᵖ, Uᵖ, Vᵖ, Gᵁ, Gⱽ)
    i, j = @index(Global, NTuple)
    @inbounds begin
        η[i+1, j+1, p] = ηᵖ[i, j, k_top]
        U[i+1, j+1, p, 1] = Uᵖ[i, j, 1]
        U[i+1, j+1, p, 2] = Vᵖ[i, j, 1]
        η̅[i+1, j+1, p] = 0
        for n in 1:2
            U̅[i+1, j+1, p, n] = 0
            Ũ[i+1, j+1, p, n] = 0
        end
        slow_forcing[i, j, p, 1] = Gᵁ[i, j, 1]
        slow_forcing[i, j, p, 2] = Gⱽ[i, j, 1]
    end
end

# U̅ averages the new transports, and Ũ those that advance η, which are the same
@kernel function _advance_transports!(U, U̅, Ũ, η, G, gradient, gΔτ, Δτ, averaging_weight, transport_weight)
    i, j, p = @index(Global, NTuple)
    @inbounds begin
        ηᶜ = η[i+1, j+1, p]
        δx = ηᶜ - η[i, j+1, p]
        δy = ηᶜ - η[i+1, j, p]
        Uⁿ = U[i+1, j+1, p, 1] - gΔτ * gradient[i, j, p, 1] * δx + Δτ * G[i, j, p, 1]
        Vⁿ = U[i+1, j+1, p, 2] - gΔτ * gradient[i, j, p, 2] * δy + Δτ * G[i, j, p, 2]
        U[i+1, j+1, p, 1] = Uⁿ
        U[i+1, j+1, p, 2] = Vⁿ
        U̅[i+1, j+1, p, 1] += averaging_weight * Uⁿ
        U̅[i+1, j+1, p, 2] += averaging_weight * Vⁿ
        Ũ[i+1, j+1, p, 1] += transport_weight * Uⁿ
        Ũ[i+1, j+1, p, 2] += transport_weight * Vⁿ
    end
end

@kernel function _advance_displacement!(η, η̅, U, D, Δτ, averaging_weight)
    i, j, p = @index(Global, NTuple)
    @inbounds begin
        δ = D[i, j, p, 1] * U[i+1, j,   p, 1] + D[i, j, p, 2] * U[i+2, j,   p, 1] +
            D[i, j, p, 3] * U[i+1, j+1, p, 1] + D[i, j, p, 4] * U[i+2, j+1, p, 1] +
            D[i, j, p, 5] * U[i+1, j+2, p, 1] + D[i, j, p, 6] * U[i+2, j+2, p, 1] +
            D[i, j, p, 7]  * U[i, j+1, p, 2] + D[i, j, p, 8]  * U[i+1, j+1, p, 2] + D[i, j, p, 9]  * U[i+2, j+1, p, 2] +
            D[i, j, p, 10] * U[i, j+2, p, 2] + D[i, j, p, 11] * U[i+1, j+2, p, 2] + D[i, j, p, 12] * U[i+2, j+2, p, 2]
        ηⁿ = η[i+1, j+1, p] - Δτ * δ
        η[i+1, j+1, p] = ηⁿ
        η̅[i+1, j+1, p] += averaging_weight * ηⁿ
    end
end

@kernel function _store_panel!(ηᵖ, Uᵖ, Vᵖ, η̅ᵖ, U̅ᵖ, V̅ᵖ, Ũᵖ, Ṽᵖ, η̅, U̅, Ũ, wu, wv, p, k_top)
    i, j = @index(Global, NTuple)
    @inbounds begin
        ηᵖ[i, j, k_top] = η̅ᵖ[i, j, k_top] = η̅[i+1, j+1, p]
        Uᵖ[i, j, 1] = U̅ᵖ[i, j, 1] = U̅[i+1, j+1, p, 1]
        Vᵖ[i, j, 1] = V̅ᵖ[i, j, 1] = U̅[i+1, j+1, p, 2]
        u(m, n) = Ũ[i+m+1, j+n+1, p, 1]
        v(m, n) = Ũ[i+m+1, j+n+1, p, 2]
        Ũᵖ[i, j, 1] = wu[1, i, j] * u(0, 0) + wu[2, i, j] * u(0, -1) + wu[3, i, j] * u(0, 1) +
                      wu[4, i, j] * v(-1, 0) + wu[5, i, j] * v(0, 0) + wu[6, i, j] * v(-1, 1) + wu[7, i, j] * v(0, 1)
        Ṽᵖ[i, j, 1] = wv[1, i, j] * v(0, 0) + wv[2, i, j] * v(-1, 0) + wv[3, i, j] * v(1, 0) +
                      wv[4, i, j] * u(0, -1) + wv[5, i, j] * u(0, 0) + wv[6, i, j] * u(1, -1) + wv[7, i, j] * u(1, 0)
    end
end

#####
##### The solve
#####

# Only the default forcing of the free surface
supports_forcing(F) = F === zeroforcing
supports_forcing(F::Returns) = iszero(F.value)

"""
    solve_barotropic!(solver, state, filtered_state, initial_state, (Gᵁ, Gⱽ), g, Δτ, weights, transport_weights)

Advance the barotropic state from `initial_state = (η, U, V)` through all substeps of size `Δτ`, and store the averages in
`state` and `filtered_state`, with their halos.
"""
function solve_barotropic!(solver, state, filtered_state, initial_state, (Gᵁ, Gⱽ), g, Δτ, weights, transport_weights)
    grid = state.η.grid
    arch = architecture(grid)
    dev = device(arch)
    N, _, Nz = size(getregion(grid, 1))
    FT = eltype(grid)
    Δτ = convert(FT, Δτ)
    (; η, U, U̅, Ũ, η̅, slow_forcing, gradient, divergence, displacement_halos, transport_halos) = solver

    load! = _load_panel!(dev, (32, 8), (N, N))
    for p in 1:6
        r(field) = getregion(field, p)
        load!(convert_to_device(arch, (η, U, U̅, Ũ, η̅, slow_forcing, p, Nz + 1, map(r, initial_state)..., r(Gᵁ), r(Gⱽ)))...)
    end

    advance_transports! = _advance_transports!(dev, (32, 8, 1), (N, N, 6))
    advance_displacement! = _advance_displacement!(dev, (32, 8, 1), (N, N, 6))
    copy_displacement! = _copy_halos!(dev, 64, length(displacement_halos.signs))
    copy_transports! = _copy_halos!(dev, 64, length(transport_halos.signs))

    η_halos = convert_to_device(arch, (η, displacement_halos...))
    U_halos = convert_to_device(arch, (U, transport_halos...))
    U_args = convert_to_device(arch, (U, U̅, Ũ, η, slow_forcing, gradient, convert(FT, g) * Δτ, Δτ))
    η_args = convert_to_device(arch, (η, η̅, U, divergence, Δτ))

    # the device arguments do not keep the arrays of `solver` alive
    GC.@preserve solver for m in eachindex(weights, transport_weights)
        averaging_weight = convert(FT, weights[m])
        transport_weight = convert(FT, transport_weights[m])

        copy_displacement!(η_halos...)
        advance_transports!(U_args..., averaging_weight, transport_weight)
        copy_transports!(U_halos...)
        advance_displacement!(η_args..., averaging_weight)
    end

    GC.@preserve solver copy_transports!(convert_to_device(arch, (Ũ, transport_halos...))...)

    store! = _store_panel!(dev, (32, 8), (N, N))
    for p in 1:6
        r(field) = getregion(field, p)
        targets = (state.η, state.U, state.V, filtered_state.η̅, filtered_state.U̅, filtered_state.V̅, filtered_state.Ũ, filtered_state.Ṽ)
        store!(convert_to_device(arch, (map(r, targets)..., η̅, U̅, Ũ, solver.flux_weights[p]..., p, Nz + 1))...)
    end

    exchange!(solver.displacement_exchange, (state.η,))
    exchange!(solver.transport_exchange, (state.U, state.V))
    exchange!(solver.transport_exchange, (filtered_state.Ũ, filtered_state.Ṽ))

    return nothing
end

end # module
