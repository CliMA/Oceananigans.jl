#####
##### The substeps of a split-explicit free surface on all six panels at once
#####
##### The barotropic state of the six panels is copied to arrays with a panel index and two halo points. One kernel then
##### advances all panels, so a substep needs four launches: exchange the halo of η, advance U and V, exchange their halos,
##### advance η. The result is that of `barotropic_substep!` for `ForwardBackwardScheme()` with halos filled at every substep,
##### to roundoff.
#####
##### The divergence of the seven-face fluxes through the four faces of a cell reads six values of U and six of V. Their
##### weights are combined beforehand. A correction of the fluxes around the cube vertices adds ten more of each there. The operator is linear and constant in time, so the time average of the fluxes is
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
using ..StarStencils: corner_distance, u_correction, u_extra_points, u_star_points, v_correction, v_extra_points, v_star_points

struct BarotropicSolver{A, S, C, D, R, W, F, E, X}
    η :: A                    # (N+4) × (N+4) × 6, with two halo points
    U :: S                    # (N+4) × (N+4) × 6 × 2, for U and V
    U̅ :: S                    # averages with the averaging and with the transport weights
    Ũ :: S
    η̅ :: A
    slow_forcing :: C         # N × N × 6 × 2, constant in the substeps
    gradient :: C             # N × N × 6 × 2: depth over spacing
    divergence :: D           # N × N × 6 × 12
    divergence_correction :: R   # the rest of the divergence, N × N × 6 × 20, and the distance to the panel corners up to which it is used; or `nothing`
    flux_weights :: W         # those of the `StarVolumeFlux`, per panel
    flux_correction :: F      # a `RegionalCorrection` or `nothing`, per panel
    displacement_halos :: E   # copies between points of `η`, and between points of `U`
    transport_halos :: E
    displacement_exchange :: X
    transport_exchange :: X
end

const vector_locations = ((Face, Center), (Center, Face))
const center_location = ((Center, Center),)

# Copies within an array of size (N+4, N+4, 6, number of fields)
function flat_copies(grid, locations, rings)
    N = size(getregion(grid, 1), 1)
    index = LinearIndices((N + 4, N + 4, 6, length(locations)))
    entries = halo_sources(grid, locations; rings)
    points = zeros(Int32, 2, length(entries))
    signs = zeros(eltype(grid), length(entries))
    for (q, ((i, j, p, n), (iˢ, jˢ, pˢ, nˢ), s)) in enumerate(entries)
        points[:, q] .= (index[i + 2, j + 2, p, n], index[iˢ + 2, jˢ + 2, pˢ, nˢ])
        signs[q] = s
    end
    arch = architecture(grid)
    return (points = on_architecture(arch, points), signs = on_architecture(arch, signs))
end

# (m, n, 1 for U or 2 for V): the points that the divergence reads, relative to the cell
const divergence_points = ((0, -1, 1), (1, -1, 1), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
                           (-1, 0, 2), (0, 0, 2), (1, 0, 2), (-1, 1, 2), (0, 1, 2), (1, 1, 2))
const extra_divergence_points = ((0, -2, 1), (1, -2, 1), (-1, -1, 1), (2, -1, 1), (-1, 0, 1), (2, 0, 1), (-1, 1, 1), (2, 1, 1), (0, 2, 1), (1, 2, 1),
                                 (-1, -1, 2), (0, -1, 2), (1, -1, 2), (-2, 0, 2), (2, 0, 2), (-2, 1, 2), (2, 1, 2), (-1, 2, 2), (0, 2, 2), (1, 2, 2))

cell_corner_distance(i, j, N) = min(i - 1, N - i) + min(j - 1, N - j)

function BarotropicSolver(grid, flux_weights, flux_correction, displacement_exchange, transport_exchange)
    arch = architecture(grid)
    FT = eltype(grid)
    N = size(getregion(grid, 1), 1)
    gradient = zeros(FT, N, N, 6, 2)
    divergence = zeros(FT, N, N, 6, 12)
    corrected = !isnothing(first(flux_correction))
    divergence_correction = corrected ? zeros(FT, N, N, 6, 20) : nothing
    correction_reach = 0
    slots = Dict(point => n for (n, point) in enumerate((divergence_points..., extra_divergence_points...)))

    for p in 1:6
        g = on_architecture(CPU(), getregion(grid, p))
        wu, wv = map(Array, flux_weights[p])
        extra = corrected ? on_architecture(CPU(), flux_correction[p]) : nothing
        w = zeros(32)
        for j in 1:N, i in 1:N
            gradient[i, j, p, 1] = static_column_depthᶠᶜᵃ(i, j, g) * Δx⁻¹ᶠᶜᶜ(i, j, 1, g)
            gradient[i, j, p, 2] = static_column_depthᶜᶠᵃ(i, j, g) * Δy⁻¹ᶜᶠᶜ(i, j, 1, g)

            w .= 0
            for (m, n, d, s) in ((0, 0, 1, -1), (1, 0, 1, 1), (0, 0, 2, -1), (0, 1, 2, 1))
                iᶠ, jᶠ = i + m, j + n
                width = s * (d == 1 ? Δyᶠᶜᶜ(iᶠ, jᶠ, 1, g) : Δxᶜᶠᶜ(iᶠ, jᶠ, 1, g))
                add!(points, weights) = for (l, (mᵖ, nᵖ, dᵖ)) in enumerate(points)
                    w[slots[(m + mᵖ, n + nᵖ, dᵖ)]] += weights[l, iᶠ, jᶠ] * width
                end
                add!(d == 1 ? u_star_points : v_star_points, d == 1 ? wu : wv)
                corrected && corner_distance(iᶠ, jᶠ, N) <= extra.reach && add!(d == 1 ? u_extra_points : v_extra_points, d == 1 ? extra.wu : extra.wv)
            end
            w .*= Az⁻¹ᶜᶜᶜ(i, j, 1, g)
            divergence[i, j, p, :] .= view(w, 1:12)
            if corrected && any(!=(0), view(w, 13:32))
                divergence_correction[i, j, p, :] .= view(w, 13:32)
                correction_reach = max(correction_reach, cell_corner_distance(i, j, N))
            end
        end
    end

    state(n...) = on_architecture(arch, zeros(FT, N + 4, N + 4, 6, n...))
    return BarotropicSolver(state(), state(2), state(2), state(2), state(), on_architecture(arch, zeros(FT, N, N, 6, 2)),
                            on_architecture(arch, gradient), on_architecture(arch, divergence),
                            corrected ? (correction_reach, on_architecture(arch, divergence_correction)) : nothing, flux_weights, flux_correction,
                            flat_copies(grid, center_location, 1), flat_copies(grid, vector_locations, corrected ? 2 : 1),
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
        η[i+2, j+2, p] = ηᵖ[i, j, k_top]
        U[i+2, j+2, p, 1] = Uᵖ[i, j, 1]
        U[i+2, j+2, p, 2] = Vᵖ[i, j, 1]
        η̅[i+2, j+2, p] = 0
        for n in 1:2
            U̅[i+2, j+2, p, n] = 0
            Ũ[i+2, j+2, p, n] = 0
        end
        slow_forcing[i, j, p, 1] = Gᵁ[i, j, 1]
        slow_forcing[i, j, p, 2] = Gⱽ[i, j, 1]
    end
end

# U̅ averages the new transports, and Ũ those that advance η, which are the same
@kernel function _advance_transports!(U, U̅, Ũ, η, G, gradient, gΔτ, Δτ, averaging_weight, transport_weight)
    i, j, p = @index(Global, NTuple)
    @inbounds begin
        ηᶜ = η[i+2, j+2, p]
        δx = ηᶜ - η[i+1, j+2, p]
        δy = ηᶜ - η[i+2, j+1, p]
        Uⁿ = U[i+2, j+2, p, 1] - gΔτ * gradient[i, j, p, 1] * δx + Δτ * G[i, j, p, 1]
        Vⁿ = U[i+2, j+2, p, 2] - gΔτ * gradient[i, j, p, 2] * δy + Δτ * G[i, j, p, 2]
        U[i+2, j+2, p, 1] = Uⁿ
        U[i+2, j+2, p, 2] = Vⁿ
        U̅[i+2, j+2, p, 1] += averaging_weight * Uⁿ
        U̅[i+2, j+2, p, 2] += averaging_weight * Vⁿ
        Ũ[i+2, j+2, p, 1] += transport_weight * Uⁿ
        Ũ[i+2, j+2, p, 2] += transport_weight * Vⁿ
    end
end

@inline divergence_correction(i, j, p, ::Nothing, u, v) = 0

# in the order of `extra_divergence_points`
@inline function divergence_correction(i, j, p, (reach, D), u, v)
    N = size(D, 1)
    cell_corner_distance(i, j, N) <= reach || return zero(eltype(D))
    return @inbounds D[i, j, p, 1] * u(0, -2) + D[i, j, p, 2] * u(1, -2) + D[i, j, p, 3] * u(-1, -1) + D[i, j, p, 4] * u(2, -1) +
                     D[i, j, p, 5] * u(-1, 0) + D[i, j, p, 6] * u(2, 0) + D[i, j, p, 7] * u(-1, 1) + D[i, j, p, 8] * u(2, 1) +
                     D[i, j, p, 9] * u(0, 2) + D[i, j, p, 10] * u(1, 2) +
                     D[i, j, p, 11] * v(-1, -1) + D[i, j, p, 12] * v(0, -1) + D[i, j, p, 13] * v(1, -1) +
                     D[i, j, p, 14] * v(-2, 0) + D[i, j, p, 15] * v(2, 0) + D[i, j, p, 16] * v(-2, 1) + D[i, j, p, 17] * v(2, 1) +
                     D[i, j, p, 18] * v(-1, 2) + D[i, j, p, 19] * v(0, 2) + D[i, j, p, 20] * v(1, 2)
end

@kernel function _advance_displacement!(η, η̅, U, D, correction, Δτ, averaging_weight)
    i, j, p = @index(Global, NTuple)
    @inbounds begin
        u(m, n) = U[i+m+2, j+n+2, p, 1]
        v(m, n) = U[i+m+2, j+n+2, p, 2]
        δ = D[i, j, p, 1] * u(0, -1) + D[i, j, p, 2] * u(1, -1) + D[i, j, p, 3] * u(0, 0) +
            D[i, j, p, 4] * u(1, 0) + D[i, j, p, 5] * u(0, 1) + D[i, j, p, 6] * u(1, 1) +
            D[i, j, p, 7] * v(-1, 0) + D[i, j, p, 8] * v(0, 0) + D[i, j, p, 9] * v(1, 0) +
            D[i, j, p, 10] * v(-1, 1) + D[i, j, p, 11] * v(0, 1) + D[i, j, p, 12] * v(1, 1) +
            divergence_correction(i, j, p, correction, u, v)
        ηⁿ = η[i+2, j+2, p] - Δτ * δ
        η[i+2, j+2, p] = ηⁿ
        η̅[i+2, j+2, p] += averaging_weight * ηⁿ
    end
end

@kernel function _store_panel!(ηᵖ, Uᵖ, Vᵖ, η̅ᵖ, U̅ᵖ, V̅ᵖ, Ũᵖ, Ṽᵖ, η̅, U̅, Ũ, wu, wv, correction, N, p, k_top)
    i, j = @index(Global, NTuple)
    @inbounds begin
        ηᵖ[i, j, k_top] = η̅ᵖ[i, j, k_top] = η̅[i+2, j+2, p]
        Uᵖ[i, j, 1] = U̅ᵖ[i, j, 1] = U̅[i+2, j+2, p, 1]
        Vᵖ[i, j, 1] = V̅ᵖ[i, j, 1] = U̅[i+2, j+2, p, 2]
        u(m, n) = Ũ[i+m+2, j+n+2, p, 1]
        v(m, n) = Ũ[i+m+2, j+n+2, p, 2]
        Ũᵖ[i, j, 1] = wu[1, i, j] * u(0, 0) + wu[2, i, j] * u(0, -1) + wu[3, i, j] * u(0, 1) +
                      wu[4, i, j] * v(-1, 0) + wu[5, i, j] * v(0, 0) + wu[6, i, j] * v(-1, 1) + wu[7, i, j] * v(0, 1) +
                      u_correction(i, j, N, correction, u, v)
        Ṽᵖ[i, j, 1] = wv[1, i, j] * v(0, 0) + wv[2, i, j] * v(-1, 0) + wv[3, i, j] * v(1, 0) +
                      wv[4, i, j] * u(0, -1) + wv[5, i, j] * u(0, 0) + wv[6, i, j] * u(1, -1) + wv[7, i, j] * u(1, 0) +
                      v_correction(i, j, N, correction, u, v)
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
    η_args = convert_to_device(arch, (η, η̅, U, divergence, solver.divergence_correction, Δτ))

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
        store!(convert_to_device(arch, (map(r, targets)..., η̅, U̅, Ũ, solver.flux_weights[p]..., solver.flux_correction[p], N, p, Nz + 1))...)
    end

    exchange!(solver.displacement_exchange, (state.η,))
    exchange!(solver.transport_exchange, (state.U, state.V))
    exchange!(solver.transport_exchange, (filtered_state.Ũ, filtered_state.Ṽ))

    return nothing
end

end # module
