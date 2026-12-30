using Oceananigans.BuoyancyFormulations: buoyancy_perturbationᶜᶜᶜ, ĝ_z
using Oceananigans.Grids: c, f, rnode
using Oceananigans.ImmersedBoundaries: GFBTIBG, PCBTIBG, top_height, bottom_cell, top_cell
using Oceananigans.Operators: σⁿ
using Oceananigans.StokesDrifts: vertical_stokes_forceᶜᶜᶜ

#####
##### Hydrostatic pressure beneath an immersed top, integrated downward from the top
#####

update_hydrostatic_pressure!(pHY′, arch, ibg::GFBTIBG, buoyancy, tracers, top_pressure, stokes_drift = nothing, velocities = nothing, time = nothing;
                             parameters = horizontally_extended_surface_kernel_parameters(ibg)) =
    launch!(arch, ibg, parameters, _update_immersed_top_hydrostatic_pressure!, pHY′, ibg, buoyancy, tracers, top_pressure, stokes_drift, velocities, time)

update_hydrostatic_pressure!(pHY′, arch, ibg::PCBTIBG, buoyancy, tracers, top_pressure, stokes_drift = nothing, velocities = nothing, time = nothing;
                             parameters = horizontally_extended_surface_kernel_parameters(ibg)) =
    launch!(arch, ibg, parameters, _update_immersed_top_hydrostatic_pressure!, pHY′, ibg, buoyancy, tracers, top_pressure, stokes_drift, velocities, time)

update_hydrostatic_pressure!(::Nothing, arch, ::GFBTIBG, args...; kw...) = nothing
update_hydrostatic_pressure!(::Nothing, arch, ::PCBTIBG, args...; kw...) = nothing

@inline function upper_half_spacing(i, j, k, grid)
    zᶜ = rnode(i, j, k, grid, c, c, c)
    return ifelse(k == grid.Nz,
                   rnode(i, j, k + 1, grid, c, c, f) - zᶜ,
                  (rnode(i, j, k + 1, grid, c, c, c) - zᶜ) / 2)
end

@inline function lower_half_spacing(i, j, k, grid)
    zᶜ = rnode(i, j, k, grid, c, c, c)
    return ifelse(k == 1,
                   zᶜ - rnode(i, j, k,     grid, c, c, f),
                  (zᶜ - rnode(i, j, k - 1, grid, c, c, c)) / 2)
end

@inline column_top_pressure(i, j, grid, ::Nothing) = zero(grid)
@inline column_top_pressure(i, j, grid, top_pressure)  = @inbounds top_pressure[i, j, 1]

@kernel function _update_immersed_top_hydrostatic_pressure!(pHY′, ibg, buoyancy, C, top_pressure, stokes_drift, velocities, time)
    i, j = @index(Global, NTuple)
    kᵇ = bottom_cell(i, j, ibg.underlying_grid, ibg.immersed_boundary)
    kᵗ = top_cell(i, j, ibg.underlying_grid, ibg.immersed_boundary)
    kᵗ = ifelse(kᵇ > kᵗ, 0, kᵗ)
    rᵗ = top_height(i, j, ibg)
    Φ  = column_top_pressure(i, j, ibg, top_pressure)
    integrate_immersed_top_hydrostatic_pressure!(pHY′, i, j, ibg, kᵗ, rᵗ, Φ, buoyancy, C, stokes_drift, velocities, time)
end

@inline integrate_immersed_top_hydrostatic_pressure!(pHY′, i, j, ibg, kᵗ, rᵗ, Φ, ::Nothing, C, ::Nothing, U, time) = nothing

@inline vertical_buoyancyᶜᶜᶜ(i, j, k, ibg, ::Nothing, C) = zero(ibg)
@inline vertical_buoyancyᶜᶜᶜ(i, j, k, ibg, buoyancy, C) = - ĝ_z(buoyancy) * buoyancy_perturbationᶜᶜᶜ(i, j, k, ibg, buoyancy.formulation, C)

@inline function integrate_immersed_top_hydrostatic_pressure!(pHY′, i, j, ibg, kᵗ, rᵗ, Φ, buoyancy, C, stokes_drift, velocities, time)
    grid = ibg.underlying_grid
    # ∂p/∂z = b + [(∇ × uˢ) × u]ᶻ + ∂t wˢ, and the column stretches by σ on a moving grid
    ĝ = σⁿ(i, j, 1, ibg, c, c, c)
    pᶠ = zero(ĝ)

    for k in ibg.Nz : -1 : 1
        # The overlying solid, whose density is unknown, contributes only through `Φ`
        Fᵏ = vertical_buoyancyᶜᶜᶜ(i, j, k, ibg, buoyancy, C) + vertical_stokes_forceᶜᶜᶜ(i, j, k, ibg, stokes_drift, velocities, time)
        bᵏ = ifelse(k > kᵗ, zero(ĝ), Fᵏ)

        zᶜ = rnode(i, j, k,     grid, c, c, c)
        z⁺ = rnode(i, j, k + 1, grid, c, c, f)
        z⁻ = rnode(i, j, k,     grid, c, c, f)
        Δr⁺ = upper_half_spacing(i, j, k, grid)
        Δr⁻ = lower_half_spacing(i, j, k, grid)

        δr = rᵗ - zᶜ
        pᵗ = ĝ * bᵏ * (max(zero(δr), δr) * Δr⁺ / (z⁺ - zᶜ) +
                       min(zero(δr), δr) * Δr⁻ / (zᶜ - z⁻))
        pⁱ = pᶠ + ĝ * bᵏ * Δr⁺

        pᶜ = ifelse(k == kᵗ, pᵗ, pⁱ)
        @inbounds pHY′[i, j, k] = pᶜ + Φ
        pᶠ = pᶜ + ĝ * bᵏ * Δr⁻
    end

    # Local halo fills skip the corners of distributed grids, which the chain rule of z★ reads
    @inbounds pHY′[i, j, 0]          = pHY′[i, j, 1]
    @inbounds pHY′[i, j, ibg.Nz + 1] = pHY′[i, j, ibg.Nz]

    return nothing
end
