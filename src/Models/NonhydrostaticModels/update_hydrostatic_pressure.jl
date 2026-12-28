using Oceananigans.BuoyancyFormulations: z_dot_g_bᶜᶜᶜ, z_dot_g_bᶜᶜᶠ
using Oceananigans.Grids: Bounded, Flat, surface_kernel_parameters, topology
using Oceananigans.ImmersedBoundaries: ActiveZColumnsIBG, ImmersedBoundaryGrid, PartialCellVerticalBoundaries
using Oceananigans.Operators: Δzᶜᶜᶜ, Δzᶜᶜᶠ
using Oceananigans.Utils: KernelParameters, worksize

"""
$(TYPEDSIGNATURES)

Return kernel parameters for computing the hydrostatic pressure anomaly `pHY′`
over the horizontal interior extended by one halo cell in each non-`Flat`
direction (`0:Wx+1`, `0:Wy+1`).
"""
@inline function hydrostatic_pressure_kernel_parameters(grid)
    Wx, Wy, _ = worksize(grid)
    Tx, Ty, _ = topology(grid)

    ii = ifelse(Tx == Flat, 1:Wx, 0:Wx+1)
    jj = ifelse(Ty == Flat, 1:Wy, 0:Wy+1)

    return KernelParameters(ii, jj)
end

@inline hydrostatic_pressure_kernel_parameters(grid::ActiveZColumnsIBG) = surface_kernel_parameters(grid)

"""
Update the hydrostatic pressure perturbation pHY′. This is done by integrating
the `buoyancy_perturbationᶜᶜᶜ` downwards:

    `pHY′ = ∫ buoyancy_perturbationᶜᶜᶜ dz` from `z=0` down to `z=-Lz`

The integral starts at the top of the domain, half a cell above the uppermost cell center.
With the trapezoidal rule at interior faces, this is the only top-cell value for which
the work done by the pressure gradient balances the work done by buoyancy when `w ≠ 0`
at the top of the domain, so that kinetic, potential and free surface energy are conserved.
"""
@kernel function _update_hydrostatic_pressure!(pHY′, grid, buoyancy, C)
    i, j = @index(Global, NTuple)

    pᵏ = - z_dot_g_bᶜᶜᶜ(i, j, grid.Nz, grid, buoyancy, C) * Δzᶜᶜᶜ(i, j, grid.Nz, grid) / 2
    @inbounds pHY′[i, j, grid.Nz] = pᵏ

    for k in grid.Nz-1 : -1 : 1
        pᵏ -= z_dot_g_bᶜᶜᶠ(i, j, k+1, grid, buoyancy, C) * Δzᶜᶜᶠ(i, j, k+1, grid)
        @inbounds pHY′[i, j, k] = pᵏ
    end

    fill_vertical_halos!(pHY′, i, j, grid)
end

@inline fill_vertical_halos!(pHY′, i, j, grid) = nothing

# Local halo fills skip the corners of distributed grids, which the chain rule of z★ reads
@inline function fill_vertical_halos!(pHY′, i, j, grid::AbstractGrid{<:Any, <:Any, <:Any, <:Bounded})
    @inbounds pHY′[i, j, 0]           = pHY′[i, j, 1]
    @inbounds pHY′[i, j, grid.Nz + 1] = pHY′[i, j, grid.Nz]
    return nothing
end

update_hydrostatic_pressure!(model; kwargs...) = update_hydrostatic_pressure!(model.grid, model; kwargs...)
update_hydrostatic_pressure!(::AbstractGrid{<:Any, <:Any, <:Any, <:Flat}, model; kwargs...) = nothing
update_hydrostatic_pressure!(grid, model; kwargs...) =
    update_hydrostatic_pressure!(model.pressures.pHY′, model.architecture, model.grid, model.buoyancy, model.tracers, model.pressures.top_pressure; kwargs...)

# Partial cell "algorithm"
const PCB = PartialCellVerticalBoundaries
const PCBIBG = ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:Any, <:PCB}

update_hydrostatic_pressure!(pHY′, arch, ibg::PCBIBG, buoyancy, tracers, top_pressure; parameters = hydrostatic_pressure_kernel_parameters(ibg.underlying_grid)) =
    update_hydrostatic_pressure!(pHY′, arch, ibg.underlying_grid, buoyancy, tracers, top_pressure; parameters)

# Only a grid with an immersed top carries a `top_pressure`
update_hydrostatic_pressure!(pHY′, arch, grid, buoyancy, tracers, top_pressure; parameters = hydrostatic_pressure_kernel_parameters(grid)) =
    launch!(arch, grid, parameters, _update_hydrostatic_pressure!, pHY′, grid, buoyancy, tracers)

update_hydrostatic_pressure!(::Nothing, arch, grid, args...; kw...) = nothing
update_hydrostatic_pressure!(::Nothing, arch, ::PCBIBG, args...; kw...) = nothing
