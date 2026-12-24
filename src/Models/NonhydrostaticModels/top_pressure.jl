using DocStringExtensions: TYPEDEF, TYPEDFIELDS

using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.BuoyancyFormulations: materialize_buoyancy
using Oceananigans.Fields: CenterField, Field, set!
using Oceananigans.Grids: Center, inactive_node, rnode, c, f
using Oceananigans.ImmersedBoundaries: ImmersedTopIBG, mask_immersed_field!, top_height, bottom_cell, top_cell
using Oceananigans.Utils: launch!

#####
##### The weight of a floating solid top (e.g. an ice shelf) on the fluid beneath it
#####

"""
$(TYPEDEF)

A `top_pressure` for `HydrostaticFreeSurfaceModel` or `NonhydrostaticModel` on a grid with an immersed top,
computed by [`top_pressure_potential`](@ref) from the model's buoyancy and `reference_tracers` when the model is built.
A fluid whose stratification equals `reference_tracers` is then at rest.

$(TYPEDFIELDS)

Example
=======

```jldoctest
julia> using Oceananigans

julia> underlying_grid = RectilinearGrid(size=(4, 4, 10), x=(0, 4), y=(0, 4), z=(-100, 0), topology=(Periodic, Bounded, Bounded));

julia> top_height(x, y) = y < 2 ? -40 : 0;

julia> grid = ImmersedBoundaryGrid(underlying_grid, GridFittedVerticalBoundaries(bottom_height=-100, top_height=top_height));

julia> top_pressure = TopPressure((; b = (x, y, z) -> 1e-5 * z));

julia> model = HydrostaticFreeSurfaceModel(grid; buoyancy=BuoyancyTracer(), tracers=:b, top_pressure);

julia> model.pressure.top_pressure[1, 1:4, 1]
4-element Vector{Float64}:
 0.008
 0.008
 0.0
 0.0
```
"""
struct TopPressure{R}
    "Tracers whose stratification the top pressure balances, in any form accepted by `set!`"
    reference_tracers :: R
end

materialize_top_pressure(::Nothing, grid, buoyancy) = nothing
materialize_top_pressure(p::TopPressure, grid, buoyancy) = top_pressure_potential(validate_top_pressure_grid(grid), buoyancy, p.reference_tracers)

function materialize_top_pressure(p, grid, buoyancy)
    Φ = Field{Center, Center, Nothing}(validate_top_pressure_grid(grid))
    set!(Φ, p)
    fill_halo_regions!(Φ)
    return Φ
end

validate_top_pressure_grid(grid::ImmersedTopIBG) = grid
validate_top_pressure_grid(grid) = throw(ArgumentError("A top_pressure requires an ImmersedBoundaryGrid with a top_height."))

"""
$(TYPEDSIGNATURES)

Return a two-dimensional `Field{Center, Center, Nothing}` containing the static top-pressure
potential `Φ = pʳ - pᵐ` for a grid with an immersed top, evaluated at the topmost wet cell of each column.

Here `pʳ` is the hydrostatic pressure anomaly of `reference_tracers` integrated from the top of
the domain as if there were no immersed top, and `pᵐ` is the hydrostatic pressure anomaly the model
computes for the same tracers, which excludes the top-covered levels. `Φ` is the weight of the
solid top expressed as the water it displaces, in units of kinematic pressure (m² s⁻²), and vanishes in open columns or columns without wet cells.

Passing `Φ` as the `top_pressure` of a model adds it to the hydrostatic pressure of every column,
which keeps a fluid whose stratification equals `reference_tracers` at rest.
[`TopPressure`](@ref) does this when the model is built.

Arguments
=========

- `grid`: an `ImmersedBoundaryGrid` with a `GridFittedBottom` or `PartialCellBottom` that has a `top_height`.
- `buoyancy`: the model's buoyancy formulation, e.g. `BuoyancyTracer()` or `SeawaterBuoyancy()`.
- `reference_tracers`: a `NamedTuple` of the tracers required by `buoyancy`, whose values
  may be anything accepted by `set!`. Typically the initial condition.

Example
=======

```jldoctest
julia> using Oceananigans

julia> underlying_grid = RectilinearGrid(size=(4, 4, 10), x=(0, 4), y=(0, 4), z=(-100, 0), topology=(Periodic, Bounded, Bounded));

julia> top_height(x, y) = y < 2 ? -40 : 0;

julia> grid = ImmersedBoundaryGrid(underlying_grid, GridFittedVerticalBoundaries(bottom_height=-100, top_height=top_height));

julia> Φ = top_pressure_potential(grid, BuoyancyTracer(), (; b = (x, y, z) -> 1e-5 * z));

julia> Φ[1, 1:4, 1]
4-element Vector{Float64}:
 0.008
 0.008
 0.0
 0.0
```
"""
function top_pressure_potential(grid::ImmersedTopIBG, buoyancy, reference_tracers::NamedTuple)
    buoyancy = materialize_buoyancy(buoyancy, grid)
    arch = architecture(grid)
    names = keys(reference_tracers)

    masked_tracers = NamedTuple{names}(ntuple(n -> CenterField(grid), length(names)))

    for name in names
        set!(masked_tracers[name], reference_tracers[name])
        mask_immersed_field!(masked_tracers[name])
        fill_halo_regions!(masked_tracers[name])
    end

    reference_pressure = reference_hydrostatic_pressure(grid, buoyancy, reference_tracers)
    masked_pressure    = CenterField(grid)
    launch!(arch, grid, :xy, _compute_unloaded_hydrostatic_pressure!, masked_pressure, grid, buoyancy, masked_tracers)

    Φ = Field{Center, Center, Nothing}(grid)
    launch!(arch, grid, :xy, _compute_top_pressure_potential!, Φ, grid, reference_pressure, masked_pressure)
    fill_halo_regions!(Φ)

    return Φ
end

"""
$(TYPEDSIGNATURES)

Return the hydrostatic pressure anomaly of `reference_tracers` on the underlying grid of `grid`,
integrated from the top of the domain as if there were no immersed top.
"""
function reference_hydrostatic_pressure(grid::ImmersedTopIBG, buoyancy, reference_tracers::NamedTuple)
    names = keys(reference_tracers)
    underlying_grid = grid.underlying_grid
    reference_tracer_fields = NamedTuple{names}(ntuple(n -> CenterField(underlying_grid), length(names)))

    for name in names
        set!(reference_tracer_fields[name], reference_tracers[name])
        fill_halo_regions!(reference_tracer_fields[name])
    end

    p = CenterField(underlying_grid)
    launch!(architecture(grid), grid, :xy, _compute_reference_hydrostatic_pressure!, p, grid, buoyancy, reference_tracer_fields)

    return p
end

@kernel function _compute_reference_hydrostatic_pressure!(p, grid, buoyancy, C)
    i, j = @index(Global, NTuple)
    rᵗ = rnode(i, j, grid.Nz + 1, grid.underlying_grid, c, c, f)
    integrate_immersed_top_hydrostatic_pressure!(p, i, j, grid, grid.Nz, rᵗ, zero(grid), buoyancy, C)
end

@kernel function _compute_unloaded_hydrostatic_pressure!(p, grid, buoyancy, C)
    i, j = @index(Global, NTuple)
    kᵇ = bottom_cell(i, j, grid.underlying_grid, grid.immersed_boundary)
    kᵗ = top_cell(i, j, grid.underlying_grid, grid.immersed_boundary)
    kᵗ = ifelse(kᵇ > kᵗ, 0, kᵗ)
    rᵗ = top_height(i, j, grid)
    integrate_immersed_top_hydrostatic_pressure!(p, i, j, grid, kᵗ, rᵗ, zero(grid), buoyancy, C)
end

@kernel function _compute_top_pressure_potential!(Φ, grid, pʳ, pᵐ)
    i, j = @index(Global, NTuple)
    Φᵢⱼ = zero(grid)
    for k in 1:grid.Nz
        wet = !inactive_node(i, j, k, grid, c, c, c)
        Φᵢⱼ = @inbounds ifelse(wet, pʳ[i, j, k] - pᵐ[i, j, k], Φᵢⱼ)
    end
    @inbounds Φ[i, j, 1] = Φᵢⱼ
end
