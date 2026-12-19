using KernelAbstractions: @kernel, @index

using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: CenterField, interior
using Oceananigans.Grids: Center, rnode, c, f
using Oceananigans.DistributedComputations: all_reduce
using Oceananigans.ImmersedBoundaries: ImmersedTopIBG, PartialCellWithTop, set_top_height!, top_height_field, bottom_height, top_height,
                                       bottom_cell, top_cell,
                                       wet_vertical_spacings, remap_vertically!
using Oceananigans.Operators: Δrᵃᵃᶜ
using Oceananigans.TimeSteppers: QuasiAdamsBashforth2TimeStepper, update_state!
using Oceananigans.Utils: launch!

using .HydrostaticFreeSurfaceModels: HydrostaticFreeSurfaceModel, ZStarCoordinate, reconcile_vertical_coordinate!, match_free_surface_grid!

"""
$(SIGNATURES)

Remesh the columns of `model` beneath an immersed top whose free surface displacement `η` has outgrown
the reference cells at the top, and return `true` if any column was remeshed.

A column is split (its top `zᵗ` raised) when `η` exceeds `threshold` times the thickness of the reference
cell above the top, and merged (its top lowered) when `-η` exceeds `threshold` times the thickness of the
top cell. The new top is the reference face nearest `zᵗ + η`, so `threshold ≥ 1/2` keeps a remeshed column
from being remeshed back. A merge leaves at least one reference cell of fluid. Without an `ice_draft`, only
columns whose top lies below the top of the domain are remeshed.

With a two-dimensional `ice_draft` field, the top follows the ice whatever the threshold: a capped column
without ice (`ice_draft = 0`) opens to the top of the domain with zero `top_pressure`, and an open column beneath
ice (`ice_draft > 0`) is capped. A column never closes: beneath grounded ice a merge leaves the reference cell
above the bottom, a thin film of water (Goldberg et al., 2018), whose load `update_top_pressure!` limits.

The physical top `zᵗ + η` is unchanged: `η` is reduced by the change `Δzᵗ` of the top height, the `top_pressure`
is raised by `g Δzᵗ`, and tracers and horizontal velocities are remapped conservatively onto the new cells.

With `physical_top = true`, the new top is `zᵗ + η` itself, but no higher than the base of the ice, and `η`
returns to zero; any `threshold ≥ 0` is then allowed, in units of the reference cell at the top. A top cell
thinner than `minimum_top_fraction` of its reference cell moves to the face beneath it if thinner than half
that fraction, and is thickened to that fraction otherwise. A physical top requires `PartialCellVerticalBoundaries`.

`model` must be a `HydrostaticFreeSurfaceModel` with a buoyancy, a `top_pressure` and a `ZStarCoordinate` on a grid
with an immersed top.
A remesh discards the tendencies of the previous time step, so a `QuasiAdamsBashforth2` model takes an Euler step next.

Example
=======

```jldoctest
julia> using Oceananigans

julia> using Oceananigans.Models: remesh_immersed_top!

julia> z = MutableVerticalDiscretization(collect(-5:0));

julia> underlying_grid = RectilinearGrid(; size=(2, 2, 5), x=(0, 1), y=(0, 1), z, topology=(Periodic, Periodic, Bounded));

julia> grid = ImmersedBoundaryGrid(underlying_grid, GridFittedVerticalBoundaries(bottom_height=-5, top_height=-2));

julia> model = HydrostaticFreeSurfaceModel(grid; tracers=:b, buoyancy=BuoyancyTracer(), top_pressure=0,
                                           vertical_coordinate=ZStarCoordinate(), timestepper=:SplitRungeKutta3);

julia> set!(model, η=1.2);

julia> remesh_immersed_top!(model)
true

julia> interior(model.free_surface.displacement)[:, 1, 1]
2-element Vector{Float64}:
 0.19999999999999996
 0.19999999999999996
```
"""
function remesh_immersed_top!(model::HydrostaticFreeSurfaceModel; threshold=1, ice_draft=nothing, physical_top=false, minimum_top_fraction=1/2)
    grid = model.grid
    top_pressure = model.pressure.top_pressure
    validate_remeshing(model.vertical_coordinate, grid)
    validate_remeshing_top_pressure(top_pressure)
    validate_remeshing_buoyancy(model.buoyancy)
    physical_top && validate_physical_top(grid.immersed_boundary)

    arch = architecture(grid)
    η = model.free_surface.displacement
    θ = convert(eltype(grid), threshold)
    ϕᵐ = convert(eltype(grid), minimum_top_fraction)

    old_top_height = copy(grid.immersed_boundary.top_height)
    new_top_height = Field{Center, Center, Nothing}(grid.underlying_grid)
    launch!(arch, grid, :xy, _compute_remeshed_top_height!, new_top_height, grid, old_top_height, η, θ, ice_draft, physical_top, ϕᵐ)

    top_change = maximum(abs, interior(new_top_height) .- interior(top_height_field(grid)))
    all_reduce(max, top_change, arch) == 0 && return false

    tracer_spacings = wet_vertical_spacings(CenterField(grid))
    u_spacings = wet_vertical_spacings(model.velocities.u)
    v_spacings = wet_vertical_spacings(model.velocities.v)

    # Without a stream-ordered memory pool the GC may free these heights while kernels still read them
    GC.@preserve old_top_height new_top_height begin
        set_top_height!(grid, interior(new_top_height))

        g = model.free_surface.gravitational_acceleration
        launch!(arch, grid, :xy, _shift_free_surface_and_top_pressure!, η, top_pressure, grid, old_top_height, g)
        fill_halo_regions!(η)
        fill_halo_regions!(top_pressure)
        match_free_surface_grid!(model.free_surface, grid)
        reconcile_vertical_coordinate!(model.vertical_coordinate, model, grid)

        for tracer in model.tracers
            remap_vertically!(tracer, tracer_spacings)
        end
        remap_vertically!(model.velocities.u, u_spacings)
        remap_vertically!(model.velocities.v, v_spacings)
    end

    discard_tendency_history!(model.timestepper, model.clock)
    update_state!(model)

    return true
end

remesh_immersed_top!(model; kw...) = throw(ArgumentError("Remeshing requires a HydrostaticFreeSurfaceModel."))

validate_remeshing(::ZStarCoordinate, grid::ImmersedTopIBG) = nothing
validate_remeshing(vertical_coordinate, grid) = throw(ArgumentError("Remeshing requires a ZStarCoordinate and an immersed top."))

validate_remeshing_top_pressure(top_pressure) = nothing
validate_remeshing_top_pressure(::Nothing) = throw(ArgumentError("Remeshing requires a `top_pressure`."))

validate_remeshing_buoyancy(buoyancy) = nothing
validate_remeshing_buoyancy(::Nothing) = throw(ArgumentError("Remeshing requires a buoyancy."))

validate_physical_top(::PartialCellWithTop) = nothing
validate_physical_top(immersed_boundary) = throw(ArgumentError("A physical top requires PartialCellVerticalBoundaries."))

discard_tendency_history!(timestepper, clock) = nothing

function discard_tendency_history!(::QuasiAdamsBashforth2TimeStepper, clock)
    clock.last_Δt = Inf
    return nothing
end

@kernel function _compute_remeshed_top_height!(new_top_height, grid, old_top_height, η, θ, ice_draft, physical_top, ϕᵐ)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    underlying_grid = grid.underlying_grid

    kᵇ = bottom_cell(i, j, underlying_grid, grid.immersed_boundary)
    kᵗ = top_cell(i, j, underlying_grid, grid.immersed_boundary)
    kᵗ = ifelse(kᵇ > kᵗ, 0, kᵗ)
    zᵗ = top_height(i, j, grid)
    zᵇ = bottom_height(i, j, grid)
    rᵗ = rnode(i, j, Nz + 1, underlying_grid, c, c, f)
    ηᵢⱼ = @inbounds η[i, j, Nz + 1]

    Δr⁺ = Δrᵃᵃᶜ(i, j, min(kᵗ + 1, Nz), underlying_grid)
    Δrᵗ = Δrᵃᵃᶜ(i, j, max(kᵗ, 1),      underlying_grid)

    opens, covered, zⁱ = ice_cover(i, j, rᵗ, ice_draft)
    capped = zᵗ < rᵗ
    remeshable = (kᵗ > 0) & (capped | covered)

    zˡ = lowest_allowed_top(i, j, underlying_grid, zᵇ, opens)
    zᵖ = thick_top_cell_height(i, j, underlying_grid, clamp(zᵗ + ηᵢⱼ, zˡ, max(zˡ, zⁱ)), ϕᵐ)
    zⁿ = ifelse(physical_top, zᵖ, nearest_allowed_top(i, j, underlying_grid, zᵗ, ηᵢⱼ, zᵇ, opens))

    uncap = opens & capped
    cap   = !opens & !capped & (zⁿ < zᵗ)
    split = (ηᵢⱼ > θ * Δr⁺) & (zⁿ > zᵗ)
    merge = (ηᵢⱼ < -θ * Δrᵗ) & (zⁿ < zᵗ)
    moves = (abs(ηᵢⱼ) > θ * Δrᵗ) & (abs(zⁿ - zᵗ) > Δrᵗ / 1000)
    remeshed = remeshable & (uncap | cap | ifelse(physical_top, moves, split | merge))
    zⁿ = ifelse(uncap, rᵗ, zⁿ)

    # Unchanged columns keep the stored height, which partial cells reconstruct only to round-off
    @inbounds new_top_height[i, j, 1] = ifelse(remeshed, zⁿ, old_top_height[i, j, 1])
end

@inline function thick_top_cell_height(i, j, grid, z, ϕᵐ)
    Nz = size(grid, 3)
    kᶠ = 1
    for k in 1 : Nz + 1
        kᶠ = ifelse(rnode(i, j, k, grid, c, c, f) ≤ z, k, kᶠ)
    end
    rᶠ = rnode(i, j, kᶠ, grid, c, c, f)
    Δr = Δrᵃᵃᶜ(i, j, min(kᶠ, Nz), grid)
    ϕ = (z - rᶠ) / Δr
    return ifelse(ϕ < ϕᵐ / 2, rᶠ, ifelse(ϕ < ϕᵐ, rᶠ + ϕᵐ * Δr, z))
end

# Whether column `(i, j)` may open, whether it is covered by ice, and the base of the ice
@inline ice_cover(i, j, rᵗ, ::Nothing) = (false, false, rᵗ)

@inline function ice_cover(i, j, rᵗ, ice_draft)
    d = @inbounds ice_draft[i, j, 1]
    return (d == 0, d > 0, rᵗ - d)
end

# Lowest reference face whose cell beneath lies above the bottom, below the top of the domain unless `opens`
@inline function lowest_allowed_top(i, j, grid, zᵇ, opens)
    Nz = size(grid, 3)
    zʳ = zᵇ
    found = false
    for k in 2 : Nz + 1
        allowed = (rnode(i, j, k - 1, grid, c, c, f) ≥ zᵇ) & ((k ≤ Nz) | opens)
        zʳ = ifelse(allowed & !found, rnode(i, j, k, grid, c, c, f), zʳ)
        found = found | allowed
    end
    return zʳ
end

# Reference face nearest `zᵗ + η` whose cell beneath lies above the bottom, below the top of the domain unless `opens`
@inline function nearest_allowed_top(i, j, grid, zᵗ, η, zᵇ, opens)
    Nz = size(grid, 3)
    zⁿ = zᵗ
    found = false
    for k in 2 : Nz + 1
        rᶠ = rnode(i, j, k, grid, c, c, f)
        allowed = (rnode(i, j, k - 1, grid, c, c, f) ≥ zᵇ) & ((k ≤ Nz) | opens)
        nearer = abs(rᶠ - zᵗ - η) < abs(zⁿ - zᵗ - η)
        zⁿ = ifelse(allowed & (nearer | !found), rᶠ, zⁿ)
        found = found | allowed
    end
    return zⁿ
end

@kernel function _shift_free_surface_and_top_pressure!(η, Φ, grid, old_top_height, g)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    zᵗ = top_height(i, j, grid)
    Δzᵗ = zᵗ - @inbounds old_top_height[i, j, 1]
    rᵗ = rnode(i, j, Nz + 1, grid.underlying_grid, c, c, f)
    opened = (Δzᵗ > 0) & (zᵗ == rᵗ)
    @inbounds η[i, j, Nz + 1] -= Δzᵗ
    @inbounds Φ[i, j, 1] = ifelse(opened, zero(grid), Φ[i, j, 1] + g * Δzᵗ)
end
