using KernelAbstractions: @kernel, @index

using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.BuoyancyFormulations: buoyancy_perturbationᶜᶜᶜ, ĝ_z
using Oceananigans.Grids: rnode, c, f
using Oceananigans.ImmersedBoundaries: top_load_field, bottom_height, top_height
using Oceananigans.Utils: launch!

using .NonhydrostaticModels: upper_half_spacing, lower_half_spacing

"""
$(TYPEDSIGNATURES)

Set the `top_load` of the immersed top of `model` to the weight of a floating top, such as an ice shelf,
whose base in hydrostatic equilibrium lies `ice_draft` below the top of the domain `rᵗ`.

The potential of each column is

```math
Φ = Φᵃ(zᵈ) + g (zᵗ - zᵈ) ,   zᵈ = max(rᵗ - d, zᶠ) ,
```

where `d` is the `ice_draft`, `zᵗ` the `top_height` of the column, `g` the gravitational acceleration of the
free surface, and `Φᵃ(zᵈ)` the hydrostatic pressure anomaly of `reference_tracers` integrated from `rᵗ` down
to the floating base `zᵈ`. `Φ` equals the potential of `TopLoad` when `zᵗ = rᵗ - d` and vanishes without ice.

The floating base is limited to the top `zᶠ` of the reference cell above the bottom, so grounded ice rests on
a thin film of water that is never squeezed out (Goldberg et al., 2018).

`ice_draft` is a two-dimensional `Field{Center, Center, Nothing}` and `reference_tracers` a `NamedTuple` of the
tracer fields required by the buoyancy of `model`.

Example
=======

```jldoctest
julia> using Oceananigans

julia> using Oceananigans.Models: update_top_load!

julia> underlying_grid = RectilinearGrid(size=(4, 10), y=(0, 4), z=(-100, 0), topology=(Flat, Bounded, Bounded));

julia> top_height(y) = y < 2 ? -40 : 0;

julia> reference_tracers = (; b = (y, z) -> 1e-5 * z);

julia> top_load = TopLoad(BuoyancyTracer(), reference_tracers);

julia> grid = ImmersedBoundaryGrid(underlying_grid, GridFittedVerticalBoundaries(; bottom_height=-100, top_height, top_load));

julia> model = HydrostaticFreeSurfaceModel(grid; tracers=:b, buoyancy=BuoyancyTracer());

julia> b = CenterField(underlying_grid);

julia> set!(b, reference_tracers.b);

julia> ice_draft = Field{Center, Center, Nothing}(grid);

julia> set!(ice_draft, y -> y < 1 ? 40 : y < 2 ? 41 : 0);

julia> update_top_load!(model, ice_draft, (; b));

julia> grid.immersed_boundary.top_load[1, 1:4, 1]
4-element Vector{Float64}:
 0.008
 9.8151
 0.0
 0.0
```
"""
function update_top_load!(model, ice_draft, reference_tracers)
    grid = model.grid
    validate_remeshing_top_load(grid.immersed_boundary.top_load)
    validate_remeshing_buoyancy(model.buoyancy)

    g = convert(eltype(grid), model.free_surface.gravitational_acceleration)
    Φ = grid.immersed_boundary.top_load
    launch!(architecture(grid), grid, :xy, _compute_floating_top_load!, Φ, grid, ice_draft, g, model.buoyancy, reference_tracers)
    fill_halo_regions!(top_load_field(grid))

    return nothing
end

@kernel function _compute_floating_top_load!(Φ, grid, ice_draft, g, buoyancy, C)
    i, j = @index(Global, NTuple)
    rᵗ = rnode(i, j, grid.Nz + 1, grid.underlying_grid, c, c, f)
    zᵗ = top_height(i, j, grid)
    zᵈ = max(rᵗ - @inbounds(ice_draft[i, j, 1]), film_top(i, j, grid))
    Φᵃ = displaced_water_pressure(i, j, grid, zᵈ, buoyancy, C)
    @inbounds Φ[i, j, 1] = Φᵃ + g * (zᵗ - zᵈ)
end

# Top of the thinnest film of water a merge leaves beneath grounded ice
@inline film_top(i, j, grid) = lowest_allowed_top(i, j, grid.underlying_grid, bottom_height(i, j, grid), false)

"""
$(TYPEDSIGNATURES)

Return `true` if the floating base of the ice of column `(i, j)`, `ice_draft` below the top of the domain,
lies at or below the top of the thin film of water beneath grounded ice. Kernel function.
"""
@inline function grounded_ice(i, j, grid, ice_draft)
    rᵗ = rnode(i, j, grid.Nz + 1, grid.underlying_grid, c, c, f)
    return rᵗ - @inbounds(ice_draft[i, j, 1]) ≤ film_top(i, j, grid)
end

# Reference pressure at the center of the cell holding zᵈ minus that of the partial cell below zᵈ
@inline function displaced_water_pressure(i, j, ibg, zᵈ, buoyancy, C)
    grid = ibg.underlying_grid
    ĝ = - ĝ_z(buoyancy)
    pᶠ = zero(ĝ)
    Φᵃ = zero(ĝ)

    for k in ibg.Nz : -1 : 1
        bᵏ = buoyancy_perturbationᶜᶜᶜ(i, j, k, ibg, buoyancy.formulation, C)

        zᶜ = rnode(i, j, k,     grid, c, c, c)
        z⁺ = rnode(i, j, k + 1, grid, c, c, f)
        z⁻ = rnode(i, j, k,     grid, c, c, f)
        Δr⁺ = upper_half_spacing(i, j, k, grid)
        Δr⁻ = lower_half_spacing(i, j, k, grid)

        δr = zᵈ - zᶜ
        pᵈ = ĝ * bᵏ * (max(zero(δr), δr) * Δr⁺ / (z⁺ - zᶜ) +
                       min(zero(δr), δr) * Δr⁻ / (zᶜ - z⁻))
        pᶜ = pᶠ + ĝ * bᵏ * Δr⁺

        Φᵃ = ifelse((z⁻ < zᵈ) & (zᵈ ≤ z⁺), pᶜ - pᵈ, Φᵃ)
        pᶠ = pᶜ + ĝ * bᵏ * Δr⁻
    end

    return Φᵃ
end
