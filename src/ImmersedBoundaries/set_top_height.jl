#####
##### Changing the immersed top of an existing grid
#####

"""
$(TYPEDSIGNATURES)

Set the immersed top of `grid` to `top_height` in place, adjusting it to the grid exactly as when
`grid` was built. `top_height` may be anything accepted by `set!`, such as a number, an array, a
function of `(x, y)` or a two-dimensional field.

Only the top height and the immersed cells it defines change; the active cells maps, the `top_load` and
the grid stretching of a `MutableVerticalDiscretization` are left as they are. A column that the top closes
stays closed.

Example
=======

```jldoctest
julia> using Oceananigans

julia> using Oceananigans.ImmersedBoundaries: set_top_height!, top_height_field

julia> underlying_grid = RectilinearGrid(size=(2, 2, 10), x=(0, 1), y=(0, 1), z=(-100, 0));

julia> grid = ImmersedBoundaryGrid(underlying_grid, GridFittedVerticalBoundaries(bottom_height=-100, top_height=-40));

julia> set_top_height!(grid, (x, y) -> x < 0.5 ? -30 : -60);

julia> interior(top_height_field(grid))[:, 1, 1]
2-element Vector{Float64}:
 -30.0
 -60.0
```
"""
function set_top_height!(grid::ImmersedTopIBG, top_height)
    ib     = grid.immersed_boundary
    top    = top_height_field(grid)
    bottom = stored_field(ib.bottom_height, grid.underlying_grid)

    set_bottom_height!(top, top_height)
    @apply_regionally compute_numerical_heights!(bottom, top, grid.underlying_grid, ib)
    fill_halo_regions!(top)
    fill_halo_regions!(bottom)
    compute_vertical_boundary_indices!(grid)

    return grid
end

function compute_vertical_boundary_indices!(grid::ImmersedTopIBG)
    ib = grid.immersed_boundary
    @apply_regionally compute_cell_indices!(grid.underlying_grid, ib, bottom_index(ib), top_index(ib), ib.bottom_height, ib.top_height)
    compute_partial_cell_spacings!(grid, ib)
    return nothing
end

compute_partial_cell_spacings!(grid, ib::GridFittedVerticalBoundaries) = nothing

function compute_partial_cell_spacings!(grid, ib::PartialCellVerticalBoundaries)
    @apply_regionally compute_partial_cell_reciprocal_spacings!(ib.Δr⁻¹ᶜᶜᶜᵇ, ib.Δr⁻¹ᶜᶜᶠᵇ, grid, ib.fractional_bottom_index, 1)
    @apply_regionally compute_partial_cell_reciprocal_spacings!(ib.Δr⁻¹ᶜᶜᶜᵗ, ib.Δr⁻¹ᶜᶜᶠᵗ, grid, ib.fractional_top_index, 0)
    return nothing
end

bottom_index(ib::GridFittedVerticalBoundaries)  = ib.bottom_cell_index
bottom_index(ib::PartialCellVerticalBoundaries) = ib.fractional_bottom_index
top_index(ib::GridFittedVerticalBoundaries)  = ib.top_cell_index
top_index(ib::PartialCellVerticalBoundaries) = ib.fractional_top_index

stored_field(height, grid) = height_field(height, grid)
stored_field(::Nothing, grid) = nothing

# Cells beneath the top are mapped as active so that the maps survive any change of the top
unmaterialized_bottom_boundary(ib::GridFittedWithTop, bottom_height)  = GridFittedBottom(bottom_height, ib.immersed_condition)
unmaterialized_bottom_boundary(ib::PartialCellWithTop, bottom_height) = PartialCellBottom(bottom_height, ib.minimum_fractional_cell_height)

function bottom_boundary(grid, ib)
    bottom_height = something(ib.bottom_height, first(z_domain(grid)))
    return materialize_immersed_boundary(grid, unmaterialized_bottom_boundary(ib, bottom_height))
end

active_cells_maps(grid, ib::Union{GridFittedWithTop, PartialCellWithTop}, regions) = active_cells_maps(grid, bottom_boundary(grid, ib), regions)

build_active_z_columns(grid, ib::Union{GridFittedWithTop, PartialCellWithTop}) = build_active_z_columns(grid, bottom_boundary(grid, ib))

"""
$(TYPEDSIGNATURES)

Copy the bottom height, top height and `top_load` of `source` into `target`, a grid with the same
interior but possibly wider halos, such as the grid of a `SplitExplicitFreeSurface` with extended halos.
"""
match_immersed_top!(target, source) = nothing

function match_immersed_top!(target::ImmersedTopIBG, source::ImmersedTopIBG)
    target === source && return nothing
    copy_interior!(bottom_height_field(target), bottom_height_field(source))
    copy_interior!(top_height_field(target), top_height_field(source))
    copy_interior!(top_load_field(target), top_load_field(source))
    compute_vertical_boundary_indices!(target)
    return nothing
end

top_load_field(grid) = stored_field(grid.immersed_boundary.top_load, grid.underlying_grid)

copy_interior!(::Nothing, ::Nothing) = nothing

function copy_interior!(target, source)
    copyto!(interior(target), interior(source))
    fill_halo_regions!(target)
    return nothing
end
