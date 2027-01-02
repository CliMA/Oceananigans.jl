using Adapt: Adapt

using Oceananigans: instantiated_location
using Oceananigans.AbstractOperations: Ax, Ay, Az, grid_metric_operation
using Oceananigans.BoundaryConditions: BoundaryCondition, NormalFlow, West, East, South, North, Bottom, Top
using Oceananigans.Fields: Center, Face


"""
    BoundaryAdjacentMean(grid, side;
                         flux_field::FF = boundary_reduced_field(side, grid),
                         value::BV = Ref(zero(grid)))

Store the area-weighted mean `value` of the velocity normal to `side` over the faces next to it, for use as the
condition of a `NormalFlowBoundaryCondition`. Models update it before every halo fill. It can also be updated by
calling

```jldoctest
julia> using Oceananigans

julia> using Oceananigans.Models: BoundaryAdjacentMean

julia> using Oceananigans.BoundaryConditions: East

julia> grid = RectilinearGrid(size = (16, 16, 16), extent = (3, 4, 5));

julia> u = XFaceField(grid);

julia> set!(u, (x, y, z) -> sin(2π * y / 4)); # hide output

julia> bam = BoundaryAdjacentMean(grid, East())
BoundaryAdjacentMean: (0.0)

julia> bam(East(), u); # computes boundary-adjacent mean

julia> abs(bam.value[]) < 1e-10  # essentially zero
true
```
"""
struct BoundaryAdjacentMean{FF, BV}
    flux_field :: FF
         value :: BV

    BoundaryAdjacentMean(grid, side;
                         flux_field::FF = boundary_reduced_field(side, grid),
                         value::BV = Ref(zero(grid))) where {FF, BV} =
        new{FF, BV}(flux_field, value)
end

@inline (bam::BoundaryAdjacentMean)(args...) = bam.value[]

# Kernels read the mean computed on the host
Adapt.adapt_structure(to, bam::BoundaryAdjacentMean) = bam.value[]

Base.show(io::IO, bam::BoundaryAdjacentMean) = print(io, summary(bam))
Base.summary(bam::BoundaryAdjacentMean) = "BoundaryAdjacentMean: ($(bam.value[]))"

# Located like the normal velocity, at the faces normal to the side
@inline boundary_reduced_field(::Union{West, East}, grid)   = Field{Face, Nothing, Nothing}(grid)
@inline boundary_reduced_field(::Union{South, North}, grid) = Field{Nothing, Face, Nothing}(grid)
@inline boundary_reduced_field(::Union{Bottom, Top}, grid)  = Field{Nothing, Nothing, Face}(grid)

@inline boundary_normal_area(::Union{West, East}, grid)   = grid_metric_operation((Face, Center, Center), Ax, grid)
@inline boundary_normal_area(::Union{South, North}, grid) = grid_metric_operation((Center, Face, Center), Ay, grid)
@inline boundary_normal_area(::Union{Bottom, Top}, grid)  = grid_metric_operation((Center, Center, Face), Az, grid)

@inline first_interior_index(::Center) = 1
@inline first_interior_index(::Face) = 2

@inline boundary_adjacent_indices(::West,   grid, loc) = first_interior_index(loc[1]), 1, 1
@inline boundary_adjacent_indices(::East,   grid, loc) = size(grid, 1), 1, 1
@inline boundary_adjacent_indices(::South,  grid, loc) = 1, first_interior_index(loc[2]), 1
@inline boundary_adjacent_indices(::North,  grid, loc) = 1, size(grid, 2), 1
@inline boundary_adjacent_indices(::Bottom, grid, loc) = 1, 1, first_interior_index(loc[3])
@inline boundary_adjacent_indices(::Top,    grid, loc) = 1, 1, size(grid, 3)


# Computes the boundary mean and stores it.
function (bam::BoundaryAdjacentMean)(side, u)
    grid = u.grid

    loc = instantiated_location(u)
    iB, jB, kB = boundary_adjacent_indices(side, grid, loc)
    An = boundary_normal_area(side, grid)

    # get the total flux
    sum!(bam.flux_field, u * An)

    bam.value[] = @allowscalar bam.flux_field[iB, jB, kB]

    # get the normalizing area
    sum!(bam.flux_field, An)

    bam.value[] /= @allowscalar bam.flux_field[iB, jB, kB]

    return nothing
end

const MOOBC = BoundaryCondition{<:NormalFlow, <:BoundaryAdjacentMean}
@inline BoundaryConditions.update_boundary_condition!(bc::MOOBC, side, u, model) = bc.condition(side, u)

# Public dispatcher over the per-side area helpers defined in `boundary_transport.jl`.
boundary_total_area(::West,   grid) = get_west_area(grid)
boundary_total_area(::East,   grid) = get_east_area(grid)
boundary_total_area(::South,  grid) = get_south_area(grid)
boundary_total_area(::North,  grid) = get_north_area(grid)
boundary_total_area(::Bottom, grid) = get_bottom_area(grid)
boundary_total_area(::Top,    grid) = get_top_area(grid)
