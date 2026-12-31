using Oceananigans.BoundaryConditions: FieldBoundaryConditions,
                                       DefaultBoundaryCondition,
                                       regularize_boundary_condition,
                                       assumed_field_location,
                                       regularize_immersed_boundary_condition,
                                       LeftBoundary,
                                       RightBoundary,
                                       pivot_shift,
                                       BoundaryConditions
using Oceananigans.Grids: Grids, SerialFoldedTopology
using Oceananigans.Operators: Operators

# A tripolar grid is always between 0 and 360 in longitude
# and always caps at the north pole (90°N)
Grids.x_domain(grid::TripolarGridOfSomeKind) = 0, 360
Grids.y_domain(grid::TripolarGridOfSomeKind) = minimum(parent(grid.φᶠᶠᵃ)), 90

fold_pivot(grid::TripolarGrid) = fold_pivot(grid.conformal_mapping)
fold_pivot(grid::ImmersedBoundaryGrid) = fold_pivot(grid.underlying_grid)

@inline function Operators.north_fold_index(i, grid::TripolarGridOfSomeKind)
    i′ = grid.Nx - i + 1 + pivot_shift(fold_pivot(grid))
    return ifelse(i′ < 1, i′ + grid.Nx, i′) # i′ = 0 only for the T-pivot column i = Nx
end

north_fold_boundary_condition(grid::TripolarGridOfSomeKind, sign = 1) = BoundaryCondition(Zipper{fold_pivot(grid)}(), sign)

BoundaryConditions.vector_component_boundary_conditions(grid::TripolarGridOfSomeKind, location) =
    FieldBoundaryConditions(grid, location; north = north_fold_boundary_condition(grid, -1))

const SerialTRG = TripolarGridOfSomeKind{<:Any, <:Any, <:SerialFoldedTopology}

#####
##### North fold BC Regularization
#####

# We add `regularize_boundary_condition` methods that pass the zipper BC sign as an extra arg.

# DefaultBC on a serial tripolar → local `Zipper` with sign
BoundaryConditions.regularize_boundary_condition(::DefaultBoundaryCondition, grid::SerialTRG, loc, dim, bound, prognostic_names, sign) =
    north_fold_boundary_condition(grid, sign)

# User-supplied BC on a serial tripolar → pass through (Field validates later).
# `bc::BoundaryCondition` disambiguates against the generic method at BoundaryConditions.jl:244.
BoundaryConditions.regularize_boundary_condition(bc::BoundaryCondition, grid::SerialTRG, loc, dim, bound, prognostic_names, sign) = bc

# Only to solve the ambiguities (this method should never be used)
BoundaryConditions.regularize_boundary_condition(bc::BoundaryConditions.RBC, grid::SerialTRG, loc, dim, bound, prognostic_names, sign) = bc

function BoundaryConditions.regularize_field_boundary_conditions(bcs::FieldBoundaryConditions,
                                                                 grid::TripolarGridOfSomeKind,
                                                                 field_name::Symbol,
                                                                 prognostic_names=nothing)

    loc  = assumed_field_location(field_name)
    sign = field_name == :u ||
           field_name == :v ||
           field_name == :U ||
           field_name == :V ? -1 : 1

    west   = regularize_boundary_condition(bcs.west,   grid, loc, 1, LeftBoundary,  prognostic_names)
    east   = regularize_boundary_condition(bcs.east,   grid, loc, 1, RightBoundary, prognostic_names)
    south  = regularize_boundary_condition(bcs.south,  grid, loc, 2, LeftBoundary,  prognostic_names)
    north  = regularize_boundary_condition(bcs.north,  grid, loc, 2, RightBoundary, prognostic_names, sign)
    bottom = regularize_boundary_condition(bcs.bottom, grid, loc, 3, LeftBoundary,  prognostic_names)
    top    = regularize_boundary_condition(bcs.top,    grid, loc, 3, RightBoundary, prognostic_names)

    immersed = regularize_immersed_boundary_condition(bcs.immersed, grid, loc, field_name, prognostic_names)

    return FieldBoundaryConditions(west, east, south, north, bottom, top, immersed)
end

BoundaryConditions.default_auxiliary_bc(grid::TripolarGridOfSomeKind, ::Val{:north}, loc) = north_fold_boundary_condition(grid)
BoundaryConditions.default_auxiliary_bc(grid::TripolarGridOfSomeKind, ::Val{:north}, loc::Tuple{<:Any, Nothing, <:Any}) = nothing
