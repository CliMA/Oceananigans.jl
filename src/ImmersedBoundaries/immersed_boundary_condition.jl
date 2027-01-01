using Oceananigans.BoundaryConditions: BoundaryConditions, BoundaryCondition, DefaultBoundaryCondition, FBC, Flux, GBC,
                                       IEFBC, LeftBoundary, RightBoundary, VBC, bc_str, needs_implicit_solver,
                                       regularize_boundary_condition, regularize_immersed_boundary_condition

struct ImmersedBoundaryCondition{W, E, S, N, B, T}
    west :: W
    east :: E
    south :: S
    north :: N
    bottom :: B
    top :: T
end

const IBC = ImmersedBoundaryCondition

BoundaryConditions.bc_str(::IBC) = "ImmersedBoundaryCondition"

Base.summary(ibc::IBC) =
    string(bc_str(ibc), " with ",
           "west=", bc_str(ibc.west), ", ",
           "east=", bc_str(ibc.east), ", ",
           "south=", bc_str(ibc.south), ", ",
           "north=", bc_str(ibc.north), ", ",
           "bottom=", bc_str(ibc.bottom), ", ",
           "top=", bc_str(ibc.top))

Base.show(io::IO, ibc::IBC) =
    print(io, "ImmersedBoundaryCondition:", "\n",
              "├── west: ", summary(ibc.west), "\n",
              "├── east: ", summary(ibc.east), "\n",
              "├── south: ", summary(ibc.south), "\n",
              "├── north: ", summary(ibc.north), "\n",
              "├── bottom: ", summary(ibc.bottom), "\n",
              "└── top: ", summary(ibc.top))

"""
$(SIGNATURES)

Return an `ImmersedBoundaryCondition` with conditions on individual cell
`interfaces ∈ (west, east, south, north, bottom, top)` between the fluid
and the immersed boundary.
"""
function ImmersedBoundaryCondition(; west = nothing,
                                     east = nothing,
                                     south = nothing,
                                     north = nothing,
                                     bottom = nothing,
                                     top = nothing)

    return ImmersedBoundaryCondition(west, east, south, north, bottom, top)
end

BoundaryConditions.needs_implicit_solver(ibc::ImmersedBoundaryCondition) = needs_implicit_solver(ibc.bottom) | needs_implicit_solver(ibc.top)

function BoundaryConditions.validate_immersed_implicit_explicit_flux(ibc::ImmersedBoundaryCondition)
    for facet in (ibc.west, ibc.east, ibc.south, ibc.north)
        facet isa IEFBC && error("IMEXTimeDiscretization is supported only on the bottom and top facets of an ImmersedBoundaryCondition")
    end
    return nothing
end

#####
##### Boundary condition "regularization"
#####

const ZFBC = BoundaryCondition{<:Flux, Nothing}
BoundaryConditions.regularize_immersed_boundary_condition(ibc::ZFBC, ibg::IBG, args...) = ibc # keep it

BoundaryConditions.regularize_immersed_boundary_condition(default::DefaultBoundaryCondition, ibg::IBG, loc, field_name, args...) =
    regularize_immersed_boundary_condition(default.boundary_condition, ibg, loc, field_name, args...)

# Convert certain non-immersed boundary conditions to immersed boundary conditions
function BoundaryConditions.regularize_immersed_boundary_condition(ibc::Union{VBC, GBC, FBC}, ibg::IBG, loc, field_name, args...)
    _ibc = ImmersedBoundaryCondition(Tuple(ibc for i=1:6)...)
    regularize_immersed_boundary_condition(_ibc, ibg, loc, field_name, args...)
end

"""
$(TYPEDSIGNATURES)
"""
function BoundaryConditions.regularize_immersed_boundary_condition(bc::IBC, grid, loc, field_name, prognostic_field_names)

    west   = isa(loc[1], Center) ? regularize_boundary_condition(bc.west,   grid, loc, 1, LeftBoundary,  prognostic_field_names) : nothing
    east   = isa(loc[1], Center) ? regularize_boundary_condition(bc.east,   grid, loc, 1, RightBoundary, prognostic_field_names) : nothing
    south  = isa(loc[2], Center) ? regularize_boundary_condition(bc.south,  grid, loc, 2, LeftBoundary,  prognostic_field_names) : nothing
    north  = isa(loc[2], Center) ? regularize_boundary_condition(bc.north,  grid, loc, 2, RightBoundary, prognostic_field_names) : nothing
    bottom = isa(loc[3], Center) ? regularize_boundary_condition(bc.bottom, grid, loc, 3, LeftBoundary,  prognostic_field_names) : nothing
    top    = isa(loc[3], Center) ? regularize_boundary_condition(bc.top,    grid, loc, 3, RightBoundary, prognostic_field_names) : nothing

    return ImmersedBoundaryCondition(; west, east, south, north, bottom, top)
end

Adapt.adapt_structure(to, bc::ImmersedBoundaryCondition) = ImmersedBoundaryCondition(Adapt.adapt(to, bc.west),
                                                                                     Adapt.adapt(to, bc.east),
                                                                                     Adapt.adapt(to, bc.south),
                                                                                     Adapt.adapt(to, bc.north),
                                                                                     Adapt.adapt(to, bc.bottom),
                                                                                     Adapt.adapt(to, bc.top))

BoundaryConditions.update_boundary_condition!(bc::ImmersedBoundaryCondition, args...) = nothing
