
const c = Center()
const f = Face()

using ReactantCore: ReactantCore

# Halo layers that belong to the domain: one beyond an `Open` side
@inline left_domain_halo(::Type{<:TwoSided{Open}})         = 1
@inline left_domain_halo(topology)                         = 0
@inline right_domain_halo(::Type{<:TwoSided{<:Any, Open}}) = 1
@inline right_domain_halo(topology)                        = 0

function build_condition(Topo, side, dim, array::Bool)
    T     = :(topology(grid, $(findfirst(==(side), (:i, :j, :k)))))
    n     = array ? :(ReactantCore.materialize_traced_array($side)) : side
    left  = array ? :($n .< 1 - left_domain_halo($T))          : :($n < 1 - left_domain_halo($T))
    right = array ? :($n .> grid.$dim + right_domain_halo($T)) : :($n > grid.$dim + right_domain_halo($T))

    Topo == :BoundaryTopology      && return array ? :($left .| $right) : :($left | $right)
    Topo == :RightBoundaryTopology && return right
    return left
end

#####
##### Exterior node and peripheral node
#####

"""
$(TYPEDSIGNATURES)

Return `true` when the tracer cell at `i, j, k` is "external" to the domain boundary.

`inactive_cell`s include the halo cells beyond `Closed` sides, the halo cells past the first one beyond `Open` sides,
and cells within an immersed boundary.
Cells that are staggered with respect to tracer cells and which lie _on_ the boundary are considered active.
"""
@inline inactive_cell(i, j, k, grid) = false
@inline active_cell(i, j, k, grid) = !inactive_cell(i, j, k, grid)

const RightBoundaryTopology = TwoSided{Connected, <:BoundarySide}
const LeftBoundaryTopology  = TwoSided{<:BoundarySide, <:Union{CommunicatingSide, CenterFolded, FaceFolded}}

# Metaprogramming over the permutations of directions bounded on both sides, on the right, and on the left
Topos = (:BoundaryTopology, :RightBoundaryTopology, :LeftBoundaryTopology)

for PrimaryTopo in Topos

    xcondition = build_condition(PrimaryTopo, :i, :Nx, false)
    ycondition = build_condition(PrimaryTopo, :j, :Ny, false)
    zcondition = build_condition(PrimaryTopo, :k, :Nz, false)

    xcondition_ar = build_condition(PrimaryTopo, :i, :Nx, true)
    ycondition_ar = build_condition(PrimaryTopo, :j, :Ny, true)
    zcondition_ar = build_condition(PrimaryTopo, :k, :Nz, true)

    @eval begin
        XBoundedGrid = AbstractGrid{<:Any, <:$PrimaryTopo}
        YBoundedGrid = AbstractGrid{<:Any, <:Any, <:$PrimaryTopo}
        ZBoundedGrid = AbstractGrid{<:Any, <:Any, <:Any, <:$PrimaryTopo}

        @inline inactive_cell(i, j, k, grid::XBoundedGrid) = $xcondition
        @inline inactive_cell(i::AbstractArray, j::AbstractArray, k::AbstractArray, grid::XBoundedGrid) = $xcondition_ar
        @inline inactive_cell(i, j, k, grid::YBoundedGrid) = $ycondition
        @inline inactive_cell(i::AbstractArray, j::AbstractArray, k::AbstractArray, grid::YBoundedGrid) = $ycondition_ar
        @inline inactive_cell(i, j, k, grid::ZBoundedGrid) = $zcondition
        @inline inactive_cell(i::AbstractArray, j::AbstractArray, k::AbstractArray, grid::ZBoundedGrid) = $zcondition_ar
    end

    for SecondaryTopo in Topos

        xycondition = :( $xcondition | $(build_condition(SecondaryTopo, :j, :Ny, false)))
        xzcondition = :( $xcondition | $(build_condition(SecondaryTopo, :k, :Nz, false)))
        yzcondition = :( $ycondition | $(build_condition(SecondaryTopo, :k, :Nz, false)))

        xycondition_ar = :( $xcondition_ar .| $(build_condition(SecondaryTopo, :j, :Ny, true)))
        xzcondition_ar = :( $xcondition_ar .| $(build_condition(SecondaryTopo, :k, :Nz, true)))
        yzcondition_ar = :( $ycondition_ar .| $(build_condition(SecondaryTopo, :k, :Nz, true)))

        @eval begin
            XYBoundedGrid = AbstractGrid{<:Any, <:$PrimaryTopo, <:$SecondaryTopo}
            XZBoundedGrid = AbstractGrid{<:Any, <:$PrimaryTopo, <:Any, <:$SecondaryTopo}
            YZBoundedGrid = AbstractGrid{<:Any, <:Any, <:$PrimaryTopo, <:$SecondaryTopo}

            @inline inactive_cell(i, j, k, grid::XYBoundedGrid) = $xycondition
            @inline inactive_cell(i::AbstractArray, j::AbstractArray, k::AbstractArray, grid::XYBoundedGrid) = $xycondition_ar
            @inline inactive_cell(i, j, k, grid::XZBoundedGrid) = $xzcondition
            @inline inactive_cell(i::AbstractArray, j::AbstractArray, k::AbstractArray, grid::XZBoundedGrid) = $xzcondition_ar
            @inline inactive_cell(i, j, k, grid::YZBoundedGrid) = $yzcondition
            @inline inactive_cell(i::AbstractArray, j::AbstractArray, k::AbstractArray, grid::YZBoundedGrid) = $yzcondition_ar
        end

        for TertiaryTopo in Topos
            xyzcondition = :( $xycondition | $(build_condition(TertiaryTopo, :k, :Nz, false)))
            xyzcondition_ar = :( $xyzcondition .| $(build_condition(TertiaryTopo, :k, :Nz, true)))

            @eval begin
                XYZBoundedGrid = AbstractGrid{<:Any, <:$PrimaryTopo, <:$SecondaryTopo, <:$TertiaryTopo}

                @inline inactive_cell(i, j, k, grid::XYZBoundedGrid) = $xyzcondition
                @inline inactive_cell(i::AbstractArray, j::AbstractArray, k::AbstractArray, grid::XYZBoundedGrid) = $xyzcondition_ar
            end
        end
    end
end

"""
$(TYPEDSIGNATURES)

Return `true` when the location `(LX, LY, LZ)` is "inactive" and thus not directly
associated with an "active" cell.

For `Face` locations, this means the node is surrounded by `inactive_cell`s:
the interfaces of "active" cells are _not_ `inactive_node`.

For `Center` locations, this means the direction is `Bounded` and that the
cell or interface centered on the location is completely outside the active
region of the grid.
"""
# The two columns `(i⁻, j⁻)` and `(i⁺, j⁺)` that the x-face or y-face `(i, j)` separates. Every quantity of a face that
# is built from its two columns goes through these, because on some grids the columns are not the index neighbors:
# the corner halos of a cubed sphere panel stand for different cells along x and along y.
@inline x_face_columns(i, j, grid) = (i-1, j, i, j)
@inline y_face_columns(i, j, grid) = (i, j-1, i, j)

@inline function inactive_cells_of_x_face(i, j, k, grid)
    i⁻, j⁻, i⁺, j⁺ = x_face_columns(i, j, grid)
    return inactive_cell(i⁻, j⁻, k, grid), inactive_cell(i⁺, j⁺, k, grid)
end

@inline function inactive_cells_of_y_face(i, j, k, grid)
    i⁻, j⁻, i⁺, j⁺ = y_face_columns(i, j, grid)
    return inactive_cell(i⁻, j⁻, k, grid), inactive_cell(i⁺, j⁺, k, grid)
end

@inline inactive_node(i, j, k, grid, LX, LY, LZ) = inactive_cell(i, j, k, grid)

@inline inactive_node(i, j, k, grid, ::Face, LY, LZ) = (&)(inactive_cells_of_x_face(i, j, k, grid)...)
@inline inactive_node(i, j, k, grid, LX, ::Face, LZ) = (&)(inactive_cells_of_y_face(i, j, k, grid)...)
@inline inactive_node(i, j, k, grid, LX, LY, ::Face) = inactive_cell(i, j, k, grid) & inactive_cell(i, j, k-1, grid)

@inline inactive_node(i, j, k, grid, ::Face, ::Face, LZ) = inactive_node(i, j, k, grid, c, f, c) & inactive_node(i-1, j, k, grid, c, f, c)
@inline function inactive_node(i, j, k, grid, ::Face, LY, ::Face)
    i⁻, j⁻, i⁺, j⁺ = x_face_columns(i, j, grid)
    return inactive_node(i⁻, j⁻, k, grid, c, c, f) & inactive_node(i⁺, j⁺, k, grid, c, c, f)
end
@inline inactive_node(i, j, k, grid, LX, ::Face, ::Face) = inactive_node(i, j, k, grid, c, f, c) & inactive_node(i, j, k-1, grid, c, f, c)

@inline inactive_node(i, j, k, grid, ::Face, ::Face, ::Face) = inactive_node(i, j, k, grid, c, f, f) & inactive_node(i-1, j, k, grid, c, f, f)

# Fallback for non-immersed grids, ImmersedBoundaries extends this for `ImmersedBoundaryGrid`.
@inline immersed_inactive_node(i, j, k, grid, LX, LY, LZ) = false

"""
$(TYPEDSIGNATURES)

The opposite of inactive_node(args...).
"""
@inline active_node(args...) = !inactive_node(args...)

"""
$(TYPEDSIGNATURES)

Return `true` when the location `(LX, LY, LZ)`, is _either_ inactive or
lies on the boundary between inactive and active cells in a `Bounded` direction.
"""
@inline peripheral_node(i, j, k, grid, LX, LY, LZ) = inactive_cell(i, j, k, grid)

@inline peripheral_node(i, j, k, grid, ::Face, LY, LZ) = (|)(inactive_cells_of_x_face(i, j, k, grid)...)
@inline peripheral_node(i, j, k, grid, LX, ::Face, LZ) = (|)(inactive_cells_of_y_face(i, j, k, grid)...)
@inline peripheral_node(i, j, k, grid, LX, LY, ::Face) = inactive_cell(i, j, k, grid) | inactive_cell(i, j, k-1, grid)

@inline peripheral_node(i, j, k, grid, ::Face, ::Face, LZ) = peripheral_node(i, j, k, grid, c, f, c) | peripheral_node(i-1, j, k, grid, c, f, c)
@inline function peripheral_node(i, j, k, grid, ::Face, LY, ::Face)
    i⁻, j⁻, i⁺, j⁺ = x_face_columns(i, j, grid)
    return peripheral_node(i⁻, j⁻, k, grid, c, c, f) | peripheral_node(i⁺, j⁺, k, grid, c, c, f)
end
@inline peripheral_node(i, j, k, grid, LX, ::Face, ::Face) = peripheral_node(i, j, k, grid, c, f, c) | peripheral_node(i, j, k-1, grid, c, f, c)

@inline peripheral_node(i, j, k, grid, ::Face, ::Face, ::Face) = peripheral_node(i, j, k, grid, c, f, f) | peripheral_node(i-1, j, k, grid, c, f, f)

# Fallback for non-immersed grids, ImmersedBoundaries extends this for `ImmersedBoundaryGrid`.
@inline immersed_peripheral_node(i, j, k, grid, LX, LY, LZ) = false

"""
$(TYPEDSIGNATURES)

Return `true` when the location `(LX, LY, LZ)` lies on a boundary.
"""
@inline boundary_node(i, j, k, grid, LX, LY, LZ) = peripheral_node(i, j, k, grid, LX, LY, LZ) & !inactive_node(i, j, k, grid, LX, LY, LZ)

"""
$(TYPEDSIGNATURES)

Return `true` when the location `(LX, LY, LZ)` is the active cell just above the bottom.
"""
@inline bottommost_active_node(i, j, k, grid, LX, LY, LZ) = active_node(i, j, k, grid, LX, LY, LZ) & inactive_node(i, j, k - 1, grid, LX, LY, LZ)

"""
$(TYPEDSIGNATURES)

Return `true` when the location `(LX, LY, LZ)` is the active cell just below the top.
"""
@inline topmost_active_node(i, j, k, grid, LX, LY, LZ) = active_node(i, j, k, grid, LX, LY, LZ) & inactive_node(i, j, k + 1, grid, LX, LY, LZ)
