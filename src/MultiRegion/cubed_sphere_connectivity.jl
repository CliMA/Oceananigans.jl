using Oceananigans.Grids: cpu_face_constructor_x, cpu_face_constructor_y, cpu_face_constructor_z, default_indices

using Rotations: RotX, RotY, RotZ, RotMatrix3

# Rotations of adjacent regions with respect to host region.
# Transforming host indices into the adjacent region coordinate system
# _inverts_ this rotation.
struct ↺ end
struct ↻ end

# Normalize all panel rotations to `RotMatrix3{Float64}` so every panel shares one
# concrete `CubedSphereConformalMapping` / `OrthogonalSphericalShellGrid` type.
default_rotations = map(RotMatrix3{Float64},
                        (RotX(π/2) * RotY(π/2),
                         RotY(π) * RotX(-π/2),
                         RotZ(π),
                         RotX(π) * RotY(-π/2),
                         RotY(π/2) * RotX(π/2),
                         RotZ(π/2) * RotX(π)))

struct CubedSphereConnectivity{C, R}
    connections :: C
    rotations :: R
end

function CubedSphereConnectivity(partition::CubedSpherePartition, rotations::Tuple = default_rotations)
    regions = MultiRegionObject(Tuple(1:length(partition)))
    rotations = MultiRegionObject(rotations)
    @apply_regionally connectivity = find_regional_connectivities(regions, partition)

    return CubedSphereConnectivity(connectivity, rotations)
end

@inline Utils.getregion(connectivity::CubedSphereConnectivity, r) = _getregion(connectivity.connections, r)
@inline Utils._getregion(connectivity::CubedSphereConnectivity, r) = getregion(connectivity.connections, r)

@inline _encode_cubed_sphere_side(::West)  = UInt8(1)
@inline _encode_cubed_sphere_side(::East)  = UInt8(2)
@inline _encode_cubed_sphere_side(::South) = UInt8(3)
@inline _encode_cubed_sphere_side(::North) = UInt8(4)

@inline function _decode_cubed_sphere_side(code::UInt8)
    code == UInt8(1) && return West()
    code == UInt8(2) && return East()
    code == UInt8(3) && return South()
    code == UInt8(4) && return North()
    throw(ArgumentError("Invalid cubed-sphere side code $code"))
end

@inline _encode_cubed_sphere_rotation(::Nothing) = UInt8(0)
@inline _encode_cubed_sphere_rotation(::↺)       = UInt8(1)
@inline _encode_cubed_sphere_rotation(::↻)       = UInt8(2)

@inline function _decode_cubed_sphere_rotation(code::UInt8)
    code == UInt8(0) && return nothing
    code == UInt8(1) && return ↺()
    code == UInt8(2) && return ↻()
    throw(ArgumentError("Invalid cubed-sphere rotation code $code"))
end

"""
    struct CubedSphereRegionalConnectivity

The connectivity among various regions for a cubed sphere grid.

$(TYPEDFIELDS)

---

    CubedSphereRegionalConnectivity(rank, from_rank, side, from_side, rotation=nothing)

Return a `CubedSphereRegionalConnectivity`: `from_rank :: Int` → `rank :: Int` and
`from_side` → `side`. The rotation of
the adjacent region relative to the host region is prescribed via `rotation` argument
(default `rotation=nothing`).

Example
=======

A connectivity that implies that the boundary condition for the
east side of region 1 comes from the west side of region 2 is:

```jldoctest cubedsphereconnectivity
julia> using Oceananigans

julia> using Oceananigans.MultiRegion: CubedSphereRegionalConnectivity, East, West, North, South, ↺, ↻

julia> CubedSphereRegionalConnectivity(1, 2, East(), West())
CubedSphereRegionalConnectivity
├── from: Oceananigans.BoundaryConditions.West side, region 2
├── to:   Oceananigans.BoundaryConditions.East side, region 1
└── no rotation
```

A connectivity that implies that the boundary condition for the
north side of region 1 comes from the east side of region 3 is

```jldoctest cubedsphereconnectivity
julia> CubedSphereRegionalConnectivity(1, 3, North(), East(), ↺())
CubedSphereRegionalConnectivity
├── from: Oceananigans.BoundaryConditions.East side, region 3
├── to:   Oceananigans.BoundaryConditions.North side, region 1
└── counter-clockwise rotation ↺
```
"""
struct CubedSphereRegionalConnectivity <: AbstractConnectivity
    "the current region rank"
            rank :: Int
    "the region from which boundary condition comes from"
       from_rank :: Int
    "encoded current region side (`West`/`East`/`South`/`North`)"
           _side :: UInt8
    "encoded side of the region from which boundary condition comes from"
      _from_side :: UInt8
    "encoded rotation of the region from which boundary condition comes from compared to host region"
       _rotation :: UInt8

    function CubedSphereRegionalConnectivity(rank, from_rank, side, from_side, rotation=nothing)
        return new(Int(rank), Int(from_rank),
                   _encode_cubed_sphere_side(side),
                   _encode_cubed_sphere_side(from_side),
                   _encode_cubed_sphere_rotation(rotation))
    end
end

Base.propertynames(::CubedSphereRegionalConnectivity, private::Bool=false) =
    private ? fieldnames(CubedSphereRegionalConnectivity) : (:rank, :from_rank, :side, :from_side, :rotation)

@inline function Base.getproperty(c::CubedSphereRegionalConnectivity, name::Symbol)
    name === :rank      && return getfield(c, :rank)
    name === :from_rank && return getfield(c, :from_rank)
    name === :side      && return _decode_cubed_sphere_side(getfield(c, :_side))
    name === :from_side && return _decode_cubed_sphere_side(getfield(c, :_from_side))
    name === :rotation  && return _decode_cubed_sphere_rotation(getfield(c, :_rotation))
    return getfield(c, name)
end

function Base.summary(c::CubedSphereRegionalConnectivity)
    return "CubedSphereRegionalConnectivity: from $(typeof(c.from_side)) region #$(c.from_rank) → $(typeof(c.side)) region #$(c.rank)"
end

function Base.show(io::IO, c::CubedSphereRegionalConnectivity)
    rotation_description = if c.rotation === nothing
        "no rotation"
    elseif c.rotation isa ↺
        "counter-clockwise rotation ↺"
    elseif c.rotation isa ↻
        "clockwise rotation ↻"
    end

    return print(io, "CubedSphereRegionalConnectivity", "\n",
                 "├── from: $(typeof(c.from_side)) side, region $(c.from_rank) \n",
                 "├── to:   $(typeof(c.side)) side, region $(c.rank) \n",
                 "└── ", rotation_description)
end

"""
                                                         [5][6]
connectivity for a cubed sphere with configuration    [3][4]    or subdisions of this config.
                                                   [1][2]
"""

function find_west_connectivity(region, partition::CubedSpherePartition)
    pᵢ = intra_panel_index_x(region, partition)
    pⱼ = intra_panel_index_y(region, partition)

    pidx = panel_index(region, partition)

    if pᵢ == 1
        if mod(pidx, 2) == 0
            from_side  = East()
            from_panel = pidx - 1
            from_pᵢ    = Rx(from_panel, partition)
            from_pⱼ    = pⱼ
        else
            from_side  = North()
            from_panel = mod(pidx + 3, 6) + 1
            from_pᵢ    = Rx(from_panel, partition) - pⱼ + 1
            from_pⱼ    = Ry(from_panel, partition)
        end
        from_rank = rank_from_panel_idx(from_pᵢ, from_pⱼ, from_panel, partition)
    else
        from_side = East()
        from_rank = rank_from_panel_idx(pᵢ - 1, pⱼ, pidx, partition)
    end

    rotation = if from_side == North()
        ↻()
    elseif from_side == East()
        nothing
    end

    return CubedSphereRegionalConnectivity(region, from_rank, West(), from_side, rotation)
end

function find_east_connectivity(region, partition::CubedSpherePartition)
    pᵢ = intra_panel_index_x(region, partition)
    pⱼ = intra_panel_index_y(region, partition)

    pidx = panel_index(region, partition)

    if pᵢ == partition.Rx
        if mod(pidx, 2) != 0
            from_side  = West()
            from_panel = pidx + 1
            from_pᵢ    = 1
            from_pⱼ    = pⱼ
        else
            from_side  = South()
            from_panel = mod(pidx + 1, 6) + 1
            from_pᵢ    = Rx(from_panel, partition) - pⱼ + 1
            from_pⱼ    = 1
        end
        from_rank = rank_from_panel_idx(from_pᵢ, from_pⱼ, from_panel, partition)
    else
        from_side = West()
        from_rank = rank_from_panel_idx(pᵢ + 1, pⱼ, pidx, partition)
    end

    rotation = if from_side == South()
        ↻()
    elseif from_side == West()
        nothing
    end

    return CubedSphereRegionalConnectivity(region, from_rank, East(), from_side, rotation)
end

function find_south_connectivity(region, partition::CubedSpherePartition)
    pᵢ = intra_panel_index_x(region, partition)
    pⱼ = intra_panel_index_y(region, partition)

    pidx = panel_index(region, partition)

    if pⱼ == 1
        if mod(pidx, 2) != 0
            from_side  = North()
            from_panel = mod(pidx + 4, 6) + 1
            from_pᵢ    = pᵢ
            from_pⱼ    = Ry(from_panel, partition)
        else
            from_side  = East()
            from_panel = mod(pidx + 3, 6) + 1
            from_pᵢ    = Rx(from_panel, partition)
            from_pⱼ    = Ry(from_panel, partition) - pᵢ + 1
        end
        from_rank = rank_from_panel_idx(from_pᵢ, from_pⱼ, from_panel, partition)
    else
        from_side = North()
        from_rank = rank_from_panel_idx(pᵢ, pⱼ - 1, pidx, partition)
    end

    rotation = if from_side == East()
        ↺()
    elseif from_side == North()
        nothing
    end

    return CubedSphereRegionalConnectivity(region, from_rank, South(), from_side, rotation)
end

function find_north_connectivity(region, partition::CubedSpherePartition)
    pᵢ = intra_panel_index_x(region, partition)
    pⱼ = intra_panel_index_y(region, partition)

    pidx = panel_index(region, partition)

    if pⱼ == partition.Ry
        if mod(pidx, 2) == 0
            from_side  = South()
            from_panel = mod(pidx, 6) + 1
            from_pᵢ    = pᵢ
            from_pⱼ    = 1
        else
            from_side  = West()
            from_panel = mod(pidx + 1, 6) + 1
            from_pᵢ    = 1
            from_pⱼ    = Rx(from_panel, partition) - pᵢ + 1
        end
        from_rank = rank_from_panel_idx(from_pᵢ, from_pⱼ, from_panel, partition)
    else
        from_side = South()
        from_rank = rank_from_panel_idx(pᵢ, pⱼ + 1, pidx, partition)
    end

    rotation = if from_side == West()
        ↺()
    elseif from_side == South()
        nothing
    end

    return CubedSphereRegionalConnectivity(region, from_rank, North(), from_side, rotation)
end

function find_regional_connectivities(region, partition::CubedSpherePartition)
    west  = find_west_connectivity(region, partition)
    east  = find_east_connectivity(region, partition)
    north = find_north_connectivity(region, partition)
    south = find_south_connectivity(region, partition)

    return (; west, east, north, south)
end

Base.summary(::CubedSphereConnectivity) = "CubedSphereConnectivity"
