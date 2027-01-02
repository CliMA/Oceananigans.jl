using Oceananigans.Grids: Grids, AbstractGrid, AbstractTopology, LatitudeLongitudeGrid, RectilinearGrid,
                          StaticVerticalDiscretization, architecture, constructor_arguments, coordinate_halo,
                          cpu_face_constructor_x, cpu_face_constructor_y, cpu_face_constructor_z, find_north_pole,
                          find_south_pole, generate_coordinate, generate_stretched_coordinate, get_face_node,
                          grid_orientation, halo_size, metrics_precomputed, pop_flat_elements, regular_nodes,
                          rotation_argument, size, size_summary, topology, total_length, validate_lat_lon_grid_args,
                          validate_rectilinear_grid_args, validate_rotation, with_halo, with_precomputed_metrics


# This rank's part of a regular coordinate: the nodes of the whole coordinate at this rank's indices
function Grids.generate_coordinate(FT, topo::AbstractTopology, n, H, p::PartitionedInterval, coordinate_name, arch)
    c₁, c₂ = @. BigFloat(p.interval)
    Δ = (c₂ - c₁) / p.N

    TF = total_length(Face(),   topo, n, H)
    TC = total_length(Center(), topo, n, H)

    whole_F = regular_nodes(FT, Face(),   c₁, c₂, p.N, H, p.N + 2H + p.offset + TF)
    whole_C = regular_nodes(FT, Center(), c₁, c₂, p.N, H, p.N + 2H + p.offset + TF)

    F = StaticStridesOffsetArray(on_architecture(arch, [whole_F[p.offset + i] for i in 1:TF]), -H)
    C = StaticStridesOffsetArray(on_architecture(arch, [whole_C[p.offset + i] for i in 1:TC]), -H)

    if coordinate_name == :z
        return FT(n * Δ), StaticVerticalDiscretization(F, C, FT(Δ), FT(Δ))
    else
        return FT(n * Δ), F, C, FT(Δ), FT(Δ)
    end
end

"""
    PartitionedCoordinate(faces, topology, N, offset)

The part of a variably-spaced coordinate that starts `offset` cells into the whole coordinate, which has `N` cells,
global `topology`, and interfaces given by `faces`.
"""
struct PartitionedCoordinate{C, T}
    faces :: C
    topology :: T
    N :: Int
    offset :: Int
end

partition_grid_coordinate(c::Tuple, n, arch, dim, topology) = partition_coordinate(c, n, arch, dim)

function partition_grid_coordinate(c, n, arch, dim, topology)
    sizes = concatenate_local_sizes(n, arch, dim)
    r = arch.local_index[dim]
    return PartitionedCoordinate(c, topology[dim](), sum(sizes), sum(sizes[1:r-1]))
end

function Grids.generate_stretched_coordinate(FT, topo, n, H, p::PartitionedCoordinate, coordinate_name, arch)
    # Only global boundaries extrapolate or wrap. Internal halos need the neighbor's actual nodes and spacings.
    # Every rank therefore builds the whole one-dimensional coordinate on the CPU (cheap) and keeps its own slice.
    _, F, C, Δᶠ, Δᶜ = generate_stretched_coordinate(FT, p.topology, p.N, H, p.faces, coordinate_name, CPU())
    L = FT(get_face_node(p.faces, p.offset + n + 1)) - FT(get_face_node(p.faces, p.offset + 1))
    TF = total_length(Face(), topo, n, H)
    TC = total_length(Center(), topo, n, H)

    function local_slice(a, count, halo)
        values = parent(a)[p.offset+1:p.offset+count]
        return StaticStridesOffsetArray(on_architecture(arch, values), -halo)
    end

    return (L, local_slice(F, TF, H), local_slice(C, TC, H),
            local_slice(Δᶠ, TC + 1, H + 1), local_slice(Δᶜ, TF - 1, H))
end

const DistributedGrid{FT, TX, TY, TZ} = Union{
    AbstractGrid{FT, TX, TY, TZ, <:Distributed{<:CPU}},
    AbstractGrid{FT, TX, TY, TZ, <:Distributed{<:GPU}},
    AbstractGrid{FT, TX, TY, TZ, <:ReactantMPI},
}

const DistributedRectilinearGrid{FT, TX, TY, TZ, CZ, DXF, DXC, XF, XC, DYF, DYC, YF, YC} =
    RectilinearGrid{FT, TX, TY, TZ, CZ, DXF, DXC, XF, XC, DYF, DYC, YF, YC, <:Distributed}

const DistributedLatitudeLongitudeGrid{FT, TX, TY, TZ, Z,
                                       DXF, DXC, XF, XC,
                                       DYF, DYC, YF, YC,
                                       DXCC, DXFC, DXCF,
                                       DXFF, DYFC, DYCF} =
    LatitudeLongitudeGrid{FT, TX, TY, TZ, Z,
                          DXF, DXC, XF, XC,
                          DYF, DYC, YF, YC,
                          DXCC, DXFC, DXCF,
                          DXFF, DYFC, DYCF,
                          <:Distributed} where {FT, TX, TY, TZ, Z,
                                                DXF, DXC, XF, XC,
                                                DYF, DYC, YF, YC,
                                                DXCC, DXFC, DXCF,
                                                DXFF, DYFC, DYCF}

# Local size from global size and architecture
local_size(arch::Distributed, global_sz) = (local_size(global_sz[1], arch.partition.x, arch.local_index[1]),
                                            local_size(global_sz[2], arch.partition.y, arch.local_index[2]),
                                            local_size(global_sz[3], arch.partition.z, arch.local_index[3]))

# Individual, per-direction local size
function local_size(N, R, local_index)
    N𝓁  = local_sizes(N, R) # tuple of local sizes per rank
    Nℊ = sum(N𝓁) # global size (should be equal to `N` if `N` is divisible by `R`)
    if local_index == ranks(R) # If R does not divide `N`, we add the remainder to the last rank
        return N𝓁[local_index] + N - Nℊ
    else
        return N𝓁[local_index]
    end
end

# Differentiate between equal and unequal partitioning
@inline local_sizes(N, R::Nothing)    = N
@inline local_sizes(N, R::Int)        = Tuple(N ÷ R for i in 1:R)
@inline local_sizes(N, R::Fractional) = Tuple(ceil(Int, N * r) for r in R.sizes)
@inline function local_sizes(N, R::Sizes)
    if N != sum(R.sizes)
        @warn "The Sizes specified in the architecture $(R.sizes) is inconsistent
               with the grid size: (N = $N != sum(Sizes) = $(sum(R.sizes))).
               Using $(R.sizes)..."
    end
    return R.sizes
end

# Global size from local size
global_size(arch, local_size) = map(sum, concatenate_local_sizes(local_size, arch))

"""
    RectilinearGrid(arch::Distributed, FT=Oceananigans.defaults.FloatType; kw...)

Return the rank-local portion of `RectilinearGrid` on `arch`itecture.
"""
function Grids.RectilinearGrid(arch::Distributed,
                               FT::DataType = Oceananigans.defaults.FloatType;
                               size,
                               x = nothing,
                               y = nothing,
                               z = nothing,
                               halo = nothing,
                               extent = nothing,
                               topology = (Periodic, Periodic, Bounded))

    topology, global_sz, halo, x, y, z =
        validate_rectilinear_grid_args(topology, size, halo, FT, extent, x, y, z)

    local_sz = local_size(arch, global_sz)

    nx, ny, nz = local_sz
    Hx, Hy, Hz = halo

    ri, rj, rk = arch.local_index
    Rx, Ry, Rz = arch.ranks

    TX = insert_connected_topology(topology[1], Rx, ri)
    TY = insert_connected_topology(topology[2], Ry, rj)
    TZ = insert_connected_topology(topology[3], Rz, rk)

    local_topo = (TX, TY, TZ)

    xl = Rx == 1 ? x : partition_grid_coordinate(x, nx, arch, 1, topology)
    yl = Ry == 1 ? y : partition_grid_coordinate(y, ny, arch, 2, topology)
    zl = Rz == 1 ? z : partition_grid_coordinate(z, nz, arch, 3, topology)

    Lx, xᶠᵃᵃ, xᶜᵃᵃ, Δxᶠᵃᵃ, Δxᶜᵃᵃ = generate_coordinate(FT, local_topo, local_sz, halo, xl, :x, 1, child_architecture(arch))
    Ly, yᵃᶠᵃ, yᵃᶜᵃ, Δyᵃᶠᵃ, Δyᵃᶜᵃ = generate_coordinate(FT, local_topo, local_sz, halo, yl, :y, 2, child_architecture(arch))
    Lz, z                        = generate_coordinate(FT, local_topo, local_sz, halo, zl, :z, 3, child_architecture(arch))

    return RectilinearGrid{TX, TY, TZ}(arch,
                                       nx, ny, nz,
                                       Hx, Hy, Hz,
                                       Lx, Ly, Lz,
                                       Δxᶠᵃᵃ, Δxᶜᵃᵃ, xᶠᵃᵃ, xᶜᵃᵃ,
                                       Δyᵃᶠᵃ, Δyᵃᶜᵃ, yᵃᶠᵃ, yᵃᶜᵃ,
                                       z)
end

"""
    LatitudeLongitudeGrid(arch::Distributed, FT=Oceananigans.defaults.FloatType; kw...)

Return the rank-local portion of `LatitudeLongitudeGrid` on `arch`itecture.
"""
function Grids.LatitudeLongitudeGrid(arch::Distributed,
                                     FT::DataType = Oceananigans.defaults.FloatType;
                                     precompute_metrics = true,
                                     size,
                                     latitude = nothing,
                                     longitude = nothing,
                                     z = nothing,
                                     topology = nothing,
                                     radius = Oceananigans.defaults.planet_radius,
                                     halo = nothing,
                                     rotation = nothing)

    topology, global_sz, halo, latitude, longitude, z, precompute_metrics =
        validate_lat_lon_grid_args(topology, size, halo, FT, latitude, longitude, z, precompute_metrics)

    validate_rotation(rotation)
    orientation = grid_orientation(FT, rotation)

    local_sz = local_size(arch, global_sz)

    nλ, nφ, nz = local_sz
    Hλ, Hφ, Hz = halo
    ri, rj, rk = arch.local_index
    Rx, Ry, Rz = arch.ranks

    TX = insert_connected_topology(topology[1], Rx, ri)
    TY = insert_connected_topology(topology[2], Ry, rj)
    TZ = insert_connected_topology(topology[3], Rz, rk)

    local_topo = (TX, TY, TZ)

    λl = Rx == 1 ? longitude : partition_grid_coordinate(longitude, nλ, arch, 1, topology)
    φl = Ry == 1 ? latitude  : partition_grid_coordinate(latitude,  nφ, arch, 2, topology)
    zl = Rz == 1 ? z         : partition_grid_coordinate(z,         nz, arch, 3, topology)

    # Calculate all direction (which might be stretched)
    # A direction is regular if the domain passed is a Tuple{<:Real, <:Real},
    # it is stretched if being passed is a function or vector (as for the VerticallyStretchedRectilinearGrid)
    # a rotated grid gets coordinates one cell beyond its halos, as on a single rank
    λ_halo = coordinate_halo(orientation, halo, local_topo)
    Lλ, λᶠᵃᵃ, λᶜᵃᵃ, Δλᶠᵃᵃ, Δλᶜᵃᵃ = generate_coordinate(FT, local_topo, local_sz, λ_halo, λl, :longitude, 1, child_architecture(arch))
    Lz, z                        = generate_coordinate(FT, local_topo, local_sz, halo, zl, :z,         3, child_architecture(arch))

    # The Latitudinal direction is _special_:
    # precompute_metrics assumes that `length(φᵃᶠᵃ) = length(φᵃᶜᵃ) + 1`, which is always the case in a
    # serial grid because `LatitudeLongitudeGrid` should be always `Bounded`, but it is not true for a
    # partitioned `DistributedGrid` with Ry > 1 (one rank will hold a `TwoSided{Closed, Connected}` topology)
    # An extra point is to precompute the Y-direction metrics in case of only one halo, hence
    # we disregard the topology when constructing the metrics and add a halo point!
    # Furthermore, the `LatitudeLongitudeGrid` requires an extra halo on it's latitudinal coordinate to allow calculating
    # the z-area on halo cells. (see: Az =  R^2 * Δλ * (sin(φ[j]) - sin(φ[j-1]))
    Lφ, φᵃᶠᵃ, φᵃᶜᵃ, Δφᵃᶠᵃ, Δφᵃᶜᵃ = generate_coordinate(FT, Bounded(), nφ, Hφ + 1, φl, :latitude, child_architecture(arch))


    preliminary_grid = LatitudeLongitudeGrid{TX, TY, TZ}(arch,
                                                         nλ, nφ, nz,
                                                         Hλ, Hφ, Hz,
                                                         Lλ, Lφ, Lz,
                                                         Δλᶠᵃᵃ, Δλᶜᵃᵃ, λᶠᵃᵃ, λᶜᵃᵃ,
                                                         Δφᵃᶠᵃ, Δφᵃᶜᵃ, φᵃᶠᵃ, φᵃᶜᵃ,
                                                         z,
                                                         (nothing for i=1:10)..., convert(FT, radius),
                                                         find_south_pole(TY, φᵃᶠᵃ), find_north_pole(TY, nφ, φᵃᶠᵃ), orientation)

    return !precompute_metrics ? preliminary_grid : with_precomputed_metrics(preliminary_grid)
end

# Fallback!
reconstruct_global_grid(grid::AbstractGrid) = grid

"""
$(TYPEDSIGNATURES)

Return the global grid on `child_architecture(grid)`
"""
function reconstruct_global_grid(grid::DistributedRectilinearGrid)

    arch = grid.architecture
    ri, rj, rk = arch.local_index

    Rx, Ry, Rz = R = arch.ranks

    nx, ny, nz = n = size(grid)
    Hx, Hy, Hz = H = halo_size(grid)
    Nx, Ny, Nz = global_size(arch, n)

    TX, TY, TZ = topology(grid)

    TX = reconstruct_global_topology(TX, Rx, ri, rj, rk, arch)
    TY = reconstruct_global_topology(TY, Ry, rj, ri, rk, arch)
    TZ = reconstruct_global_topology(TZ, Rz, rk, ri, rj, arch)

    x = cpu_face_constructor_x(grid)
    y = cpu_face_constructor_y(grid)
    z = cpu_face_constructor_z(grid)

    ## This will not work with 3D parallelizations!!
    xG = Rx == 1 ? x : assemble_coordinate(x, nx, arch, 1)
    yG = Ry == 1 ? y : assemble_coordinate(y, ny, arch, 2)
    zG = Rz == 1 ? z : assemble_coordinate(z, nz, arch, 3)

    child_arch = child_architecture(arch)

    FT = eltype(grid)

    Lx, xᶠᵃᵃ, xᶜᵃᵃ, Δxᶠᵃᵃ, Δxᶜᵃᵃ = generate_coordinate(FT, TX(), Nx, Hx, xG, :x, child_arch)
    Ly, yᵃᶠᵃ, yᵃᶜᵃ, Δyᵃᶠᵃ, Δyᵃᶜᵃ = generate_coordinate(FT, TY(), Ny, Hy, yG, :y, child_arch)
    Lz, z                        = generate_coordinate(FT, (TX, TY, TZ), (Nx, Ny, Nz), H, zG, :z, 3, child_arch)

    return RectilinearGrid{TX, TY, TZ}(child_arch,
                                       Nx, Ny, Nz,
                                       Hx, Hy, Hz,
                                       Lx, Ly, Lz,
                                       Δxᶠᵃᵃ, Δxᶜᵃᵃ, xᶠᵃᵃ, xᶜᵃᵃ,
                                       Δyᵃᶠᵃ, Δyᵃᶜᵃ, yᵃᶠᵃ, yᵃᶜᵃ,
                                       z)
end

function reconstruct_global_grid(grid::DistributedLatitudeLongitudeGrid)

    arch = grid.architecture
    ri, rj, rk = arch.local_index

    Rx, Ry, Rz = R = arch.ranks

    nλ, nφ, nz = n = size(grid)
    Hλ, Hφ, Hz = H = halo_size(grid)
    Nλ, Nφ, Nz = global_size(arch, n)

    TX, TY, TZ = topology(grid)

    TX = reconstruct_global_topology(TX, Rx, ri, rj, rk, arch)
    TY = reconstruct_global_topology(TY, Ry, rj, ri, rk, arch)
    TZ = reconstruct_global_topology(TZ, Rz, rk, ri, rj, arch)

    λ = cpu_face_constructor_x(grid)
    φ = cpu_face_constructor_y(grid)
    z = cpu_face_constructor_z(grid)

    ## This will not work with 3D parallelizations!!
    λG = Rx == 1 ? λ : assemble_coordinate(λ, nλ, arch, 1)
    φG = Ry == 1 ? φ : assemble_coordinate(φ, nφ, arch, 2)
    zG = Rz == 1 ? z : assemble_coordinate(z, nz, arch, 3)

    child_arch = child_architecture(arch)

    FT = eltype(grid)

    # Calculate all direction (which might be stretched)
    # A direction is regular if the domain passed is a Tuple{<:Real, <:Real},
    # it is stretched if being passed is a function or vector
    Cλ, Cφ, _ = coordinate_halo(grid.orientation, H, (TX, TY, TZ))
    Lλ, λᶠᵃᵃ, λᶜᵃᵃ, Δλᶠᵃᵃ, Δλᶜᵃᵃ = generate_coordinate(FT, TX(), Nλ, Cλ, λG, :longitude, child_arch)
    Lφ, φᵃᶠᵃ, φᵃᶜᵃ, Δφᵃᶠᵃ, Δφᵃᶜᵃ = generate_coordinate(FT, TY(), Nφ, Cφ, φG, :latitude,  child_arch)
    Lz, z                        = generate_coordinate(FT, (TX, TY, TZ), (Nλ, Nφ, Nz), H, zG, :z, 3, child_arch)

    precompute_metrics = metrics_precomputed(grid)

    preliminary_grid = LatitudeLongitudeGrid{TX, TY, TZ}(child_arch,
                                                         Nλ, Nφ, Nz,
                                                         Hλ, Hφ, Hz,
                                                         Lλ, Lφ, Lz,
                                                         Δλᶠᵃᵃ, Δλᶜᵃᵃ, λᶠᵃᵃ, λᶜᵃᵃ,
                                                         Δφᵃᶠᵃ, Δφᵃᶜᵃ, φᵃᶠᵃ, φᵃᶜᵃ,
                                                         z,
                                                         (nothing for i=1:10)..., grid.radius,
                                                         find_south_pole(TY, φᵃᶠᵃ), find_north_pole(TY, Nφ, φᵃᶠᵃ), grid.orientation)

    return !precompute_metrics ? preliminary_grid : with_precomputed_metrics(preliminary_grid)
end

# We _HAVE_ to dispatch individually for all grid types because
# `RectilinearGrid`, `LatitudeLongitudeGrid` and `ImmersedBoundaryGrid`
# take precedence on `DistributedGrid`
function Grids.with_halo(new_halo, grid::DistributedRectilinearGrid)
    new_grid = with_halo(new_halo, reconstruct_global_grid(grid))
    return scatter_local_grids(new_grid, architecture(grid), size(grid))
end

function Grids.with_halo(new_halo, grid::DistributedLatitudeLongitudeGrid)
    new_grid = with_halo(new_halo, reconstruct_global_grid(grid))
    return scatter_local_grids(new_grid, architecture(grid), size(grid))
end

# Extending child_architecture for grids
Architectures.child_architecture(grid::AbstractGrid) = architecture(grid)
Architectures.child_architecture(grid::DistributedGrid) = child_architecture(architecture(grid))

"""
$(TYPEDSIGNATURES)

Return the individual `extent`, `topology`, `size`, and `halo` of a `global_grid`.
"""
function scatter_grid_properties(global_grid)
    # Pull out face grid constructors
    x = cpu_face_constructor_x(global_grid)
    y = cpu_face_constructor_y(global_grid)
    z = cpu_face_constructor_z(global_grid)

    topo = topology(global_grid)
    halo = pop_flat_elements(halo_size(global_grid), topo)

    return x, y, z, topo, halo
end

function scatter_local_grids(global_grid::RectilinearGrid, arch::Distributed, local_size)
    x, y, z, topo, halo = scatter_grid_properties(global_grid)
    global_sz = global_size(arch, local_size)
    global_sz = pop_flat_elements(global_sz, topo)
    return RectilinearGrid(arch, eltype(global_grid); size=global_sz, x=x, y=y, z=z, halo=halo, topology=topo)
end

function scatter_local_grids(global_grid::LatitudeLongitudeGrid, arch::Distributed, local_size)
    x, y, z, topo, halo = scatter_grid_properties(global_grid)
    global_sz = global_size(arch, local_size)
    global_sz = pop_flat_elements(global_sz, topo)
    return LatitudeLongitudeGrid(arch, eltype(global_grid); size=global_sz, longitude=x,
                                 latitude=y, z=z, halo=halo, topology=topo, radius=global_grid.radius,
                                 rotation=rotation_argument(global_grid.orientation))
end

"""
$(TYPEDSIGNATURES)

Return the local topology associated with the global topology `T`, the amount of ranks
in `T` direction (`R`) and the local rank index `r`.
"""
insert_connected_topology(T, R, r) = T

insert_connected_topology(::Type{TwoSided{L, R}}, ranks, rank) where {L, R} = TwoSided{ifelse(rank == 1, L, Connected), ifelse(rank == ranks, R, Connected)}

insert_connected_topology(::Type{Periodic}, R, r) = ifelse(R == 1, Periodic, TwoSided{Connected, Connected})

# Fold-aware topology insertion for distributed tripolar grids.
# These take 5 arguments: (global_y_topology, Ry, ry, Rx, rx) where
# Ry/ry are y-rank count/index and Rx/rx are x-rank count/index (all 1-based).

local_fold_topology(::Type{CenterFolded}, Rx, rx) = Rx == 1 ? CenterFolded : CenterFoldConnected
local_fold_topology(::Type{FaceFolded},   Rx, rx) = Rx == 1 ? FaceFolded   : FaceFoldConnected

function insert_connected_topology(::Type{TwoSided{L, R}}, Ry, ry, Rx, rx) where {L, R <: Union{CenterFolded, FaceFolded}}
    left  = ry == 1  ? L : Connected
    right = ry == Ry ? local_fold_topology(R, Rx, rx) : Connected
    return TwoSided{left, right}
end

"""
$(TYPEDSIGNATURES)

Reconstruct the global topology associated with the local topologies `T`, the amount of ranks
in `T` direction (`R`) and the local rank index `r`.

If all ranks are connected on both sides, the global topology is `Periodic`; otherwise each global side is
`Open` if the outer side of the first or last rank is `Open`, and `Closed` otherwise.

This version uses MPI communication to gather topology information from all ranks.
"""
function reconstruct_global_topology(T, R, r, r1, r2, arch)
    if R == 1
        return T
    end

    topologies = zeros(Int, R)
    open_sides = zeros(Int, 2)
    if r1 == 1 && r2 == 1
        topologies[r] = T == TwoSided{Connected, Connected}
        open_sides[1] = (r == 1) & (T <: TwoSided{Open})
        open_sides[2] = (r == R) & (T <: TwoSided{<:Any, Open})
    end

    topologies = all_reduce(+, topologies, arch)
    open_sides = all_reduce(+, open_sides, arch)

    if sum(topologies) == R
        return Periodic
    else
        return TwoSided{open_sides[1] == 1 ? Open : Closed, open_sides[2] == 1 ? Open : Closed}
    end
end

"""
$(TYPEDSIGNATURES)

Reconstruct global topology from a collection of local topologies without MPI.

If `R == 1`, returns the single topology. Otherwise, if all local topologies
are connected on both sides, returns `Periodic`; otherwise each global side is `Open` if the outer side
of the first or last local topology is `Open`, and `Closed` otherwise.

This is an offline version that works with pre-collected topology information
(e.g., from JLD2 files), in contrast to the MPI-based version above.
"""
function reconstruct_global_topology(local_topologies::AbstractVector, R::Int)
    R == 1 && return first(local_topologies)
    all(==(TwoSided{Connected, Connected}), local_topologies) && return Periodic
    left  = first(local_topologies) <: TwoSided{Open} ? Open : Closed
    right = last(local_topologies) <: TwoSided{<:Any, Open} ? Open : Closed
    return TwoSided{left, right}
end

function Grids.with_number_type(FT, local_grid::DistributedRectilinearGrid)
    _, kwargs = constructor_arguments(reconstruct_global_grid(local_grid))
    return RectilinearGrid(architecture(local_grid), FT; kwargs...)
end

#####
##### Show
#####

function Grids.size_summary(grid::DistributedGrid)
    local_summary = size_summary(size(grid))
    arch = architecture(grid)

    Rx, Ry, Rz = arch.ranks
    Nr = prod(arch.ranks)

    distributed_info = if Nr == 1
        "(distributed on 1 rank)"
    else
        "(distributed across $Rx×$Ry×$Rz ranks)"
    end

    return string(local_summary, " ", distributed_info)
end
