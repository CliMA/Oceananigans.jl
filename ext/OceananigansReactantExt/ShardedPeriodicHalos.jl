module ShardedPeriodicHalos

using Oceananigans.BoundaryConditions: PBC, PeriodicFillHalo, SouthAndNorth, WestAndEast, fill_halo_event!
using Oceananigans.DistributedComputations: DistributedComputations
using Reactant: Ops

using ..Architectures: ShardedDistributed, warn_global_fill
using ..MultiRegion: joined, pinned, reshaped

#####
##### The periodic halos of a direction that is split over devices. The first tile takes its halo from the last one,
##### and the last tile from the first. Written as the kernels write it, as a copy between two ends of a global array,
##### XLA gathers a whole row of tiles on every device when there are more than two.
#####
##### The arrays are taken as tiles (nx, px, ny, py, levels).
#####

const tile_spec = (nothing, :x, nothing, :y, nothing)

dimension(::WestAndEast) = 1
dimension(::SouthAndNorth) = 2

# The nodes `range` of the axis `dim` of `a`
selected(a, dim, range) = a[ntuple(d -> d == dim ? range : Colon(), ndims(a))...]

# The blocks of the tiles moved to the next tile, or to the previous one, in a ring
to_next(a, dim, P) = joined((selected(a, dim, P:P), selected(a, dim, 1:P-1)), dim)
to_previous(a, dim, P) = joined((selected(a, dim, 2:P), selected(a, dim, 1:1)), dim)

function fill_periodic_halos!(c, side, H, arch)
    mesh = arch.connectivity
    px, py = size(mesh)
    Mx, My, K = size(parent(c))
    tiles = pinned(reshaped(parent(c), Mx ÷ px, px, My ÷ py, py, K), mesh, tile_spec)

    nodes = 2dimension(side) - 1
    devices = nodes + 1
    n, P = size(tiles, nodes), size(tiles, devices)

    # The mask has one element per device, because XLA reduces a mask that devices share over them. The barrier hides it
    # from constant folding, which turns the selections below into concatenations of tiles along the devices, and
    # XLA's partitioner for GPUs makes three all-to-alls of each.
    function is_tile(p)
        mask = [(devices == 2 ? i : j) == p for _ in 1:1, i in 1:px, _ in 1:1, j in 1:py, _ in 1:1]
        return only(Ops.optimization_barrier(pinned(Ops.constant(mask), mesh, tile_spec)))
    end

    from_last = pinned(to_next(selected(tiles, nodes, n-2H+1:n-H), devices, P), mesh, tile_spec)
    from_first = pinned(to_previous(selected(tiles, nodes, H+1:2H), devices, P), mesh, tile_spec)
    low = ifelse.(is_tile(1), from_last, selected(tiles, nodes, 1:H))
    high = ifelse.(is_tile(P), from_first, selected(tiles, nodes, n-H+1:n))

    tiles = pinned(joined((low, selected(tiles, nodes, H+1:n-H), high), nodes), mesh, tile_spec)
    parent(c)[:, :, :] = reshaped(tiles, Mx, My, K)
    return nothing
end

# Whether the direction is split, into equal tiles that hold the halo and its donors
function split_periodic_halos(c, side, N, H, arch)
    dim = dimension(side)
    tiles = size(arch.connectivity)
    M = size(parent(c))
    return tiles[dim] > 1 && M[dim] == N + 2H && all(M[1:2] .% tiles[1:2] .== 0) && M[dim] ÷ tiles[dim] > 2H
end

const HorizontalPeriodicFillHalo{K, N, H} = PeriodicFillHalo{K, N, H, <:Union{WestAndEast, SouthAndNorth}}

function DistributedComputations.distributed_fill_halo_event!(c, kernel!::HorizontalPeriodicFillHalo{K, N, H}, bcs::Tuple{PBC, PBC}, loc,
                                                              arch::ShardedDistributed, grid, buffers, args; kwargs...) where {K, N, H}
    if split_periodic_halos(c, kernel!.side, N, H, arch)
        fill_periodic_halos!(c, kernel!.side, H, arch)
    else
        size(arch.connectivity, dimension(kernel!.side)) > 1 && warn_global_fill("periodic", c, arch)
        fill_halo_event!(c, kernel!, bcs, loc, grid, args...; kwargs...)
    end
    return nothing
end

end # module
