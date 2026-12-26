module ShardedFluxHalos

using KernelAbstractions: Kernel
using Oceananigans.BoundaryConditions: BoundaryConditions, FBC, fill_halo_event!
using Oceananigans.DistributedComputations: DistributedComputations
using Oceananigans.Grids: halo_size

using ..Architectures: ShardedDistributed, device_mesh, horizontal_axes, warn_global_fill
using ..MultiRegion: joined, pinned, reshaped
using ..ShardedFold: index_along
using ..ShardedPeriodicHalos: selected

#####
##### The halos of a bounded direction that is split over devices, with no-flux conditions on both sides. A halo node
##### repeats the node of the interior next to it, which is on the same tile. Written as the kernels write it, as a copy
##### between shifted global arrays, XLA exchanges a row between all neighboring tiles, once for each side.
#####
##### The arrays are taken as tiles (nx, px, ny, py, levels).
#####

const FillKernel{F} = Kernel{<:Any, <:Any, <:Any, F}
const WestAndEastKernel = FillKernel{typeof(BoundaryConditions.gpu__fill_west_and_east_halo!)}
const SouthAndNorthKernel = FillKernel{typeof(BoundaryConditions.gpu__fill_south_and_north_halo!)}

dimension(::WestAndEastKernel) = 1
dimension(::SouthAndNorthKernel) = 2

# The number of tiles along each of the two horizontal dimensions
horizontal_tiles(arch) = map(axis -> size(device_mesh(arch), axis), horizontal_axes(arch))

function fill_flux_halos!(c, dim, loc, grid, arch)
    mesh = device_mesh(arch)
    x, y = horizontal_axes(arch)
    tile_spec = (nothing, x, nothing, y, nothing)
    P = horizontal_tiles(arch)
    N, H = size(grid, loc), halo_size(grid)
    M = size(parent(c))
    n = M[1:2] .÷ P
    tiles = pinned(reshaped(parent(c), n[1], P[1], n[2], P[2], M[3]), mesh, tile_spec)

    # The kernels write the nodes of the interior along the boundary
    along = 3 - dim
    nodes, devices = 2dim - 1, 2dim
    row = ntuple(d -> d == nodes ? 1 : size(tiles, d), 5)
    index = index_along(2along - 1, row) .+ (index_along(2along, row) .- Int32(1)) .* Int32(n[along]) .- Int32(H[along])
    level = index_along(5, row) .- Int32((M[3] - N[3]) ÷ 2)
    interior = (1 .<= index .<= N[along]) .& (1 .<= level .<= N[3])
    tile = index_along(devices, row)

    at(node) = selected(tiles, nodes, node:node)
    h, m = H[dim], n[dim]
    low = ifelse.(interior .& (tile .== 1), at(h + 1), at(h))
    high = ifelse.(interior .& (tile .== P[dim]), at(m - h), at(m - h + 1))

    between = selected(tiles, nodes, h+1:m-h)
    parts = h == 1 ? (low, between, high) :
            (selected(tiles, nodes, 1:h-1), low, between, high, selected(tiles, nodes, m-h+2:m))
    tiles = pinned(joined(parts, nodes), mesh, tile_spec)
    parent(c)[:, :, :] = reshaped(tiles, M...)
    return nothing
end

# Whether the direction is split, into equal tiles that hold the halo and the node next to it, and the field is not windowed
function split_flux_halos(c, dim, loc, grid, arch)
    P = horizontal_tiles(arch)
    N, H = size(grid, loc), halo_size(grid)
    M = size(parent(c))
    return P[dim] > 1 && M[1:2] == N[1:2] .+ 2 .* H[1:2] && (M[3] == N[3] || M[3] == N[3] + 2H[3]) &&
           all(M[1:2] .% P .== 0) && M[dim] ÷ P[dim] > 2H[dim]
end

function DistributedComputations.distributed_fill_halo_event!(c, kernel!::Union{WestAndEastKernel, SouthAndNorthKernel}, bcs::Tuple{FBC, FBC},
                                                              loc, arch::ShardedDistributed, grid, buffers, args; kwargs...)
    dim = dimension(kernel!)
    if split_flux_halos(c, dim, loc, grid, arch)
        fill_flux_halos!(c, dim, loc, grid, arch)
    else
        horizontal_tiles(arch)[dim] > 1 && warn_global_fill("no-flux", c, arch)
        fill_halo_event!(c, kernel!, bcs, loc, grid, args...; kwargs...)
    end
    return nothing
end

end # module
