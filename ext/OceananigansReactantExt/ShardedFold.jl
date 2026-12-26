module ShardedFold

using Oceananigans.BoundaryConditions: FBC, UZBC, fill_halo_event!
using Oceananigans.DistributedComputations: DistributedComputations
using Oceananigans.Grids: Center, Face
using Reactant: Reactant, Ops

using ..Architectures: ShardedDistributed, warn_global_fill
using ..MultiRegion: joined, pinned, reshaped

#####
##### The north fold of a sharded tripolar grid. A row beyond the fold mirrors a row of the interior, so that the tile
##### `(p, py)` needs rows of the tile `(px - p + 1, py)`, and one column of the next tile for a field at x faces.
##### Written as the kernels write it, with an index for every donor, XLA gathers whole fields on every device.
#####

tile_spec(mesh) = (nothing, :x, nothing, :y, nothing)

# Reverse a block of rows of every tile, of size (nx, px, rows, py, levels), in x, across the tiles, and in y
mirrored(block, ::Center, pivot, mesh) = pinned(Ops.reverse(block; dimensions = [1, 2, 3]), mesh, tile_spec(mesh))

# A field at x faces is mirrored about a face, one column further. The `pivot` column is its own mirror.
function mirrored(block, ::Face, pivot, mesh)
    nx, px = size(block)
    reversed = mirrored(block, Center(), pivot, mesh)
    last_column = reversed[nx:nx, :, :, :, :]
    previous_column = px == 1 ? last_column : joined((last_column[:, px:px, :, :, :], last_column[:, 1:px-1, :, :, :]), 2)
    shifted = pinned(joined((pinned(previous_column, mesh, tile_spec(mesh)), reversed[1:nx-1, :, :, :, :]), 1), mesh, tile_spec(mesh))
    return ifelse.(pivot, Ops.reverse(block; dimensions = [3]), shifted)
end

# A column `i` and its mirror add up to this number: the mirror of a column of the second half of a row has a smaller index
mirror_sum(Nx, ::Center) = Nx + 1
mirror_sum(Nx, ::Face) = Nx + 2

# The index 1, 2, ... along the dimension `d` of an array of tiles, of size `dims`. Without a sharding constraint: in a traced
# loop, the compiler takes the array from outside the loop, where it has no sharding, and XLA does not compile the loop.
index_along(d, dims) = Ops.iota(Int32, collect(Int, dims); iota_dimension = d) .+ Int32(1)

# At y centers the last row lies on the fold: its redundant half is replaced too
fold_rows(::Center, Hy) = 0:Hy
fold_rows(::Face, Hy) = 1:Hy
first_donor(::Center, ny, Hy) = ny - 2Hy
first_donor(::Face, ny, Hy) = ny - 2Hy + 1

# The global column, from 1 in the interior, of the tile columns of an array of `dims` = (nx, px, rows, py, levels)
tile_column(Hx, dims) = index_along(1, dims) .+ (index_along(2, dims) .- Int32(1)) .* Int32(dims[1]) .- Int32(Hx)

# The rows south of the interior, as the kernels fill them. With a flux boundary condition the row next to the interior
# repeats the first row of the interior. As a slice of a global array, that row would no longer say which devices hold
# it, and the partitioner would sum it over a column of devices or gather it on all of them.
southern_halo(tiles, ::Any, Nz, (Nx, Hx, Hy)) = tiles[:, :, 1:Hy, :, :]

function southern_halo(tiles, ::FBC, Nz, (Nx, Hx, Hy))
    nx, px, _, py, K = size(tiles)
    dims = (nx, px, 1, py, K)
    Hz = (K - Nz) ÷ 2
    i, q, k = tile_column(Hx, dims), index_along(4, dims), index_along(5, dims)
    write = (q .== 1) .& (1 .<= i .<= Nx) .& (Hz .< k .<= Hz + Nz)
    row = ifelse.(write, tiles[:, :, Hy+1:Hy+1, :, :], tiles[:, :, Hy:Hy, :, :])
    return Hy == 1 ? row : joined((tiles[:, :, 1:Hy-1, :, :], row), 3)
end

# The fold as the kernels of a `UPivotZipperBoundaryCondition` fill it, and the halo of the `southern` boundary condition
function fill_south_and_fold!(c, southern, sign, (ℓx, ℓy, _), Nz, (Nx, Hx, Hy), arch)
    mesh = arch.connectivity
    px, py = size(mesh)
    Mx, My, K = size(parent(c))
    nx, ny = Mx ÷ px, My ÷ py

    rows = fold_rows(ℓy, Hy)
    row_dims = (nx, px, length(rows), py, 1)
    i, q = tile_column(Hx, row_dims), index_along(4, row_dims)
    j = index_along(3, row_dims) .+ Int32(first(rows) - 1)
    write = (q .== py) .& (1 .<= i .<= Nx) .& ((j .> 0) .| (2 .* i .> mirror_sum(Nx, ℓx)))
    pivot = tile_column(Hx, (nx, px, 1, py, 1)) .== 1

    tiles = pinned(reshaped(parent(c), nx, px, ny, py, K), mesh, tile_spec(mesh))
    south = first(rows) + ny - Hy - 1
    donor = first_donor(ℓy, ny, Hy)
    mirror = mirrored(tiles[:, :, donor:donor+length(rows)-1, :, :], ℓx, pivot, mesh)
    north = ifelse.(write, convert(Reactant.unwrapped_eltype(parent(c)), sign) .* mirror, tiles[:, :, south+1:ny, :, :])
    halo = southern_halo(tiles, southern, Nz, (Nx, Hx, Hy))
    tiles = pinned(joined((halo, tiles[:, :, Hy+1:south, :, :], north), 3), mesh, tile_spec(mesh))
    parent(c)[:, :, :] = reshaped(tiles, Mx, My, K)
    return nothing
end

# Whether the tiles are equal, and those next to the fold hold all of its donors
function local_fold(c, grid, arch)
    px, py = size(arch.connectivity)
    Mx, My, _ = size(parent(c))
    return Mx == grid.Nx + 2grid.Hx && My == grid.Ny + 2grid.Hy && Mx % px == 0 && My % py == 0 && My ÷ py > 2grid.Hy
end

function DistributedComputations.distributed_fill_halo_event!(c, kernel!, bcs::Tuple{Any, UZBC}, loc, arch::ShardedDistributed,
                                                              grid, buffers, args; kwargs...)
    south, north = bcs
    if local_fold(c, grid, arch)
        south isa FBC || fill_halo_event!(c, kernel!, (south, nothing), loc, grid, args...; kwargs...)
        fill_south_and_fold!(c, south, north.condition, loc, size(grid, loc)[3], (grid.Nx, grid.Hx, grid.Hy), arch)
    else
        length(arch.connectivity) > 1 && warn_global_fill("fold", c, arch)
        fill_halo_event!(c, kernel!, bcs, loc, grid, args...; kwargs...)
    end
    return nothing
end

end # module
