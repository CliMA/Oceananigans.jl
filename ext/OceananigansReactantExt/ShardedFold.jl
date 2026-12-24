module ShardedFold

using Oceananigans.BoundaryConditions: UZBC, fill_halo_event!
using Oceananigans.DistributedComputations: DistributedComputations
using Oceananigans.Grids: Center, Face
using Reactant: Reactant, Ops

using ..Architectures: ShardedDistributed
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

mirror_index(i, Nx, ::Center) = mod1(Nx - i + 1, Nx)
mirror_index(i, Nx, ::Face) = mod1(Nx - i + 2, Nx)

# At y centers the last row lies on the fold: its redundant half is replaced too
fold_rows(::Center, Hy) = 0:Hy
fold_rows(::Face, Hy) = 1:Hy
first_donor(::Center, ny, Hy) = ny - 2Hy
first_donor(::Face, ny, Hy) = ny - 2Hy + 1

# As the kernels of a `UPivotZipperBoundaryCondition`
function fill_fold!(c, sign, (ℓx, ℓy, _), (Nx, Hx, Hy), arch)
    mesh = arch.connectivity
    px, py = size(mesh)
    Mx, My, K = size(parent(c))
    nx, ny = Mx ÷ px, My ÷ py

    column(l, p) = l + (p - 1) * nx - Hx
    rows = fold_rows(ℓy, Hy)
    replaced(i, j) = 1 <= i <= Nx && (j > 0 || i > mirror_index(i, Nx, ℓx))
    write = Ops.constant([q == py && replaced(column(l, p), j) for l in 1:nx, p in 1:px, j in rows, q in 1:py, _ in 1:1])
    pivot = Ops.constant([column(l, p) == 1 for l in 1:nx, p in 1:px, _ in 1:1, _ in 1:1, _ in 1:1])

    tiles = pinned(reshaped(parent(c), nx, px, ny, py, K), mesh, tile_spec(mesh))
    south = first(rows) + ny - Hy - 1
    donor = first_donor(ℓy, ny, Hy)
    mirror = mirrored(tiles[:, :, donor:donor+length(rows)-1, :, :], ℓx, pivot, mesh)
    north = ifelse.(write, convert(Reactant.unwrapped_eltype(parent(c)), sign) .* mirror, tiles[:, :, south+1:ny, :, :])
    tiles = pinned(joined((tiles[:, :, 1:south, :, :], north), 3), mesh, tile_spec(mesh))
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
        fill_halo_event!(c, kernel!, (south, nothing), loc, grid, args...; kwargs...)
        fill_fold!(c, north.condition, loc, (grid.Nx, grid.Hx, grid.Hy), arch)
    else
        fill_halo_event!(c, kernel!, bcs, loc, grid, args...; kwargs...)
    end
    return nothing
end

end # module
