module ShardedPoles

using Oceananigans.BoundaryConditions: AcrossPoleNormalFlowBC, AcrossPoleValueBC, across_pole_sign, fill_halo_event!
using Oceananigans.DistributedComputations: DistributedComputations
using Oceananigans.Grids: Center, Face
using Reactant: Ops

using ..Architectures: ShardedDistributed
using ..MultiRegion: joined, pinned, reshaped
using ..ShardedFold: index_along, tile_column, tile_spec

#####
##### The rows across the poles of a sharded latitude-longitude grid. A halo row takes the values half a turn away, which
##### lie on the tile `(p + px / 2, py)` apart from `Hx` columns, because the stored columns of a row include its halos.
#####

roll_tiles(a, n) = n == 0 ? a : joined((a[:, n+1:end, :, :, :], a[:, 1:n, :, :, :]), 2)

# The values half a turn away in the interior columns of a block of rows of every tile, of size (nx, px, rows, py, levels)
function half_turn(block, (Nx, Hx), mesh)
    nx, px = size(block)
    if px == 1
        west, east = Hx+1:Hx+Nx÷2, Hx+Nx÷2+1:Hx+Nx
        return joined((block[1:Hx, :, :, :, :], block[east, :, :, :, :], block[west, :, :, :, :], block[Hx+Nx+1:nx, :, :, :, :]), 1)
    end
    opposite = pinned(roll_tiles(block, px ÷ 2), mesh, tile_spec(mesh))
    previous = pinned(roll_tiles(opposite[nx-Hx+1:nx, :, :, :, :], px - 1), mesh, tile_spec(mesh))
    following = pinned(roll_tiles(opposite[1:Hx, :, :, :, :], 1), mesh, tile_spec(mesh))
    eastward = joined((previous, opposite[1:nx-Hx, :, :, :, :]), 1)
    westward = joined((opposite[Hx+1:nx, :, :, :, :], following), 1)
    return ifelse.(index_along(2, size(block)) .<= px ÷ 2, eastward, westward)
end

# The pole is a row of y faces, which takes the mean of its two neighbors on the great circle through the pole
south_rows(::Center, halo, neighbor) = halo
south_rows(::Face, halo, neighbor) = joined((halo, (neighbor .+ halo[:, :, end:end, :, :]) ./ 2), 3)
north_rows(::Center, halo, neighbor) = halo
function north_rows(::Face, halo, neighbor)
    pole = (neighbor .+ halo[:, :, 1:1, :, :]) ./ 2
    return size(halo, 3) == 1 ? pole : joined((pole, halo[:, :, 1:end-1, :, :]), 3)
end

function fill_across_poles!(c, sign, ℓy, Nz, (Nx, Hx, Hy, Hz), arch)
    mesh = arch.connectivity
    px, py = size(mesh)
    Mx, My, K = size(parent(c))
    nx, ny = Mx ÷ px, My ÷ py
    tiles = pinned(reshaped(parent(c), nx, px, ny, py, K), mesh, tile_spec(mesh))

    face = ℓy isa Face
    donors = joined((tiles[:, :, Hy+1+face:2Hy+face, :, :], tiles[:, :, ny-2Hy+1:ny-Hy, :, :]), 3)
    across = sign .* half_turn(donors, (Nx, Hx), mesh)
    south = south_rows(ℓy, Ops.reverse(across[:, :, 1:Hy, :, :]; dimensions = [3]), tiles[:, :, Hy+2:Hy+2, :, :])
    north = north_rows(ℓy, Ops.reverse(across[:, :, Hy+1:2Hy, :, :]; dimensions = [3]), tiles[:, :, ny-Hy:ny-Hy, :, :])

    dims = (nx, px, 1, py, K)
    i, q, k = tile_column(Hx, dims), index_along(4, dims), index_along(5, dims)
    interior = (1 .<= i .<= Nx) .& (Hz .< k .<= Hz + Nz)
    last_south, first_north = size(south, 3), ny - size(north, 3) + 1
    south = ifelse.(interior .& (q .== 1), south, tiles[:, :, 1:last_south, :, :])
    north = ifelse.(interior .& (q .== py), north, tiles[:, :, first_north:ny, :, :])
    tiles = pinned(joined((south, tiles[:, :, last_south+1:first_north-1, :, :], north), 3), mesh, tile_spec(mesh))
    parent(c)[:, :, :] = reshaped(tiles, Mx, My, K)
    return nothing
end

# Whether the tiles are equal, face each other across the poles and hold the donors of their halos
function local_poles(c, grid, arch)
    px, py = size(arch.connectivity)
    Mx, My, _ = size(parent(c))
    return Mx == grid.Nx + 2grid.Hx && My == grid.Ny + 2grid.Hy && Mx % px == 0 && My % py == 0 &&
           (px == 1 || iseven(px)) && Mx ÷ px > grid.Hx && My ÷ py > 2grid.Hy + 1
end

const AcrossPoleBC = Union{AcrossPoleValueBC, AcrossPoleNormalFlowBC}

function DistributedComputations.distributed_fill_halo_event!(c, kernel!, bcs::Tuple{AcrossPoleBC, AcrossPoleBC}, loc, arch::ShardedDistributed,
                                                              grid, buffers, args; kwargs...)
    if local_poles(c, grid, arch)
        fill_across_poles!(c, across_pole_sign(c, loc), loc[2], size(grid, loc)[3], (grid.Nx, grid.Hx, grid.Hy, grid.Hz), arch)
    else
        fill_halo_event!(c, kernel!, bcs, loc, grid, args...; kwargs...)
    end
    return nothing
end

end # module
