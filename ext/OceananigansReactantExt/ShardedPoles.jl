module ShardedPoles

using Oceananigans.Architectures: ReactantState
using Oceananigans.BoundaryConditions: BoundaryConditions, AcrossPoleNormalFlowBC, AcrossPoleValueBC, across_pole_sign,
                                          fill_halo_event!, tupled_fill_halo_event!
using Oceananigans.DistributedComputations: DistributedComputations
using Oceananigans.Grids: AbstractGrid, Center, Face
using Reactant: Ops, within_compile

using ..Architectures: ShardedDistributed
using ..MultiRegion: MultiRegion, joined, reshaped
using ..ShardedFold: index_along, tile_column, tile_spec

#####
##### The rows across the poles of a compiled latitude-longitude grid, whose mesh is `nothing` on one device. A halo row
##### takes the values half a turn away, which lie on the tile `(p + px / 2, py)` apart from `Hx` columns, because the stored
##### columns of a row include its halos.
#####

pinned(a, mesh, spec) = MultiRegion.pinned(a, mesh, spec)
pinned(a, ::Nothing, spec) = a

tile_counts(mesh) = size(mesh)
tile_counts(::Nothing) = (1, 1)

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
north_rows(::Center, halo, neighbor, rows) = halo
function north_rows(::Face, halo, neighbor, rows)
    pole = (neighbor .+ halo[:, :, 1:1, :, :]) ./ 2
    return rows == 1 ? pole : joined((pole, halo[:, :, 1:rows-1, :, :]), 3)
end

function fill_across_poles!(c, sign, ℓy, Nz, (Nx, Ny, Hx, Hy, Hz), mesh)
    px, py = tile_counts(mesh)
    Mx, My, K = size(parent(c))
    nx, ny = Mx ÷ px, My ÷ py
    tiles = pinned(reshaped(parent(c), nx, px, ny, py, K), mesh, tile_spec(mesh))

    face = ℓy isa Face
    rows = My - Ny - Hy   # north of the last cell, one more at faces on one device
    last_cell = ny - rows
    donors = joined((tiles[:, :, Hy+1+face:2Hy+face, :, :], tiles[:, :, last_cell-Hy+1:last_cell, :, :]), 3)
    across = sign .* half_turn(donors, (Nx, Hx), mesh)
    south = south_rows(ℓy, Ops.reverse(across[:, :, 1:Hy, :, :]; dimensions = [3]), tiles[:, :, Hy+2:Hy+2, :, :])
    north = north_rows(ℓy, Ops.reverse(across[:, :, Hy+1:2Hy, :, :]; dimensions = [3]), tiles[:, :, last_cell:last_cell, :, :], rows)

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

const AcrossPoleBC = Union{AcrossPoleValueBC, AcrossPoleNormalFlowBC}

# Whether the tiles are equal, face each other across the poles and hold the donors of their halos
function local_poles(c, loc, grid, mesh)
    px, py = tile_counts(mesh)
    Mx, My, K = size(parent(c))
    face_row = isnothing(mesh) && loc[2] isa Face
    whole = Mx == grid.Nx + 2grid.Hx && My == grid.Ny + 2grid.Hy + face_row && (loc[3] isa Nothing || K >= grid.Nz + 2grid.Hz)
    columns = whole && Mx % px == 0 && (px == 1 || iseven(px)) && Mx ÷ px > grid.Hx
    rows = My % py == 0 && My ÷ py > 2grid.Hy + 1
    !isnothing(mesh) && columns && !rows &&
        @warn "The halos across the poles are filled with messages between all devices, because each device needs the same number of stored rows, more than $(2grid.Hy + 1), and $My rows on $py devices give $(My / py)." maxlog=1 _id=Symbol(:poles, My, :_, py)
    return columns && rows
end

function fill_across_poles!(c, loc, grid, mesh)
    Hz = loc[3] isa Nothing ? 0 : grid.Hz
    return fill_across_poles!(c, across_pole_sign(c, loc), loc[2], size(grid, loc)[3], (grid.Nx, grid.Ny, grid.Hx, grid.Hy, Hz), mesh)
end

function DistributedComputations.distributed_fill_halo_event!(c, kernel!, bcs::Tuple{AcrossPoleBC, AcrossPoleBC}, loc, arch::ShardedDistributed,
                                                              grid, buffers, args; kwargs...)
    if local_poles(c, loc, grid, arch.connectivity)
        fill_across_poles!(c, loc, grid, arch.connectivity)
    else
        fill_halo_event!(c, kernel!, bcs, loc, grid, args...; kwargs...)
    end
    return nothing
end

const SerialReactantGrid = AbstractGrid{<:Any, <:Any, <:Any, <:Any, <:ReactantState}

function BoundaryConditions.fill_halo_event!(c, kernel!, bcs::Tuple{AcrossPoleBC, AcrossPoleBC}, loc, grid::SerialReactantGrid, args...; kwargs...)
    if within_compile() && local_poles(c, loc, grid, nothing)
        fill_across_poles!(c, loc, grid, nothing)
    else
        invoke(fill_halo_event!, Tuple{Any, Any, Tuple{Any, Any}, Any, Any, Vararg{Any}}, c, kernel!, bcs, loc, grid, args...; kwargs...)
    end
    return nothing
end

function BoundaryConditions.tupled_fill_halo_event!(c, kernel!, bcs::Tuple{Tuple{AcrossPoleBC, AcrossPoleBC}, Vararg{Tuple{AcrossPoleBC, AcrossPoleBC}}},
                                                     loc, grid::SerialReactantGrid; kwargs...)
    if within_compile() && all(a -> local_poles(a, loc, grid, nothing), c)
        foreach(a -> fill_across_poles!(a, loc, grid, nothing), c)
    else
        invoke(tupled_fill_halo_event!, NTuple{5, Any}, c, kernel!, bcs, loc, grid; kwargs...)
    end
    return nothing
end

end # module
