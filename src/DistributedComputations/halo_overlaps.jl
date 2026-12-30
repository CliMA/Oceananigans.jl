using Oceananigans.Grids: Periodic, SerialFoldedTopology

#####
##### The halo regions of a rank filled by other ranks
#####

# The sides `(; west, east, south, north)` on which `rank` receives the halo of a field at `loc`ation from other ranks
function communicating_sides(connectivity, rank, loc)
    x, y, _ = connectivity.ranges[rank + 1]
    Nx, Ny, _ = connectivity.size
    TX, TY, _ = connectivity.topology

    periodic_x = TX === Periodic && length(x) < Nx
    periodic_y = TY === Periodic && length(y) < Ny
    folded = TY <: SerialFoldedTopology && length(x) < Nx

    west  = !isnothing(loc[1]) && (first(x) > 1  || periodic_x)
    east  = !isnothing(loc[1]) && (last(x)  < Nx || periodic_x)
    south = !isnothing(loc[2]) && (first(y) > 1  || periodic_y)
    north = !isnothing(loc[2]) && (last(y)  < Ny || periodic_y || folded)

    return (; west, east, south, north)
end

# Global indices of the parent array of `rank` and of the cells it sends: its interior and the halos it fills itself.
# A windowed direction holds only the cells of its window
function parent_and_send_indices(connectivity, rank, halo, loc, indices)
    x, y, _ = connectivity.ranges[rank + 1]
    Nx, Ny, _ = connectivity.size
    TX, TY, _ = connectivity.topology
    Hx, Hy, _ = halo
    (; west, east, south, north) = communicating_sides(connectivity, rank, loc)

    last_x = last(x) == Nx ? length(loc[1], TX(), Nx) : last(x)
    last_y = last(y) == Ny ? length(loc[2], TY(), Ny) : last(y)

    parent_x = isnothing(loc[1]) ? (1:1) : (first(x) - Hx : last_x + Hx)
    parent_y = isnothing(loc[2]) ? (1:1) : (first(y) - Hy : last_y + Hy)

    send_x = (west  ? first(x) : first(parent_x)) : (east  ? last_x : last(parent_x))
    send_y = (south ? first(y) : first(parent_y)) : (north ? last_y : last(parent_y))

    window_x = isnothing(loc[1]) || indices[1] isa Colon ? nothing : first(x) - 1 .+ indices[1]
    window_y = isnothing(loc[2]) || indices[2] isa Colon ? nothing : first(y) - 1 .+ indices[2]

    parent = (something(window_x, parent_x), something(window_y, parent_y))
    send   = (something(window_x, send_x),   something(window_y, send_y))

    return (; parent, send)
end

# The halo cells `(i, j)` in `indices` take the value of the cell `(i + shift[1], j + shift[2])`, or of `(shift[1] - i, shift[2] - j)`
# when `mirrored` across a fold
struct HaloRegion
     indices :: NTuple{2, UnitRange{Int}}
    mirrored :: Bool
       shift :: NTuple{2, Int}
end

function halo_regions(grid, loc)
    Nx, Ny, _ = architecture(grid).connectivity.size
    Hx, Hy, _ = halo_size(grid)
    return [HaloRegion((1 - Hx : Nx + Hx + 1, 1 - Hy : Ny + Hy + 1), false, (0, 0))]
end

# The halo regions of `receiver` filled with cells sent by `sender`, in global indices
function recv_regions(grid, receiver, sender, loc, indices)
    connectivity = architecture(grid).connectivity
    Nx, Ny, _ = connectivity.size
    TX, TY, _ = connectivity.topology
    r = connectivity.ranges[receiver + 1]
    s = connectivity.ranges[sender + 1]
    regions = HaloRegion[]

    # Halos span the whole vertical and the reduced directions, so ranks pair up only where they share those positions
    shares(d) = first(r[d]) ∈ s[d]
    paired = shares(3) && (!isnothing(loc[1]) || shares(1)) && (!isnothing(loc[2]) || shares(2))
    paired || return regions

    parent_x, parent_y = parent_and_send_indices(connectivity, receiver, halo_size(grid), loc, indices).parent
    send_x, send_y = parent_and_send_indices(connectivity, sender, halo_size(grid), loc, indices).send

    # The periodic copies of the halo regions, in the directions where the sender does not hold the whole domain
    x_shifts = TX === Periodic && length(s[1]) < Nx ? (-Nx, 0, Nx) : (0,)
    y_shifts = TY === Periodic && length(s[2]) < Ny ? (-Ny, 0, Ny) : (0,)

    for region in halo_regions(grid, loc), x_shift in x_shifts, y_shift in y_shifts
        mirrored = region.mirrored
        shift = region.shift .+ (x_shift, y_shift)

        # A rank already holds its own copies, but not its own mirror values
        receiver == sender && !mirrored && continue

        # The cells of the receiver whose value is sent by the sender: sent cells never overlap, so these are halo
        # cells, or cells of the fold row that take their mirror value
        i = mirrored ? (shift[1] - last(send_x) : shift[1] - first(send_x)) : (first(send_x) - shift[1] : last(send_x) - shift[1])
        j = mirrored ? (shift[2] - last(send_y) : shift[2] - first(send_y)) : (first(send_y) - shift[2] : last(send_y) - shift[2])
        recv_indices = (intersect(parent_x, region.indices[1], i), intersect(parent_y, region.indices[2], j))

        all(!isempty, recv_indices) && push!(regions, HaloRegion(recv_indices, mirrored, shift))
    end

    return regions
end
