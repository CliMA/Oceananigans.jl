#####
##### Routes of the exchange between the panels of a sharded Yin-Yang grid: what each device packs, sends, and
##### interpolates so that the receivers of an interpolation table are filled with messages between pairs of
##### devices. The routes are computed once on the CPU, when the grid is built.
#####
##### Both panels are split into the same `px × py` tiles of `nx × ny` nodes, halos included, and the tables are
##### those of both panels, so one route serves both directions. Device `d = p + (q - 1) px` holds tile `(p, q)` of
##### each panel. Indices in a route are local to a device: nodes of its tile, or slots of its buffer of donor columns.
#####

# A donor column travels from the device that holds it to a device `o` further, cyclically, by one message per
# binary digit of `o`: in round `r` every device sends a buffer to the device `shifts[r]` further.
struct YinYangRoute{S, W, R}
    tiling :: NTuple{4, Int}          # (nx, px, ny, py)
    pack :: Array{Int, 3}             # (slots, devices, 2): the nodes (i, j) of its tile that a device packs first
    shifts :: Vector{Int}             # the distance of each round
    sends :: Vector{Array{Int, 3}}    # (slots, devices, 1) per round: the slots of its buffer that a device sends
    receivers :: Array{Int, 3}        # (receivers, devices, 2): the nodes (i, j) of its tile that a device fills
    received :: Matrix{Bool}          # (receivers, devices): false for padding, nodes that keep their value
    stencil :: Array{Int, 4}          # (receivers, S, S, devices): the slots of the donors of each receiver
    weights :: W                      # (; x, y), of size (receivers, S, devices)
    rotation :: R                     # (; cosψ, sinψ), of size (receivers, devices)

    YinYangRoute{S}(tiling, pack, shifts, sends, receivers, received, stencil, weights::W, rotation::R) where {S, W, R} =
        new{S, W, R}(tiling, pack, shifts, sends, receivers, received, stencil, weights, rotation)
end

Base.isempty(route::YinYangRoute) = !any(route.received)

# The nodes each device holds of the padded lists `nodes[d]`, as an array of size (longest list, devices, 2)
function padded_nodes(nodes, padding = d -> ())
    lists = [vcat(nodes[d], collect(Iterators.take(padding(d), maximum(length, nodes) - length(nodes[d])))) for d in eachindex(nodes)]
    return [get(lists[d], n, (1, 1))[c] for n in 1:maximum(length, nodes), d in eachindex(nodes), c in 1:2]
end

"""
    YinYangRoute(table, (Mx, My), (Hx, Hy), (px, py))

Return the route that fills the receivers of the `YinYangInterpolationTable` `table`, held on the CPU, for panels
stored in arrays of horizontal size `(Mx, My)` with halos `(Hx, Hy)`, split evenly over `px × py` devices.
"""
function YinYangRoute(table::YinYangInterpolationTable{S}, (Mx, My), (Hx, Hy), (px, py)) where S
    nx, ny, P = Mx ÷ px, My ÷ py, px * py
    device(i, j) = cld(i, nx) + (cld(j, ny) - 1) * px
    tile_node((i, j)) = (mod1(i, nx), mod1(j, ny))
    receiver(m) = (table.receivers.i[m] + Hx, table.receivers.j[m] + Hy)
    donor(m, a, b) = (table.donors.i[m] + Hx + a - 1, table.donors.j[m] + Hy + b - 1)

    mine = [filter(m -> device(receiver(m)...) == d, 1:length(table)) for d in 1:P]

    # Every (holder, destination, donor column), and the slot of each column in the buffer of a device that has it
    items = unique((device(donor(m, a, b)...), d, donor(m, a, b)) for d in 1:P for m in mine[d] for a in 1:S for b in 1:S)
    slot = Dict{Tuple{Int, Tuple{Int, Int}}, Int}()
    owned = [sort!(unique(column for (holder, _, column) in items if holder == d)) for d in 1:P]
    for d in 1:P, (n, column) in enumerate(owned[d])
        slot[(d, column)] = n
    end
    pack = padded_nodes([tile_node.(owned[d]) for d in 1:P])

    holder = first.(items)
    slots = size(pack, 1)
    shifts, sends = Int[], Array{Int, 3}[]
    for shift in (2^r for r in 0:ndigits(P - 1; base = 2) - 1)
        next(d) = mod1(d + shift, P)
        moving = [n for (n, (source, destination, _)) in enumerate(items) if isodd(mod(destination - source, P) ÷ shift)]
        # A column that has reached the next device by another path is not sent again
        sent = [sort!(unique(items[n][3] for n in moving if holder[n] == d && !haskey(slot, (next(d), items[n][3])))) for d in 1:P]
        width = maximum(length, sent)
        if width > 0
            push!(shifts, shift)
            push!(sends, [get(slot, (d, get(sent[d], n, nothing)), 1) for n in 1:width, d in 1:P, _ in 1:1])
            for d in 1:P, (n, column) in enumerate(sent[d])
                slot[(next(d), column)] = slots + n
            end
            slots += width
        end
        holder[moving] .= next.(holder[moving])
    end

    # Devices with fewer receivers are padded with other nodes of their tile, which keep their value
    function spare(d)
        filled = Set(tile_node.(receiver.(mine[d])))
        return (node for node in Iterators.product(1:nx, 1:ny) if !(node in filled))
    end

    receivers = padded_nodes([tile_node.(receiver.(mine[d])) for d in 1:P], spare)
    N = size(receivers, 1)
    N ≤ nx * ny || throw(ArgumentError("A device fills more nodes than its $nx × $ny tile holds."))

    listed(f, n, d, default) = n ≤ length(mine[d]) ? f(mine[d][n]) : default
    received = [n ≤ length(mine[d]) for n in 1:N, d in 1:P]
    stencil = [listed(m -> slot[(d, donor(m, a, b))], n, d, 1) for n in 1:N, a in 1:S, b in 1:S, d in 1:P]
    per_receiver(x) = [listed(m -> x[m], n, d, zero(eltype(x))) for n in 1:N, d in 1:P]
    per_donor(x) = [listed(m -> x[m, a], n, d, zero(eltype(x))) for n in 1:N, a in 1:S, d in 1:P]

    return YinYangRoute{S}((nx, px, ny, py), pack, shifts, sends, receivers, received, stencil,
                           map(per_donor, table.weights), map(per_receiver, table.rotation))
end
