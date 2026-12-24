#####
##### Interpolation tables of a sharded Yin-Yang grid: which nodes of the other panel each device needs from every
##### device, and how it interpolates its own receivers from them. They are computed once on the CPU, when the grid
##### is built.
#####
##### Both panels are split into the same `px × py` tiles of `nx × ny` nodes, halos included, and the tables are
##### those of both panels. Device `d = p + (q - 1) px` holds tile `(p, q)` of each panel.
#####

"""
    ShardedInterpolationTable(table, (Mx, My), (Hx, Hy), (px, py))

Return the `YinYangInterpolationTable` `table`, held on the CPU, divided over `px × py` devices that evenly split
panels stored in arrays of horizontal size `(Mx, My)` with halos `(Hx, Hy)`. The `donor_nodes` lay out a
`DonorBuffer`, which holds on each device the nodes of the other panel that its receivers are interpolated
from. Lists shorter than the longest over the devices are padded.
"""
struct ShardedInterpolationTable{S, W, R}
    tiling :: NTuple{4, Int}     # (nx, px, ny, py)
    donor_nodes :: Array{Int, 4} # (slots, to, from, 2): the nodes (i, j) of its tile that device `from` gives to device `to`
    receivers :: Array{Int, 3}   # (receivers, devices, 2): the nodes (i, j) of its tile that each device fills
    received :: Matrix{Bool}     # (receivers, devices): false for padding, nodes that keep their value
    stencil :: Array{Int, 4}     # (receivers, S, S, devices): the donors of each receiver in the buffer of its device
    weights :: W                 # (; x, y), of size (receivers, S, devices)
    rotation :: R                # (; cosψ, sinψ), of size (receivers, devices)

    ShardedInterpolationTable{S}(tiling, donor_nodes, receivers, received, stencil, weights::W, rotation::R) where {S, W, R} =
        new{S, W, R}(tiling, donor_nodes, receivers, received, stencil, weights, rotation)
end

function ShardedInterpolationTable(table::YinYangInterpolationTable{S}, (Mx, My), (Hx, Hy), (px, py)) where S
    nx, ny, P = Mx ÷ px, My ÷ py, px * py
    device((i, j)) = cld(i, nx) + (cld(j, ny) - 1) * px
    tile_node((i, j)) = (mod1(i, nx), mod1(j, ny))
    receiver(m) = (table.receivers.i[m] + Hx, table.receivers.j[m] + Hy)
    donor(m, a, b) = (table.donors.i[m] + Hx + a - 1, table.donors.j[m] + Hy + b - 1)

    # The receivers of each device, and the donors that they need from the tile of every device
    mine = [filter(m -> device(receiver(m)) == d, 1:length(table)) for d in 1:P]
    needed = [NTuple{2, Int}[] for _ in 1:P, _ in 1:P]
    for to in 1:P, m in mine[to], b in 1:S, a in 1:S
        push!(needed[to, device(donor(m, a, b))], donor(m, a, b))
    end
    needed = map(sort! ∘ unique, needed)

    slots = maximum(length, needed)
    donor_nodes = [tile_node(get(needed[to, from], n, (1, 1)))[c] for n in 1:slots, to in 1:P, from in 1:P, c in 1:2]

    function buffer_index(donor, to)
        from = device(donor)
        return searchsortedfirst(needed[to, from], donor) + (from - 1) * slots
    end

    # Receivers are padded with distinct nodes, so that each device writes every node of its list once
    N = maximum(length, mine)
    tile = vec(collect(Iterators.product(1:nx, 1:ny)))
    receiver_nodes = [(nodes = tile_node.(receiver.(m)); first([nodes; setdiff(tile, nodes)], N)) for m in mine]
    receivers = [receiver_nodes[d][n][c] for n in 1:N, d in 1:P, c in 1:2]
    received = [n ≤ length(mine[d]) for n in 1:N, d in 1:P]

    padded(f, n, d, padding) = received[n, d] ? f(mine[d][n]) : padding
    stencil = [padded(m -> buffer_index(donor(m, a, b), d), n, d, 1) for n in 1:N, a in 1:S, b in 1:S, d in 1:P]
    weights = map(w -> [padded(m -> w[m, a], n, d, zero(eltype(w))) for n in 1:N, a in 1:S, d in 1:P], table.weights)
    rotation = map(r -> [padded(m -> r[m], n, d, zero(eltype(r))) for n in 1:N, d in 1:P], table.rotation)

    return ShardedInterpolationTable{S}((nx, px, ny, py), donor_nodes, receivers, received, stencil, weights, rotation)
end

Base.isempty(table::ShardedInterpolationTable) = isempty(table.receivers)
