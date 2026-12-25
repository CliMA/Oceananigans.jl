#####
##### Interpolation tables of a sharded Yin-Yang grid: which nodes of the other panel each device needs, which of
##### them it holds itself, and how it interpolates its own receivers from them. They are computed once on the CPU,
##### when the grid is built, and then each device holds its own part of them, as arrays of size (·, px, py, ·).
##### They are arrays on the devices rather than constants of the compiled exchange for two reasons: a constant holds
##### the tables of all the devices on every device, and the compiler writes a constant with uniform parts as a
##### padded smaller one, whose padding XLA sends between the devices of a split array.
#####
##### `px × py` devices form a mesh, and device `d = p + (q - 1) px` is at `(p, q)`. Yin is split into `px × py` tiles,
##### with tile `(a, b)` on the device at `(a, b)`. Yang is split in the same way, or into `py × px` tiles with tile
##### `(a, b)` on the device at `(b, a)`: the axes of the panels are rotated against each other, so that this can put
##### the donors of a tile of one panel in the tile of the other panel that is on the same device.
#####

"""
    PanelTiling(nodes, tiles, transposed)

The split of the arrays of a panel, halos included, into `tiles = (qx, qy)` tiles of `nodes = (nx, ny)` nodes. Tile
`(a, b)` is on the device at `(a, b)` of the mesh of devices, or at `(b, a)` if `transposed`.
"""
struct PanelTiling
    nodes :: NTuple{2, Int}
    tiles :: NTuple{2, Int}
    transposed :: Bool
end

function PanelTiling(arch, panel)
    Nx, Ny, _ = size(panel)
    Hx, Hy, _ = halo_size(panel)
    Mx, My = Nx + 2Hx, Ny + 2Hy
    qx, qy, qz = arch.ranks

    qz == 1 && Mx % qx == 0 && My % qy == 0 ||
        throw(ArgumentError("A $qx × $qy × $qz partition does not evenly divide the $Mx × $My columns, halos included, " *
                            "of each YinYangGrid panel."))

    return PanelTiling((Mx ÷ qx, My ÷ qy), (qx, qy), arch.connectivity isa TransposedMesh)
end

mesh_size(tiling::PanelTiling) = tiling.transposed ? reverse(tiling.tiles) : tiling.tiles
mesh_axes(tiling::PanelTiling) = tiling.transposed ? (:y, :x) : (:x, :y)

tile_node(tiling::PanelTiling, (i, j)) = (mod1(i, tiling.nodes[1]), mod1(j, tiling.nodes[2]))

function device(tiling::PanelTiling, (i, j))
    a, b = cld(i, tiling.nodes[1]), cld(j, tiling.nodes[2])
    p, q = tiling.transposed ? (b, a) : (a, b)
    return p + (q - 1) * mesh_size(tiling)[1]
end

# An array of size (n, devices, ·) on the devices of `mesh`, with size (n, px, py, ·). An empty array stays as it is.
function on_devices(a, tiling, mesh)
    isempty(a) && return a
    return Reactant.to_rarray(reshape(a, size(a, 1), mesh_size(tiling)..., :);
                              sharding = Sharding.NamedSharding(mesh, (nothing, :x, :y, nothing)))
end

"""
    PanelDonors(tiling, needed, route, r, mesh)

The nodes of a panel with `tiling` that the devices read to fill the other panel, panel `r`, where `needed[to, from]`
lists the nodes that device `to` needs from the tile of device `from`. The nodes that a device needs from its own tile
are not sent. The others travel by the `route`, which serves both panels.
"""
struct PanelDonors{O, I, R}
    tiling :: PanelTiling
    own :: O  # (nodes, px, py, 2): the nodes (i, j) of its tile that each device reads itself
    sent :: I # (nodes, px, py, 2): the nodes (i, j) of its tile that each device sends, in the order of the route
    route :: R
end

# The nodes that a device reads from its own tile, with the padding
own_nodes(needed) = maximum(length(nodes) for ((to, from), nodes) in needed if to == from; init = 1)

function PanelDonors(tiling, needed, route, r, mesh)
    P = devices(tiling)
    own = ones(Int, own_nodes(needed), P, 2) # padded with the first node of the tile
    sent = ones(Int, sent_nodes(route, r), P, 2)
    starts = block_starts(route, needed, r)

    for ((to, from), nodes) in needed, (n, node) in enumerate(nodes)
        if to == from
            own[n, to, :] .= tile_node(tiling, node)
        else
            sent[starts[to, from].sent + n, from, :] .= tile_node(tiling, node)
        end
    end

    return PanelDonors(tiling, on_devices(own, tiling, mesh), on_devices(sent, tiling, mesh), route)
end

devices(tiling::PanelTiling) = prod(tiling.tiles)

# The place of `node` on device `to`, which holds the donors as one list: the `own_length` nodes of its own tile, then
# the blocks it receives, which start at `starts`
function buffer_index(node, to, donor_tiling, needed, own_length, starts)
    from = device(donor_tiling, node)
    n = searchsortedfirst(needed[to, from], node)
    return to == from ? n : own_length + starts[to, from].received + n
end

stored_receiver(table, m, (Hx, Hy)) = (table.receivers.i[m] + Hx, table.receivers.j[m] + Hy)
stored_donor(table, m, a, b, (Hx, Hy)) = (table.donors.i[m] + Hx + a - 1, table.donors.j[m] + Hy + b - 1)

# The donors that the receivers of `table` in the tile of device `to` need from the tile of device `from`, as
# `needed[to, from]`, added to `needed`
function add_needed_donors!(needed, table::YinYangInterpolationTable{S}, tiling, donor_tiling, halo) where S
    for m in 1:length(table)
        to = device(tiling, stored_receiver(table, m, halo))
        for b in 1:S, a in 1:S
            donor = stored_donor(table, m, a, b, halo)
            push!(get!(Set{NTuple{2, Int}}, needed, (to, device(donor_tiling, donor))), donor)
        end
    end
    return needed
end

"""
    PanelReceivers{S}(tiling, donors, receivers, received, stencil, weights, rotation)

How the devices fill the nodes of a panel with `tiling` that a `YinYangInterpolationTable` with `S × S` stencils
interpolates from the `donors` of the other panel. Each device holds its part of the arrays, whose second and third
dimensions are the mesh of devices.
"""
struct PanelReceivers{S, D, I, B, T, W, R}
    tiling :: PanelTiling
    donors :: D
    receivers :: I # (receivers, px, py, 2): the nodes (i, j) of its tile that each device fills
    received :: B  # (receivers, px, py, 1): false for padding, nodes that keep their value
    stencil :: T   # (receivers * S * S, px, py, 1): where each device holds the donors of each receiver
    weights :: W   # (; x, y), of size (receivers * S, px, py, 1)
    rotation :: R  # (; cosψ, sinψ), of size (receivers, px, py, 1)

    PanelReceivers{S}(tiling, donors::D, receivers::I, received::B, stencil::T, weights::W, rotation::R) where {S, D, I, B, T, W, R} =
        new{S, D, I, B, T, W, R}(tiling, donors, receivers, received, stencil, weights, rotation)
end

# The first `n` nodes of a tile that are not in `nodes`
function other_nodes(tiling, nodes, n)
    taken = Set(nodes)
    free = Iterators.filter(!in(taken), Iterators.product(1:tiling.nodes[1], 1:tiling.nodes[2]))
    return collect(NTuple{2, Int}, Iterators.take(free, n))
end

# The receivers of `table` in panel `r`, with `tiling` and horizontal `halo`, on the devices of `mesh`, which read the
# `donors` listed in `needed`
function PanelReceivers(table::YinYangInterpolationTable{S}, tiling, donors, needed, r, halo, mesh) where S
    P = devices(tiling)
    own_length, starts = own_nodes(needed), block_starts(donors.route, needed, r)
    mine = [Int[] for _ in 1:P]
    foreach(m -> push!(mine[device(tiling, stored_receiver(table, m, halo))], m), 1:length(table))

    # Receivers are padded with distinct nodes, so that each device writes every node of its list once
    N = maximum(length, mine)
    nodes = [NTuple{2, Int}[tile_node(tiling, stored_receiver(table, m, halo)) for m in mine[d]] for d in 1:P]
    nodes = [[nodes[d]; other_nodes(tiling, nodes[d], N - length(nodes[d]))] for d in 1:P]
    receivers = [nodes[d][n][c] for n in 1:N, d in 1:P, c in 1:2]
    received = [n ≤ length(mine[d]) for n in 1:N, d in 1:P]

    padded(f, n, d, padding) = received[n, d] ? f(mine[d][n]) : padding
    stencil = [padded(m -> buffer_index(stored_donor(table, m, a, b, halo), d, donors.tiling, needed, own_length, starts), n, d, 1)
               for n in 1:N, a in 1:S, b in 1:S, d in 1:P]
    weights = map(w -> [padded(m -> w[m, a], n, d, zero(eltype(w))) for n in 1:N, a in 1:S, d in 1:P], table.weights)
    rotation = map(r -> [padded(m -> r[m], n, d, zero(eltype(r))) for n in 1:N, d in 1:P], table.rotation)

    held(a) = on_devices(reshape(a, :, P), tiling, mesh)
    return PanelReceivers{S}(tiling, donors, on_devices(receivers, tiling, mesh), held(received), held(stencil),
                             map(held, weights), map(held, rotation))
end

"""
    ShardedInterpolationTable(panels)

A `YinYangInterpolationTable` divided over the devices: the `PanelReceivers` of each of the two `panels`, filled
from the other panel.
"""
struct ShardedInterpolationTable{S, P <: NTuple{2, PanelReceivers{S}}}
    panels :: P
end

Base.isempty(table::ShardedInterpolationTable) = all(panel -> isempty(panel.receivers), table.panels)

tables(interpolation::YinYangInterpolation) = (getfield(interpolation, name) for name in fieldnames(YinYangInterpolation))

"""
    shard_interpolations(interpolations, tilings, halo, mesh, communication)

Return each `YinYangInterpolation` of `interpolations`, held on the CPU, divided over the devices that hold the two
panels with `tilings` and horizontal `halo`, on the devices of `mesh`. All their tables read the same `PanelDonors` of
each panel: a node that several tables, at any location, need on a device is held there once, and one fill of the
donors serves them all. The donors travel between the devices by `communication`, `AllToAll()` or `PointToPoint()`.
"""
function shard_interpolations(interpolations, tilings, halo, mesh, communication)
    # `needed[r]` for the receivers in panel `r`, whose donors are in the other panel
    needed = ntuple(2) do r
        lists = Dict{NTuple{2, Int}, Set{NTuple{2, Int}}}()
        for interpolation in interpolations, table in tables(interpolation)
            add_needed_donors!(lists, table, tilings[r], tilings[3 - r], halo)
        end
        Dict(pair => sort!(collect(nodes)) for (pair, nodes) in lists)
    end
    route = donor_route(communication, needed, devices(tilings[1]))
    donors = ntuple(r -> PanelDonors(tilings[3 - r], needed[r], route, r, mesh), 2)
    shard(table) = ShardedInterpolationTable(ntuple(r -> PanelReceivers(table, tilings[r], donors[r], needed[r], r, halo, mesh), 2))
    return map(interpolation -> YinYangInterpolation(map(shard, tables(interpolation))...), interpolations)
end

# The donors, counted for every receiver that reads them, that are in a tile of another device
donors_on_other_devices(table::YinYangInterpolationTable{S}, tilings, halo) where S =
    sum(count(device(tilings[r], stored_receiver(table, m, halo)) != device(tilings[3 - r], stored_donor(table, m, a, b, halo))
              for m in 1:length(table), a in 1:S, b in 1:S) for r in 1:2)
