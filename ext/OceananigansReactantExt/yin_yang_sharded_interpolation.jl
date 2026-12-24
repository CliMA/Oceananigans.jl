#####
##### Interpolation tables of a sharded Yin-Yang grid: which nodes of the other panel each device needs, which of
##### them it holds itself, and how it interpolates its own receivers from them. They are computed once on the CPU,
##### when the grid is built.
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

"""
    PanelDonors(tiling, needed)

The nodes of a panel with `tiling` that the devices read to fill the other panel, where `needed[to, from]` lists
the nodes that device `to` needs from the tile of device `from`. The nodes that a device needs from its own tile are
not sent. Lists shorter than the longest are padded.
"""
struct PanelDonors
    tiling :: PanelTiling
    own :: Array{Int, 3}  # (nodes, devices, 2): the nodes (i, j) of its tile that each device reads itself
    sent :: Array{Int, 4} # (slots, to, from, 2): the nodes (i, j) of its tile that device `from` sends to device `to`
end

function PanelDonors(tiling, needed::Matrix)
    P = size(needed, 1)
    own_nodes = max(1, maximum(length(needed[d, d]) for d in 1:P))
    slots = max(1, maximum(length(needed[to, from]) for to in 1:P, from in 1:P if to != from; init = 0))
    node(to, from, n) = tile_node(tiling, get(needed[to, from], n, (1, 1)))
    own = [node(d, d, n)[c] for n in 1:own_nodes, d in 1:P, c in 1:2]
    sent = [to == from ? 1 : node(to, from, n)[c] for n in 1:slots, to in 1:P, from in 1:P, c in 1:2]
    return PanelDonors(tiling, own, sent)
end

# A device holds the donors as one list: those of its own tile, then one block of slots for each device
function buffer_index(donors::PanelDonors, needed, node, to)
    from = device(donors.tiling, node)
    n = searchsortedfirst(needed[to, from], node)
    return to == from ? n : size(donors.own, 1) + (from - 1) * size(donors.sent, 1) + n
end

"""
    PanelReceivers{S}(tiling, donors, receivers, received, stencil, weights, rotation)

How the devices fill the nodes of a panel with `tiling` that a `YinYangInterpolationTable` with `S × S` stencils
interpolates from the `donors` of the other panel.
"""
struct PanelReceivers{S, W, R}
    tiling :: PanelTiling
    donors :: PanelDonors
    receivers :: Array{Int, 3} # (receivers, devices, 2): the nodes (i, j) of its tile that each device fills
    received :: Matrix{Bool}   # (receivers, devices): false for padding, nodes that keep their value
    stencil :: Array{Int, 4}   # (receivers, S, S, devices): where each device holds the donors of each receiver
    weights :: W               # (; x, y), of size (receivers, S, devices)
    rotation :: R              # (; cosψ, sinψ), of size (receivers, devices)

    PanelReceivers{S}(tiling, donors, receivers, received, stencil, weights::W, rotation::R) where {S, W, R} =
        new{S, W, R}(tiling, donors, receivers, received, stencil, weights, rotation)
end

function PanelReceivers(table::YinYangInterpolationTable{S}, tiling, donor_tiling, (Hx, Hy)) where S
    P = prod(tiling.tiles)
    receiver(m) = (table.receivers.i[m] + Hx, table.receivers.j[m] + Hy)
    donor(m, a, b) = (table.donors.i[m] + Hx + a - 1, table.donors.j[m] + Hy + b - 1)

    # The receivers of each device, and the donors that they need from the tile of every device
    mine = [filter(m -> device(tiling, receiver(m)) == d, 1:length(table)) for d in 1:P]
    needed = [NTuple{2, Int}[] for _ in 1:P, _ in 1:P]
    for to in 1:P, m in mine[to], b in 1:S, a in 1:S
        push!(needed[to, device(donor_tiling, donor(m, a, b))], donor(m, a, b))
    end
    needed = map(sort! ∘ unique, needed)
    donors = PanelDonors(donor_tiling, needed)

    # Receivers are padded with distinct nodes, so that each device writes every node of its list once
    N = maximum(length, mine)
    tile = vec(collect(Iterators.product(1:tiling.nodes[1], 1:tiling.nodes[2])))
    receiver_nodes = [(nodes = tile_node.(Ref(tiling), receiver.(m)); first([nodes; setdiff(tile, nodes)], N)) for m in mine]
    receivers = [receiver_nodes[d][n][c] for n in 1:N, d in 1:P, c in 1:2]
    received = [n ≤ length(mine[d]) for n in 1:N, d in 1:P]

    padded(f, n, d, padding) = received[n, d] ? f(mine[d][n]) : padding
    stencil = [padded(m -> buffer_index(donors, needed, donor(m, a, b), d), n, d, 1) for n in 1:N, a in 1:S, b in 1:S, d in 1:P]
    weights = map(w -> [padded(m -> w[m, a], n, d, zero(eltype(w))) for n in 1:N, a in 1:S, d in 1:P], table.weights)
    rotation = map(r -> [padded(m -> r[m], n, d, zero(eltype(r))) for n in 1:N, d in 1:P], table.rotation)

    return PanelReceivers{S}(tiling, donors, receivers, received, stencil, weights, rotation)
end

"""
    ShardedInterpolationTable(table, tilings, halo)

Return the `YinYangInterpolationTable` `table`, held on the CPU, divided over the devices that hold the two panels
with `tilings` and horizontal `halo`. Each panel has its `PanelReceivers`, filled from the other panel.
"""
struct ShardedInterpolationTable{S, P <: NTuple{2, PanelReceivers{S}}}
    panels :: P
end

ShardedInterpolationTable(table::YinYangInterpolationTable, tilings, halo) =
    ShardedInterpolationTable(ntuple(r -> PanelReceivers(table, tilings[r], tilings[3 - r], halo), 2))

Base.isempty(table::ShardedInterpolationTable) = all(panel -> isempty(panel.receivers), table.panels)

# The donors, counted for every receiver that reads them, that are in a tile of another device
function donors_on_other_devices(table::YinYangInterpolationTable{S}, tilings, (Hx, Hy)) where S
    receiver(m) = (table.receivers.i[m] + Hx, table.receivers.j[m] + Hy)
    donor(m, a, b) = (table.donors.i[m] + Hx + a - 1, table.donors.j[m] + Hy + b - 1)
    return sum(count(device(tilings[r], receiver(m)) != device(tilings[3 - r], donor(m, a, b)) for m in 1:length(table), a in 1:S, b in 1:S)
               for r in 1:2)
end
