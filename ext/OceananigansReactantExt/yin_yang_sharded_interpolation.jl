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

stored_receiver(table, m, (Hx, Hy)) = (table.receivers.i[m] + Hx, table.receivers.j[m] + Hy)
stored_donor(table, m, a, b, (Hx, Hy)) = (table.donors.i[m] + Hx + a - 1, table.donors.j[m] + Hy + b - 1)

# The donors that the receivers of `table` in the tile of device `to` need from the tile of device `from`, as
# `needed[to, from]`
function needed_donors(table::YinYangInterpolationTable{S}, tiling, donor_tiling, halo) where S
    P = prod(tiling.tiles)
    needed = [Set{NTuple{2, Int}}() for _ in 1:P, _ in 1:P]
    for m in 1:length(table), b in 1:S, a in 1:S
        donor = stored_donor(table, m, a, b, halo)
        push!(needed[device(tiling, stored_receiver(table, m, halo)), device(donor_tiling, donor)], donor)
    end
    return needed
end

"""
    PanelReceivers{S}(tiling, donors, receivers, received, stencil, weights, rotation)

How the devices fill the nodes of a panel with `tiling` that a `YinYangInterpolationTable` with `S × S` stencils
interpolates from the `donors` of the other panel.
"""
struct PanelReceivers{S, W, R, M}
    tiling :: PanelTiling
    donors :: PanelDonors
    receivers :: Array{Int, 3} # (receivers, devices, 2): the nodes (i, j) of its tile that each device fills
    received :: M              # (receivers, px, py, 1), on the devices: false for padding, nodes that keep their value
    stencil :: Array{Int, 4}   # (receivers, S, S, devices): where each device holds the donors of each receiver
    weights :: W               # (; x, y), of size (receivers, S, devices)
    rotation :: R              # (; cosψ, sinψ), of size (receivers, devices)

    PanelReceivers{S}(tiling, donors, receivers, received::M, stencil, weights::W, rotation::R) where {S, W, R, M} =
        new{S, W, R, M}(tiling, donors, receivers, received, stencil, weights, rotation)
end

# The receivers of `table` in a panel with `tiling` and horizontal `halo`, on the devices of `mesh`, which read the
# `donors` listed in `needed`.
#
# `received` is an array on the devices rather than a constant of the compiled exchange: the compiler writes a
# constant with uniform parts as a padded smaller one, and XLA then sends the padding of a split array between devices.
function PanelReceivers(table::YinYangInterpolationTable{S}, tiling, donors, needed, halo, mesh) where S
    P = prod(tiling.tiles)
    mine = [filter(m -> device(tiling, stored_receiver(table, m, halo)) == d, 1:length(table)) for d in 1:P]

    # Receivers are padded with distinct nodes, so that each device writes every node of its list once
    N = maximum(length, mine)
    tile = vec(collect(Iterators.product(1:tiling.nodes[1], 1:tiling.nodes[2])))
    nodes = [[tile_node(tiling, stored_receiver(table, m, halo)) for m in mine[d]] for d in 1:P]
    nodes = [first([nodes[d]; setdiff(tile, nodes[d])], N) for d in 1:P]
    receivers = [nodes[d][n][c] for n in 1:N, d in 1:P, c in 1:2]
    received = [n ≤ length(mine[d]) for n in 1:N, d in 1:P]

    padded(f, n, d, padding) = received[n, d] ? f(mine[d][n]) : padding
    stencil = [padded(m -> buffer_index(donors, needed, stored_donor(table, m, a, b, halo), d), n, d, 1)
               for n in 1:N, a in 1:S, b in 1:S, d in 1:P]
    weights = map(w -> [padded(m -> w[m, a], n, d, zero(eltype(w))) for n in 1:N, a in 1:S, d in 1:P], table.weights)
    rotation = map(r -> [padded(m -> r[m], n, d, zero(eltype(r))) for n in 1:N, d in 1:P], table.rotation)

    on_devices = Reactant.to_rarray(reshape(received, N, mesh_size(tiling)..., 1);
                                    sharding = Sharding.NamedSharding(mesh, (nothing, :x, :y, nothing)))
    return PanelReceivers{S}(tiling, donors, receivers, on_devices, stencil, weights, rotation)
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
    shard_interpolations(interpolations, tilings, halo, mesh)

Return each `YinYangInterpolation` of `interpolations`, held on the CPU, divided over the devices that hold the two
panels with `tilings` and horizontal `halo`, on the devices of `mesh`. All their tables read the same `PanelDonors` of each panel: a node that
several tables, at any location, need on a device is held there once, and one fill of the donors serves them all.
"""
function shard_interpolations(interpolations, tilings, halo, mesh)
    # `needed[r]` for the receivers in panel `r`, whose donors are in the other panel
    needed = ntuple(2) do r
        lists = [needed_donors(table, tilings[r], tilings[3 - r], halo) for interpolation in interpolations for table in tables(interpolation)]
        map(sort! ∘ collect, reduce((a, b) -> union.(a, b), lists))
    end
    donors = ntuple(r -> PanelDonors(tilings[3 - r], needed[r]), 2)
    shard(table) = ShardedInterpolationTable(ntuple(r -> PanelReceivers(table, tilings[r], donors[r], needed[r], halo, mesh), 2))
    return map(interpolation -> YinYangInterpolation(map(shard, tables(interpolation))...), interpolations)
end

# The donors, counted for every receiver that reads them, that are in a tile of another device
donors_on_other_devices(table::YinYangInterpolationTable{S}, tilings, halo) where S =
    sum(count(device(tilings[r], stored_receiver(table, m, halo)) != device(tilings[3 - r], stored_donor(table, m, a, b, halo))
              for m in 1:length(table), a in 1:S, b in 1:S) for r in 1:2)
