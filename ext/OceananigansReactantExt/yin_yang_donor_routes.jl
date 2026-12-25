#####
##### How the donors of a sharded Yin-Yang grid travel between the devices
#####
##### `needed[r]` holds, for the receivers in panel `r`, the list `needed[r][to, from]` of the nodes of the other panel
##### that device `to` needs from the tile of device `from`. A route decides how these lists are packed on the sending
##### device, how they arrive, and which messages carry them. The lists of both panels share the messages.
#####

"""
    AllToAll()

One all-to-all moves the donors between the panels. Every pair of devices exchanges a block as long as the longest
list of any pair, so that messages, buffers and tables grow with the number of devices. Reverse mode can differentiate it.
"""
struct AllToAll end

"""
    PointToPoint()

Rounds of collective permutes move the donors between the panels. A round pairs each device with at most one receiver
and one sender, and only devices that share a part of a panel edge are paired. The number of rounds is about the
largest number of partners of a device, whatever the number of devices, and the blocks have the length of the longest
list of their round.

The transpose of a round is the round with its pairs reversed, so that reverse mode communicates in the same way. This
needs a reverse rule for `sdy.manual_computation` in Enzyme-JAX, which released libraries do not have: with them,
compiling a gradient ends with the error "could not compute the adjoint for this operation".
"""
struct PointToPoint end

struct AllToAllRoute
    devices :: Int
    slots :: NTuple{2, Int} # the length of a block, for the receivers in each panel
end

struct Round
    pairs :: Vector{NTuple{2, Int}} # (from, to)
    slots :: NTuple{2, Int}
end

struct PointToPointRoute
    rounds :: Vector{Round}
end

donor_route(grid) = yin_yang_interpolation(grid).center_center.panels[1].donors.route
communication(::AllToAllRoute) = AllToAll()
communication(::PointToPointRoute) = PointToPoint()

# The nodes that a device sends for the receivers in panel `r`, including the padding
sent_nodes(route::AllToAllRoute, r) = route.devices * route.slots[r]
sent_nodes(route::PointToPointRoute, r) = sum(round -> round.slots[r], route.rounds; init = 0)

# For each pair (to, from) of devices in `needed`, the number of nodes before its block in the list that `from` sends,
# and in the list that `to` receives, for the receivers in panel `r`
function block_starts(route::AllToAllRoute, needed, r)
    slots = route.slots[r]
    return Dict((to, from) => (sent = (to - 1) * slots, received = (from - 1) * slots) for (to, from) in keys(needed))
end

function block_starts(route::PointToPointRoute, needed, r)
    first_nodes = cumsum([0; [round.slots[r] for round in route.rounds]])
    return Dict((to, from) => (sent = first_nodes[n], received = first_nodes[n])
                for (n, round) in enumerate(route.rounds) for (from, to) in round.pairs)
end

list_length(lists, pair) = haskey(lists, pair) ? length(lists[pair]) : 0
between_devices(needed) = unique!([pair for lists in needed for pair in keys(lists) if pair[1] != pair[2]])

function donor_route(::AllToAll, needed, devices)
    pairs = between_devices(needed)
    slots = map(lists -> maximum(pair -> list_length(lists, pair), pairs; init = 1), needed)
    return AllToAllRoute(devices, slots)
end

# Pairs with long lists choose their round first, so that lists of similar length share a round
function donor_route(::PointToPoint, needed, devices)
    total(pair) = sum(lists -> list_length(lists, pair), needed)
    pairs = sort!(between_devices(needed); by = pair -> (-total(pair), pair))
    receiving, sending = [BitSet() for _ in 1:devices], [BitSet() for _ in 1:devices]
    members = Vector{NTuple{2, Int}}[] # the pairs of each round

    for (to, from) in pairs
        n = 1
        while n in receiving[to] || n in sending[from]
            n += 1
        end
        n > length(members) && push!(members, NTuple{2, Int}[])
        push!(members[n], (to, from))
        push!(receiving[to], n)
        push!(sending[from], n)
    end

    slots(members) = map(lists -> maximum(pair -> list_length(lists, pair), members), needed)
    return PointToPointRoute([Round(reverse.(pairs), slots(pairs)) for pairs in members])
end

#####
##### Moving the columns `given[r]`, of size (sent nodes, px, py, levels), that the devices send for the receivers in
##### panel `r`. The results have size (sent nodes, devices, levels), in the order in which the devices receive them.
#####

function moved(route::AllToAllRoute, given, mesh)
    P = route.devices
    levels = map(columns -> size(columns, 4), given)
    lengths = route.slots .* levels
    first_rows = (1, 1 + lengths[1])

    # The columns that every device sends, of size (slots, to, from, levels), join one array of size (·, to, from).
    # An array sharded over the devices that give is resharded over the devices that receive, which is one all-to-all.
    packed = map((columns, slots, K) -> reshaped(permutedims(reshaped(columns, slots, P, P, K), (1, 4, 2, 3)), slots * K, P, P),
                 given, route.slots, levels)
    sent = pinned(joined(packed, 1), mesh, (nothing, nothing, (:y, :x)))
    received = pinned(sent, mesh, (nothing, (:y, :x), nothing))

    return map(first_rows, lengths, route.slots, levels) do row, n, slots, K
        columns = permutedims(reshaped(received[row:row+n-1, :, :], slots, K, P, P), (1, 4, 3, 2))
        reshaped(columns, slots * P, P, K)
    end
end

function moved(route::PointToPointRoute, given, mesh)
    px, py = size(mesh)
    received = ([], [])
    first_node = [1, 1]

    for round in route.rounds
        filled = filter(r -> round.slots[r] > 0, (1, 2))
        blocks = map(filled) do r
            block = given[r][first_node[r]:first_node[r]+round.slots[r]-1, :, :, :]
            reshaped(permutedims(block, (1, 4, 2, 3)), round.slots[r] * size(block, 4), px, py)
        end

        arrived = permuted(joined(blocks, 1), round.pairs, mesh)

        first_row = 1
        for r in filled
            slots, K = round.slots[r], size(given[r], 4)
            block = arrived[first_row:first_row+slots*K-1, :, :]
            push!(received[r], permutedims(reshaped(block, slots, K, px, py), (1, 3, 4, 2)))
            first_row += slots * K
            first_node[r] += slots
        end
    end

    return map(received, given) do blocks, columns
        isempty(blocks) ? nothing : reshaped(joined(blocks, 1), size(columns, 1), px * py, size(columns, 4))
    end
end

# The number of device `d = p + (q - 1) px` in the compiled program, where the last axis of the mesh varies fastest
function program_device(d, mesh)
    px, py = size(mesh)
    q, p = fldmod1(d, px)
    return mesh.logical_device_ids[q + (p - 1) * py]
end

# The slabs of `a`, of size (·, px, py), moved from device to device by one collective permute of the `pairs`
# (from, to). A device that is no receiver gets zeros.
function permuted(a, pairs, mesh)
    a = pinned(a, mesh, (nothing, :x, :y))
    T, n = Reactant.unwrapped_eltype(a), size(a, 1)
    slab = MLIR.IR.TensorType([n, 1, 1], MLIR.IR.Type(T))
    device_pairs = [program_device(pair[side], mesh) for pair in pairs, side in 1:2]

    body = MLIR.IR.Block([slab], [MLIR.IR.Location()])
    MLIR.IR.@with_block body begin
        sent = MLIR.Dialects.stablehlo.collective_permute(MLIR.IR.argument(body, 1);
                                                          source_target_pairs = MLIR.IR.DenseElementsAttribute(device_pairs),
                                                          channel_handle = parse(MLIR.IR.Attribute, "#stablehlo.channel_handle<handle = 1, type = 1>"))
        MLIR.Dialects.sdy.return_([MLIR.IR.result(sent, 1)])
    end
    region = MLIR.IR.Region()
    push!(region, body)

    # The devices hold (n, px, py) as (n, 1, 1) each; MLIR lists dimensions as Julia does here
    name = Ops.mesh(mesh).sym_name
    sharding = parse(MLIR.IR.Attribute, "#sdy.sharding_per_value<[<$name, [{}, {\"x\"}, {\"y\"}]>]>")
    computation = MLIR.Dialects.sdy.manual_computation([TracedUtils.get_mlir_data(a)];
                                                       results = [MLIR.IR.TensorType(collect(Int, size(a)), MLIR.IR.Type(T))],
                                                       in_shardings = sharding, out_shardings = sharding,
                                                       manual_axes = parse(MLIR.IR.Attribute, "#sdy<manual_axes{\"x\", \"y\"}>"),
                                                       body = region)
    return TracedRArray{T, 3}((), MLIR.IR.result(computation, 1), size(a))
end
