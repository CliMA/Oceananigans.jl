#####
##### The exchange between the panels of a sharded Yin-Yang grid, in two steps:
#####
##### 1. `fill_donor_buffers` gives each device the nodes of a panel that it interpolates the other panel from, as a
#####    `DonorBuffer`. A device reads the nodes of its own tile itself, and the others are sent to it. This is the
#####    only communication, one all-to-all for all the buffers filled together.
##### 2. Each device interpolates its receivers from its own buffer.
#####
##### Arrays are viewed as one tile or one buffer per device, with gathers and scatters batched over the devices, so
##### that the work is local to each device.
#####

const ShardedInterpolation = YinYangInterpolation{<:ShardedInterpolationTable}

plain(a) = TracedUtils.materialize_traced_array(a)
reshaped(a, dims...) = Ops.reshape(plain(a), collect(Int, dims))
joined(arrays, dim) = Ops.concatenate([plain(a) for a in arrays], dim)
pinned(a, mesh, spec) = Ops.sharding_constraint(plain(a), Sharding.NamedSharding(mesh, spec))

# Arrays with one slab per device: of size (·, devices, ·), and of size (·, px, py, ·) as the mesh of devices
per_device(a, mesh) = pinned(a, mesh, (nothing, (:y, :x), nothing))
per_mesh_device(a, mesh) = pinned(a, mesh, (nothing, :x, :y, nothing))

# An array of size (·, devices, ·) as a constant of size (·, px, py, ·)
mesh_constant(a, tiling) = Ops.constant(reshape(a, size(a, 1), mesh_size(tiling)..., :))

# Arrays of size (nx, px, ny, py, levels) that hold the tile of each device, and the panel as its own tiles, of
# size (nx, qx, ny, qy, levels). The two differ for a transposed tiling, by the order of the tiles only.
device_tiles(a, mesh) = pinned(a, mesh, (nothing, :x, nothing, :y, nothing))
panel_tiles(a, tiling, mesh) = pinned(a, mesh, (nothing, mesh_axes(tiling)[1], nothing, mesh_axes(tiling)[2], nothing))
reordered(a, tiling) = tiling.transposed ? permutedims(a, (1, 4, 3, 2, 5)) : a

# A panel of size (Mx, My, levels) as the tile of each device
function tiles(a, tiling, mesh)
    (nx, ny), (qx, qy) = tiling.nodes, tiling.tiles
    a = panel_tiles(reshaped(a, nx, qx, ny, qy, size(a, 3)), tiling, mesh)
    return device_tiles(reordered(a, tiling), mesh)
end

# The panel that the devices hold as `tiles`
function panel(tiles, tiling, mesh)
    (nx, ny), (qx, qy) = tiling.nodes, tiling.tiles
    a = panel_tiles(reordered(device_tiles(tiles, mesh), tiling), tiling, mesh)
    return reshaped(a, nx * qx, ny * qy, size(a, 5))
end

# The columns of each tile at its `nodes`, of size (nodes, devices, 2), as an array of size (nodes, px, py, levels)
function tile_columns(tiles, nodes, tiling, mesh)
    columns = Ops.gather(tiles, mesh_constant(nodes, tiling); offset_dims = [4], collapsed_slice_dims = [1, 3],
                         operand_batching_dims = [2, 4], start_indices_batching_dims = [2, 3], start_index_map = [1, 3],
                         index_vector_dim = 4, slice_sizes = [1, 1, 1, 1, size(tiles, 5)])
    return per_mesh_device(columns, mesh)
end

#####
##### The donor buffer
#####

"""
    DonorBuffer(columns)

The part of a Yin-Yang panel that the other panel is interpolated from. The `columns`, of size
`(nodes, devices, levels)`, are sharded over the devices, and each device holds every donor of its own receivers
in the order of `buffer_index`.
"""
struct DonorBuffer{C}
    columns :: C
end

# One buffer for each of the `donors`, filled from the corresponding one of the `panels`. An array sharded over the
# devices that give the donors is resharded over the devices that receive them, which is one all-to-all.
function fill_donor_buffers(panels, donors, mesh)
    P = size(first(donors).own, 2)
    lengths = [size(d.sent, 1) * size(panel, 3) for (panel, d) in zip(panels, donors)]
    first_rows = cumsum(lengths) .- lengths .+ 1
    panel_tiles = [tiles(panel, d.tiling, mesh) for (panel, d) in zip(panels, donors)]

    # The columns that every device sends, of size (slots, to, from, levels), join one array of size (·, to, from)
    packed = [packed_donors(tiles, d, P, mesh) for (tiles, d) in zip(panel_tiles, donors)]
    given = pinned(joined(packed, 1), mesh, (nothing, nothing, (:y, :x)))
    received = pinned(given, mesh, (nothing, (:y, :x), nothing))

    return [donor_buffer(tiles, d, received[row:row+n-1, :, :], P, mesh)
            for (tiles, d, row, n) in zip(panel_tiles, donors, first_rows, lengths)]
end

function packed_donors(tiles, donors, P, mesh)
    slots, K = size(donors.sent, 1), size(tiles, 5)
    columns = tile_columns(tiles, reshape(donors.sent, :, P, 2), donors.tiling, mesh)
    return reshaped(permutedims(reshaped(columns, slots, P, P, K), (1, 4, 2, 3)), slots * K, P, P)
end

function donor_buffer(tiles, donors, received, P, mesh)
    slots, K = size(donors.sent, 1), size(tiles, 5)
    own = tile_columns(tiles, donors.own, donors.tiling, mesh)
    sent = permutedims(reshaped(received, slots, K, P, P), (1, 4, 3, 2))
    columns = joined((reshaped(own, size(own, 1), P, K), reshaped(sent, slots * P, P, K)), 1)
    return DonorBuffer(per_device(columns, mesh))
end

# The donors of every receiver, as an array of size (receivers, S, S, devices, levels)
function stencil_donors((; columns)::DonorBuffer, receivers::PanelReceivers)
    N, S, _, P = size(receivers.stencil)
    K = size(columns, 3)
    donors = Ops.gather(columns, Ops.constant(reshape(receivers.stencil, :, P, 1)); offset_dims = [3],
                        collapsed_slice_dims = [1], operand_batching_dims = [2], start_indices_batching_dims = [2],
                        start_index_map = [1], index_vector_dim = 3, slice_sizes = [1, 1, K])
    return reshaped(donors, N, S, S, P, K)
end

#####
##### Interpolation, on each device from its own buffer
#####

function stencil_weights(table::PanelReceivers{S}) where S
    N, P = size(table.received)
    return Ops.constant(reshape(table.weights.x, N, S, 1, P, 1)), Ops.constant(reshape(table.weights.y, N, 1, S, P, 1))
end

# As `interpolate_donor`. The results have size (receivers, 1, 1, devices, levels).
function interpolated(donors, table)
    wx, wy = stencil_weights(table)
    rows = sum(donors .* wx; dims = 2)
    return sum(rows .* wy; dims = 3)
end

# As `interpolate_donor` on an immersed grid, where `wet` is 1 at wet donors and 0 elsewhere. Also returns whether
# each receiver has a wet donor of positive weight.
function interpolated(donors, wet, table::PanelReceivers{S}) where S
    FT = Reactant.unwrapped_eltype(donors)
    wx, wy = stencil_weights(table)
    weight = ifelse.(wet .> 0, max.(wx .* wy, zero(FT)), zero(FT))
    wet_value = sum(weight .* ifelse.(wet .> 0, donors, zero(FT)); dims = (2, 3))
    wet_weight = sum(weight; dims = (2, 3))
    all_wet = sum(wet; dims = (2, 3)) .== S^2
    coastal_value = wet_value ./ ifelse.(wet_weight .> 0, wet_weight, one(FT))
    return ifelse.(all_wet, interpolated(donors, table), coastal_value), wet_weight .> 0
end

# As `donor_bounds`, where `wet` is empty if every donor is wet
function donor_bounds(donors, wet)
    FT = Reactant.unwrapped_eltype(donors)
    lower = isempty(wet) ? donors : ifelse.(wet .> 0, donors, typemax(FT))
    upper = isempty(wet) ? donors : ifelse.(wet .> 0, donors, typemin(FT))
    return minimum(lower; dims = (2, 3)), maximum(upper; dims = (2, 3))
end

# Values of size (receivers, 1, 1, devices, levels) with size (receivers, px, py, levels)
function device_values(values, receivers, mesh)
    N, P = size(receivers.received)
    px, py = mesh_size(receivers.tiling)
    values = per_device(reshaped(values, N, P, size(values, 5)), mesh)
    return per_mesh_device(reshaped(values, N, px, py, size(values, 3)), mesh)
end

level_block(a, part, K) = a[ntuple(d -> :, ndims(a) - 1)..., (part - 1) * K + 1:part * K]

# Where a level has no wet donor, the value of the first level above that has one, and whether there is one
function first_wet_above(values, found)
    K = size(values, 4)
    values = [level_block(values, k, 1) for k in 1:K]
    found = [level_block(found, k, 1) for k in 1:K]
    for k in K-1:-1:1
        values[k] = ifelse.(found[k], values[k], values[k + 1])
        found[k] = found[k] .| found[k + 1]
    end
    return joined(values, 4), joined(found, 4)
end

# The receivers of a panel in each of its `tiles`, of size (receivers, px, py, levels)
receiver_columns(tiles, receivers, mesh) = tile_columns(tiles, receivers.receivers, receivers.tiling, mesh)

# The panel `c` with `values` at its `receivers` where `write`
function filled(c, values, write, receivers, mesh)
    tiling = receivers.tiling
    c_tiles = tiles(c, tiling, mesh)
    values = ifelse.(write, values, receiver_columns(c_tiles, receivers, mesh))
    c_tiles = Ops.scatter((_, value) -> value, [c_tiles], mesh_constant(receivers.receivers, tiling), [plain(values)];
                          update_window_dims = [4], inserted_window_dims = [1, 3], input_batching_dims = [2, 4],
                          scatter_indices_batching_dims = [2, 3], scatter_dims_to_operand_dims = [1, 3],
                          index_vector_dim = 4, unique_indices = true)[1]
    return panel(c_tiles, tiling, mesh)
end

#####
##### Fields. The buffers of both panels are filled together.
#####

parent_levels(data, ks) = ks .- (first(axes(data, 3)) - 1)

function panel_levels(field, r, ks)
    data = getregion(field.data, r)
    return parent(data)[:, :, parent_levels(data, ks)]
end

function set_panel_levels!(field, r, ks, values)
    data = getregion(field.data, r)
    parent(data)[:, :, parent_levels(data, ks)] = values
    return nothing
end

@kernel function _mark_wet_nodes!(wet, grid, loc)
    i, j, k = @index(Global, NTuple)
    @inbounds wet[i, j, k] = !immersed_scalar_donor(i, j, k, grid, loc...)
end

@inline immersed_periphery(i, j, k, grid, ℓx, ℓy, ℓz) = immersed_peripheral_node(i, j, k, grid, ℓx, ℓy, ℓz)
@inline immersed_periphery(i, j, k, grid, ℓx, ℓy, ::Nothing) =
    column_immersed(immersed_peripheral_node, i, j, grid, ℓx, ℓy)

@kernel function _mark_immersed_periphery!(immersed, grid, loc)
    i, j, k = @index(Global, NTuple)
    @inbounds immersed[i, j, k] = immersed_periphery(i, j, k, grid, loc...)
end

# The levels `ks` of panel `r` of an array like the data of `field`, which is 1 where `kernel!` marks the nodes of
# the horizontal indices `is` and `js`, and 0 elsewhere
function marked_panel(kernel!, field, r, ks, is, js)
    grid = getregion(field.grid, r)
    loc = instantiated_location(field)
    data = getregion(field.data, r)
    marks = offset_data(similar(parent(data)), grid, loc, getregion(field.indices, r))
    parameters = KernelParameters((length(is), length(js), length(ks)), (first(is) - 1, first(js) - 1, first(ks) - 1))
    launch!(architecture(grid), grid, parameters, kernel!, marks, grid, loc)
    return parent(marks)[:, :, parent_levels(data, ks)]
end

# The wet interior nodes of each panel, or nothing at all on a grid whose nodes are all wet
wet_nodes(field, grid, ks) = ()

function wet_nodes(field, grid::ImmersedBoundaryGrid, ks)
    Nx, Ny, _ = size(getregion(grid, 1))
    return ntuple(r -> marked_panel(_mark_wet_nodes!, field, r, ks, 1:Nx, 1:Ny), 2)
end

# As `maskable_receiver_index`: the outermost lower halo face has no stored cell mask on its lower side
maskable_indices(indices, ℓ) = first(indices):last(indices)
maskable_indices(indices, ::Face) = first(indices) + 1:last(indices)

# `values` with zeros at the immersed receivers of panel `r` of the vector component `field`,
# as `immersed_vector_receiver`
zero_immersed_receivers(values, field, grid, r, ks, receivers, mesh) = values

function zero_immersed_receivers(values, field, grid::ImmersedBoundaryGrid, r, ks, receivers, mesh)
    data = getregion(field.data, r)
    ℓx, ℓy = horizontal_location(field)
    is, js = maskable_indices(axes(data, 1), ℓx), maskable_indices(axes(data, 2), ℓy)
    immersed = marked_panel(_mark_immersed_periphery!, field, r, ks, is, js)
    immersed = receiver_columns(tiles(immersed, receivers.tiling, mesh), receivers, mesh)
    return ifelse.(immersed .> 0, zero(eltype(grid)), values)
end

# Outside compiled code, the exchange is compiled where it is called, as kernels are
macro compiled(call)
    return esc(:(Reactant.within_compile() ? $call : Reactant.@jit compile_options = reactant_compile_options() $call))
end

function Oceananigans.MultiRegion.interpolate_from_other_panel!(field, interpolation::ShardedInterpolation, levels, kernel!)
    @compiled exchange_scalar!(field, interpolation, levels, kernel!)
    return nothing
end

function Oceananigans.MultiRegion.interpolate_from_other_panel!(fields::Tuple, interpolation::ShardedInterpolation, levels)
    @compiled exchange_vector!(fields, interpolation, levels)
    return nothing
end

# As `kernel!` over the receivers of both panels. The immersed receivers of `_interpolate_unowned_scalar!` keep their
# value, and the others take the value of the first level above that has a wet donor, if there is one.
function exchange_scalar!(field, interpolation, field_levels, kernel!)
    grid = field.grid
    loc = instantiated_location(field)
    table = interpolation_table(interpolation, loc[1], loc[2])
    isempty(table) && return nothing

    mesh = device_mesh(architecture(grid))
    ks = field_levels(getregion(field.data, 1), field)
    K = length(ks)
    panels = ntuple(r -> panel_levels(field, r, ks), 2)
    wet = wet_nodes(field, grid, ks)

    # Each panel is filled from the levels of the other, and from its wet nodes on an immersed grid
    given = ntuple(r -> isempty(wet) ? panels[3 - r] : joined((panels[3 - r], wet[3 - r]), 3), 2)
    buffers = fill_donor_buffers(given, map(receivers -> receivers.donors, table.panels), mesh)

    for r in 1:2
        receivers = table.panels[r]
        donors = stencil_donors(buffers[r], receivers)
        panel_donors = level_block(donors, 1, K)
        wet_donors = isempty(wet) ? () : level_block(donors, 2, K)
        write = received = mesh_constant(receivers.received, receivers.tiling)

        if kernel! === _bound_yin_yang_scalar!
            lower, upper = map(a -> device_values(a, receivers, mesh), donor_bounds(panel_donors, wet_donors))
            values = receiver_columns(tiles(panels[r], receivers.tiling, mesh), receivers, mesh)
            values = min.(max.(values, lower), upper)
            write = received .& (lower .<= upper)
        elseif isempty(wet)
            values = device_values(interpolated(panel_donors, receivers), receivers, mesh)
        else
            values, found = interpolated(panel_donors, wet_donors, receivers)
            values, found = device_values(values, receivers, mesh), device_values(found, receivers, mesh)
            if kernel! === _interpolate_unowned_scalar!
                loc[3] isa Center && ((values, found) = first_wet_above(values, found))
                wet_receivers = receiver_columns(tiles(wet[r], receivers.tiling, mesh), receivers, mesh) .> 0
                write = received .& found .& wet_receivers
            end
        end

        set_panel_levels!(field, r, ks, filled(panels[r], values, write, receivers, mesh))
    end

    return nothing
end

# As `_interpolate_yin_yang_vector_component!`
function exchange_vector!((u, v), interpolation, field_levels)
    grid = u.grid
    ℓu, ℓv = horizontal_location(u), horizontal_location(v)
    uu, uv, vu, vv = tables = map(((ℓ, ℓ′),) -> interpolation_table(interpolation, ℓ..., ℓ′...),
                                  ((ℓu, ℓu), (ℓu, ℓv), (ℓv, ℓu), (ℓv, ℓv)))
    isempty(uu) && isempty(vv) && return nothing

    mesh = device_mesh(architecture(grid))
    ks = field_levels(getregion(u.data, 1), u)
    u_panels, v_panels = map(field -> ntuple(r -> panel_levels(field, r, ks), 2), (u, v))

    # Panel `r` is filled from the other panel: each component at the nodes of both components
    receivers = [table.panels[r] for table in tables, r in 1:2]
    given = [(u_panels, v_panels, u_panels, v_panels)[n][3 - r] for n in 1:4, r in 1:2]
    buffers = fill_donor_buffers(vec(given), [receivers.donors for receivers in vec(receivers)], mesh)
    values = [device_values(interpolated(stencil_donors(buffer, panel), panel), panel, mesh) for (buffer, panel) in zip(buffers, receivers)]
    values = reshape(values, 4, 2)

    for r in 1:2
        u_at_u, v_at_u, u_at_v, v_at_v = values[:, r]
        u_receivers, v_receivers = receivers[1, r], receivers[3, r]

        cosψ, sinψ = map(a -> mesh_constant(a, u_receivers.tiling), u_receivers.rotation)
        rotated_u = u_at_u .* cosψ .- v_at_u .* sinψ
        cosψ, sinψ = map(a -> mesh_constant(a, v_receivers.tiling), v_receivers.rotation)
        rotated_v = u_at_v .* sinψ .+ v_at_v .* cosψ

        for (field, panels, values, receivers) in ((u, u_panels, rotated_u, u_receivers), (v, v_panels, rotated_v, v_receivers))
            values = zero_immersed_receivers(values, field, grid, r, ks, receivers, mesh)
            received = mesh_constant(receivers.received, receivers.tiling)
            set_panel_levels!(field, r, ks, filled(panels[r], values, received, receivers, mesh))
        end
    end

    return nothing
end
