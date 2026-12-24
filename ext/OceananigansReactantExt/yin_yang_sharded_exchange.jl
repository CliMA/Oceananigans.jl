#####
##### The exchange between the panels of a sharded Yin-Yang grid, in two steps:
#####
##### 1. `DonorBuffers` give each device the nodes of each panel that it interpolates the other panel from, for all
#####    the fields of the exchange. A device reads the nodes of its own tile itself, and the others are sent to it.
#####    This is the only communication, one all-to-all.
##### 2. Each device interpolates its receivers from its own buffers: any number of fills of unowned nodes, of halos
#####    and of bounds.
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
##### The donors of the receivers of each device
#####

# The columns of each of the `panels` at the corresponding `donors`, of size (nodes, devices, levels), in the order of
# `buffer_index` on each device. An array sharded over the devices that give the donors is resharded over the devices
# that receive them, which is one all-to-all.
function donor_columns(panels, donors, mesh)
    P = size(first(donors).own, 2)
    lengths = [size(d.sent, 1) * size(panel, 3) for (panel, d) in zip(panels, donors)]
    first_rows = cumsum(lengths) .- lengths .+ 1
    panel_tiles = [tiles(panel, d.tiling, mesh) for (panel, d) in zip(panels, donors)]

    # The columns that every device sends, of size (slots, to, from, levels), join one array of size (·, to, from)
    packed = [packed_donors(tiles, d, P, mesh) for (tiles, d) in zip(panel_tiles, donors)]
    given = pinned(joined(packed, 1), mesh, (nothing, nothing, (:y, :x)))
    received = pinned(given, mesh, (nothing, (:y, :x), nothing))

    return [received_columns(tiles, d, received[row:row+n-1, :, :], P, mesh)
            for (tiles, d, row, n) in zip(panel_tiles, donors, first_rows, lengths)]
end

function packed_donors(tiles, donors, P, mesh)
    slots, K = size(donors.sent, 1), size(tiles, 5)
    columns = tile_columns(tiles, reshape(donors.sent, :, P, 2), donors.tiling, mesh)
    return reshaped(permutedims(reshaped(columns, slots, P, P, K), (1, 4, 2, 3)), slots * K, P, P)
end

function received_columns(tiles, donors, received, P, mesh)
    slots, K = size(donors.sent, 1), size(tiles, 5)
    own = tile_columns(tiles, donors.own, donors.tiling, mesh)
    sent = permutedims(reshaped(received, slots, K, P, P), (1, 4, 3, 2))
    columns = joined((reshaped(own, size(own, 1), P, K), reshaped(sent, slots * P, P, K)), 1)
    return per_device(columns, mesh)
end

# The donors of every receiver among the `columns`, as an array of size (receivers, S, S, devices, levels)
function stencil_donors(columns, receivers::PanelReceivers)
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
    N, P, _ = size(table.receivers)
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
    N, P, _ = size(receivers.receivers)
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
##### Fields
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

# The wet interior nodes of panel `r` at the levels `ks` of the scalar `field`
function wet_panel(field, r, ks)
    Nx, Ny, _ = size(getregion(field.grid, 1))
    return marked_panel(_mark_wet_nodes!, field, r, ks, 1:Nx, 1:Ny)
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

#####
##### An exchange is a tuple of operations `(fields, interpolation, levels, kernel!)`, each as a call of
##### `interpolate_from_other_panel!`, that read the same donors: none of them writes a donor of another. The
##### donors of all their fields move together.
#####

"""
    DonorBuffers(columns, levels, channels, wet, wet_channels)

The parts of the two panels of some fields that the other panel is interpolated from. `columns[r]`, of size
`(nodes, devices, channels)`, is sharded over the devices, and each device holds in it every donor of its receivers
in panel `r`, in the order of `buffer_index`. The parent levels `levels[field]` of a field are the channels after
`channels[field]`. On an immersed grid `wet[field]` is 1 at the wet nodes of each panel of a scalar field and 0
elsewhere, at the same levels, and its donors are the channels after `wet_channels[field]`.
"""
struct DonorBuffers{C}
    columns :: C
    levels :: IdDict{Any, UnitRange{Int}}
    channels :: IdDict{Any, Int}
    wet :: IdDict{Any, Any}
    wet_channels :: IdDict{Any, Int}
end

# The parent levels of each field that the `operations` read: the range that spans those of all its operations
function exchanged_levels(operations)
    levels = IdDict{Any, UnitRange{Int}}()
    for (fields, _, field_levels, _) in operations, field in seam_fields(fields)
        data = getregion(field.data, 1)
        ks = parent_levels(data, field_levels(data, field))
        previous = get(levels, field, ks)
        levels[field] = min(first(ks), first(previous)):max(last(ks), last(previous))
    end
    return levels
end

function DonorBuffers(operations, grid)
    mesh = device_mesh(architecture(grid))
    levels = exchanged_levels(operations)
    channels, wet, wet_channels = IdDict{Any, Int}(), IdDict{Any, Any}(), IdDict{Any, Int}()
    given = ([], []) # the arrays that each panel gives, whose levels are the channels
    K = 0

    for (fields, _, _, _) in operations, field in seam_fields(fields)
        ks = levels[field] .+ (first(axes(getregion(field.data, 1), 3)) - 1)

        if !haskey(channels, field)
            channels[field] = K
            for r in 1:2
                push!(given[r], panel_levels(field, r, ks))
            end
            K += length(ks)
        end

        # Scalars are interpolated from their wet donors
        if grid isa ImmersedBoundaryGrid && fields === field && !haskey(wet, field)
            wet[field] = ntuple(r -> wet_panel(field, r, ks), 2)
            wet_channels[field] = K
            for r in 1:2
                push!(given[r], wet[field][r])
            end
            K += length(ks)
        end
    end

    # Panel `r` is filled from the other panel. Every table of a grid reads the same donors.
    interpolation = operations[1][2]
    donors = [interpolation.center_center.panels[r].donors for r in 1:2]
    columns = donor_columns([joined(given[3 - r], 3) for r in 1:2], donors, mesh)
    return DonorBuffers(columns, levels, channels, wet, wet_channels)
end

# The parent levels `levels` of the channels after `first_channel` of the donors of panel `r`
buffered_levels(buffers, r, first_channel, field, levels) =
    buffers.columns[r][:, :, first_channel .+ levels .- (first(buffers.levels[field]) - 1)]

# The levels of `field`, and of its wet nodes, as `buffered_levels`
buffered_field(buffers, r, field, levels) = buffered_levels(buffers, r, buffers.channels[field], field, levels)
buffered_wet_nodes(buffers, r, field, levels) = buffered_levels(buffers, r, buffers.wet_channels[field], field, levels)

function exchange!(operations, grid)
    buffers = DonorBuffers(operations, grid)
    foreach(operation -> receive!(operation..., buffers), operations)
    return nothing
end

# Outside compiled code, the exchange is compiled where it is called, as kernels are
macro compiled(call)
    return esc(:(Reactant.within_compile() ? $call : Reactant.@jit compile_options = reactant_compile_options() $call))
end

function Oceananigans.MultiRegion.interpolate_from_other_panel!(field, interpolation::ShardedInterpolation, levels, kernel!)
    @compiled exchange!(((field, interpolation, levels, kernel!),), field.grid)
    return nothing
end

function Oceananigans.MultiRegion.interpolate_from_other_panel!(fields::Tuple, interpolation::ShardedInterpolation, levels)
    @compiled exchange!(((fields, interpolation, levels, nothing),), first(fields).grid)
    return nothing
end

# As `kernel!` over the receivers of both panels. The immersed receivers of `_interpolate_unowned_scalar!` keep their
# value, and the others take the value of the first level above that has a wet donor, if there is one.
function receive!(field, interpolation, field_levels, kernel!, buffers)
    grid = field.grid
    loc = instantiated_location(field)
    table = interpolation_table(interpolation, loc[1], loc[2])
    isempty(table) && return nothing

    mesh = device_mesh(architecture(grid))
    data = getregion(field.data, 1)
    ks = field_levels(data, field)
    levels = parent_levels(data, ks)
    immersed = haskey(buffers.wet, field)

    for r in 1:2
        receivers = table.panels[r]
        panel = panel_levels(field, r, ks)
        donors = stencil_donors(buffered_field(buffers, r, field, levels), receivers)
        wet_donors = immersed ? stencil_donors(buffered_wet_nodes(buffers, r, field, levels), receivers) : ()
        write = received = receivers.received

        if kernel! === _bound_yin_yang_scalar!
            lower, upper = map(a -> device_values(a, receivers, mesh), donor_bounds(donors, wet_donors))
            values = receiver_columns(tiles(panel, receivers.tiling, mesh), receivers, mesh)
            values = min.(max.(values, lower), upper)
            write = received .& (lower .<= upper)
        elseif !immersed
            values = device_values(interpolated(donors, receivers), receivers, mesh)
        else
            values, found = interpolated(donors, wet_donors, receivers)
            values, found = device_values(values, receivers, mesh), device_values(found, receivers, mesh)
            if kernel! === _interpolate_unowned_scalar!
                loc[3] isa Center && ((values, found) = first_wet_above(values, found))
                wet = buffers.wet[field][r][:, :, levels .- (first(buffers.levels[field]) - 1)]
                wet_receivers = receiver_columns(tiles(wet, receivers.tiling, mesh), receivers, mesh) .> 0
                write = received .& found .& wet_receivers
            end
        end

        set_panel_levels!(field, r, ks, filled(panel, values, write, receivers, mesh))
    end

    return nothing
end

# As `_interpolate_yin_yang_vector_component!`
function receive!((u, v)::Tuple, interpolation, field_levels, ::Nothing, buffers)
    grid = u.grid
    ℓu, ℓv = horizontal_location(u), horizontal_location(v)
    uu, uv, vu, vv = map(((ℓ, ℓ′),) -> interpolation_table(interpolation, ℓ..., ℓ′...), ((ℓu, ℓu), (ℓu, ℓv), (ℓv, ℓu), (ℓv, ℓv)))
    isempty(uu) && isempty(vv) && return nothing

    mesh = device_mesh(architecture(grid))
    data = getregion(u.data, 1)
    ks = field_levels(data, u)
    levels = parent_levels(data, ks)

    for r in 1:2
        u_donors, v_donors = buffered_field(buffers, r, u, levels), buffered_field(buffers, r, v, levels)
        at(donors, table) = device_values(interpolated(stencil_donors(donors, table.panels[r]), table.panels[r]), table.panels[r], mesh)
        u_at_u, v_at_u, u_at_v, v_at_v = at(u_donors, uu), at(v_donors, uv), at(u_donors, vu), at(v_donors, vv)

        u_receivers, v_receivers = uu.panels[r], vu.panels[r]
        cosψ, sinψ = map(a -> mesh_constant(a, u_receivers.tiling), u_receivers.rotation)
        rotated_u = u_at_u .* cosψ .- v_at_u .* sinψ
        cosψ, sinψ = map(a -> mesh_constant(a, v_receivers.tiling), v_receivers.rotation)
        rotated_v = u_at_v .* sinψ .+ v_at_v .* cosψ

        for (field, values, receivers) in ((u, rotated_u, u_receivers), (v, rotated_v, v_receivers))
            values = zero_immersed_receivers(values, field, grid, r, ks, receivers, mesh)
            set_panel_levels!(field, r, ks, filled(panel_levels(field, r, ks), values, receivers.received, receivers, mesh))
        end
    end

    return nothing
end

#####
##### Several fields that are ready together
#####

operation(field, interpolation, levels, kernel!) = (field, interpolation, levels, kernel!)
operation(fields::Tuple, interpolation, levels, kernel!) = (fields, interpolation, levels, nothing)

function Oceananigans.MultiRegion.fill_grid_seams!(grid::ShardedYinYangGrid, fields, args, unowned_nodes, bounded)
    @compiled fill_sharded_seams!(grid, fields, args, unowned_nodes, bounded)
    return nothing
end

# As the fills of every entry one after the other, which read only the donors of their own fields: no donor of an
# unowned node or of a halo node is itself filled, so one copy of the donors serves all the fills
function fill_sharded_seams!(grid, fields, args, unowned_nodes, bounded)
    fill_vertical_halos!(entries) =
        foreach(entry -> foreach(field -> fill_yin_yang_vertical_halos!(field, args...), seam_fields(entry)), entries)
    with_seams(entries) = filter(entry -> seam_halos(first(seam_fields(entry))), entries)

    # As `fill_halo_regions!`, which leaves fields without boundary conditions alone
    filled = filter(entry -> !without_boundary_conditions(first(seam_fields(entry)).boundary_conditions), fields)
    fill_vertical_halos!(filled)

    halo, unowned = yin_yang_interpolation(grid), unowned_node_interpolation(grid)
    unowned_fills = unowned_nodes ? map(entry -> operation(entry, unowned, interior_levels, _interpolate_unowned_scalar!), with_seams(fields)) : ()
    halo_fills = map(entry -> operation(entry, halo, all_levels, _interpolate_yin_yang_scalar!), with_seams(filled))
    bounds = map(field -> operation(field, halo, all_levels, _bound_yin_yang_scalar!), with_seams(bounded))
    operations = (unowned_fills..., halo_fills..., bounds...)
    isempty(operations) && return nothing

    buffers = DonorBuffers(operations, grid)
    foreach(operation -> receive!(operation..., buffers), unowned_fills)

    # The vertical halos of the columns that the unowned fill changed
    isempty(unowned_fills) || fill_vertical_halos!(filled)

    foreach(operation -> receive!(operation..., buffers), halo_fills)
    foreach(operation -> receive!(operation..., buffers), bounds)
    return nothing
end
