#####
##### The exchange between the panels of a sharded Yin-Yang grid, in two steps:
#####
##### 1. `fill_donor_buffers` moves the nodes of each panel that the other is interpolated from into a `DonorBuffer`.
#####    This is the only communication, one all-to-all for all the buffers filled together.
##### 2. Each device interpolates its receivers from its own part of the buffer.
#####
##### Arrays are viewed as one tile or one buffer per device, with gathers and scatters batched over the devices, so
##### that the work is local to each device.
#####

const ShardedInterpolation = YinYangInterpolation{<:ShardedInterpolationTable}

plain(a) = TracedUtils.materialize_traced_array(a)
reshaped(a, dims...) = Ops.reshape(plain(a), collect(Int, dims))
joined(arrays, dim) = Ops.concatenate([plain(a) for a in arrays], dim)
pinned(a, mesh, spec) = Ops.sharding_constraint(plain(a), Sharding.NamedSharding(mesh, spec))

# Arrays of size (·, devices, levels) and (·, px, py, levels), with one slab per device
per_device(a, mesh) = pinned(a, mesh, (nothing, (:y, :x), nothing))
per_tile(a, mesh) = pinned(a, mesh, (nothing, :x, :y, nothing))

# An array of size (·, devices, ·) as a constant of size (·, px, py, ·)
tile_constant(a, table) = ((_, px, _, py) = table.tiling; Ops.constant(reshape(a, size(a, 1), px, py, :)))

# A panel of size (Mx, My, levels) as tiles, of size (nx, px, ny, py, levels)
function tiles(a, table, mesh)
    nx, px, ny, py = table.tiling
    return pinned(reshaped(a, nx, px, ny, py, size(a, 3)), mesh, (nothing, :x, nothing, :y, nothing))
end

# The columns of each tile at its `nodes`, of size (nodes, devices, 2), as an array of size (nodes, px, py, levels)
function tile_columns(tiles, nodes, table, mesh)
    columns = Ops.gather(tiles, tile_constant(nodes, table); offset_dims = [4], collapsed_slice_dims = [1, 3],
                         operand_batching_dims = [2, 4], start_indices_batching_dims = [2, 3], start_index_map = [1, 3],
                         index_vector_dim = 4, slice_sizes = [1, 1, 1, 1, size(tiles, 5)])
    return per_tile(columns, mesh)
end

#####
##### The donor buffer
#####

"""
    DonorBuffer(table, columns)

The part of a Yin-Yang panel that the other panel is interpolated from with the `ShardedInterpolationTable`
`table`. The `columns`, of size `(slots, devices, levels)`, are sharded over the devices, and each device holds
every donor of its own receivers.
"""
struct DonorBuffer{T, C}
    table :: T
    columns :: C
end

# The donors in `panel` that each device gives to every device, of size (slots, to, from, levels)
function packed_donors(panel, table, mesh)
    slots, P, _, _ = size(table.donor_nodes)
    columns = tile_columns(tiles(panel, table, mesh), reshape(table.donor_nodes, :, P, 2), table, mesh)
    return reshaped(columns, slots, P, P, size(panel, 3))
end

# One buffer for each of the `tables`, filled from the corresponding one of the `panels`. An array sharded over the
# devices that give the donors is resharded over the devices that receive them, which is one all-to-all.
function fill_donor_buffers(panels, tables, mesh)
    packed = joined(map((panel, table) -> packed_donors(panel, table, mesh), panels, tables), 1)
    given = pinned(packed, mesh, (nothing, nothing, (:y, :x), nothing))
    received = pinned(given, mesh, (nothing, (:y, :x), nothing, nothing))

    last_slots = cumsum(map(table -> size(table.donor_nodes, 1), tables))
    return map(tables, last_slots) do table, last_slot
        slots, P, _, _ = size(table.donor_nodes)
        columns = permutedims(received[last_slot-slots+1:last_slot, :, :, :], (1, 3, 2, 4))
        DonorBuffer(table, per_device(reshaped(columns, slots * P, P, size(columns, 4)), mesh))
    end
end

# The donors of every receiver, as an array of size (receivers, S, S, devices, levels)
function stencil_donors((; table, columns)::DonorBuffer)
    N, S, _, P = size(table.stencil)
    K = size(columns, 3)
    donors = Ops.gather(columns, Ops.constant(reshape(table.stencil, :, P, 1)); offset_dims = [3],
                        collapsed_slice_dims = [1], operand_batching_dims = [2], start_indices_batching_dims = [2],
                        start_index_map = [1], index_vector_dim = 3, slice_sizes = [1, 1, K])
    return reshaped(donors, N, S, S, P, K)
end

#####
##### Interpolation, on each device from its own buffer
#####

function stencil_weights(table::ShardedInterpolationTable{S}) where S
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
function interpolated(donors, wet, table::ShardedInterpolationTable{S}) where S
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
function tile_values(values, table, mesh)
    N, P = size(table.received)
    _, px, _, py = table.tiling
    values = per_device(reshaped(values, N, P, size(values, 5)), mesh)
    return per_tile(reshaped(values, N, px, py, size(values, 3)), mesh)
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

# The panel `c` with `values` at the receivers of `table` where `write`
function filled(c, values, write, table, mesh)
    nx, px, ny, py = table.tiling
    c_tiles = tiles(c, table, mesh)
    values = ifelse.(write, values, tile_columns(c_tiles, table.receivers, table, mesh))
    c_tiles = Ops.scatter((_, value) -> value, [c_tiles], tile_constant(table.receivers, table), [plain(values)];
                          update_window_dims = [4], inserted_window_dims = [1, 3], input_batching_dims = [2, 4],
                          scatter_indices_batching_dims = [2, 3], scatter_dims_to_operand_dims = [1, 3],
                          index_vector_dim = 4, unique_indices = true)[1]
    return reshaped(pinned(c_tiles, mesh, (nothing, :x, nothing, :y, nothing)), nx * px, ny * py, size(c, 3))
end

#####
##### Fields. Both panels travel in one buffer, Yin's levels then Yang's.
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
zero_immersed_receivers(values, field, grid, r, ks, table, mesh) = values

function zero_immersed_receivers(values, field, grid::ImmersedBoundaryGrid, r, ks, table, mesh)
    data = getregion(field.data, r)
    ℓx, ℓy = horizontal_location(field)
    is, js = maskable_indices(axes(data, 1), ℓx), maskable_indices(axes(data, 2), ℓy)
    immersed = marked_panel(_mark_immersed_periphery!, field, r, ks, is, js)
    immersed = tile_columns(tiles(immersed, table, mesh), table.receivers, table, mesh)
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

    mesh = architecture(grid).connectivity
    ks = field_levels(getregion(field.data, 1), field)
    K = length(ks)
    panels = ntuple(r -> panel_levels(field, r, ks), 2)
    wet = wet_nodes(field, grid, ks)

    buffer, = fill_donor_buffers((joined((panels..., wet...), 3),), (table,), mesh)
    donors = stencil_donors(buffer)
    received = tile_constant(table.received, table)

    for r in 1:2
        panel_donors = level_block(donors, 3 - r, K)
        wet_donors = isempty(wet) ? () : level_block(donors, 5 - r, K)
        write = received

        if kernel! === _bound_yin_yang_scalar!
            lower, upper = map(a -> tile_values(a, table, mesh), donor_bounds(panel_donors, wet_donors))
            values = tile_columns(tiles(panels[r], table, mesh), table.receivers, table, mesh)
            values = min.(max.(values, lower), upper)
            write = received .& (lower .<= upper)
        elseif isempty(wet)
            values = tile_values(interpolated(panel_donors, table), table, mesh)
        else
            values, found = interpolated(panel_donors, wet_donors, table)
            values, found = tile_values(values, table, mesh), tile_values(found, table, mesh)
            if kernel! === _interpolate_unowned_scalar!
                loc[3] isa Center && ((values, found) = first_wet_above(values, found))
                wet_receivers = tile_columns(tiles(wet[r], table, mesh), table.receivers, table, mesh) .> 0
                write = received .& found .& wet_receivers
            end
        end

        set_panel_levels!(field, r, ks, filled(panels[r], values, write, table, mesh))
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

    mesh = architecture(grid).connectivity
    ks = field_levels(getregion(u.data, 1), u)
    K = length(ks)
    u_panels, v_panels = map(field -> ntuple(r -> panel_levels(field, r, ks), 2), (u, v))
    u_donors, v_donors = joined(u_panels, 3), joined(v_panels, 3)

    buffers = fill_donor_buffers((u_donors, v_donors, u_donors, v_donors), tables, mesh)
    u_at_u, v_at_u, u_at_v, v_at_v =
        map(buffer -> tile_values(interpolated(stencil_donors(buffer), buffer.table), buffer.table, mesh), buffers)

    cosψ, sinψ = map(a -> tile_constant(a, uu), uu.rotation)
    rotated_u = u_at_u .* cosψ .- v_at_u .* sinψ
    cosψ, sinψ = map(a -> tile_constant(a, vu), vu.rotation)
    rotated_v = u_at_v .* sinψ .+ v_at_v .* cosψ

    for (field, panels, values, table) in ((u, u_panels, rotated_u, uu), (v, v_panels, rotated_v, vu)), r in 1:2
        panel_values = zero_immersed_receivers(level_block(values, 3 - r, K), field, grid, r, ks, table, mesh)
        new_panel = filled(panels[r], panel_values, tile_constant(table.received, table), table, mesh)
        set_panel_levels!(field, r, ks, new_panel)
    end

    return nothing
end
