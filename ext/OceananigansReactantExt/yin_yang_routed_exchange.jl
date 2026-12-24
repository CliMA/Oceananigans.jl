#####
##### The exchange between the panels of a sharded Yin-Yang grid along `YinYangRoute`s. Arrays are viewed as one
##### tile or one buffer per device, with gathers and scatters batched over the devices, so that the work is local
##### to each device. Only `move` communicates.
#####

const RoutedInterpolation = YinYangInterpolation{<:YinYangRoute}

plain(a) = TracedUtils.materialize_traced_array(a)
reshaped(a, dims...) = Ops.reshape(plain(a), collect(Int, dims))
joined(arrays, dim) = Ops.concatenate([plain(a) for a in arrays], dim)
pinned(a, mesh, spec) = Ops.sharding_constraint(plain(a), Sharding.NamedSharding(mesh, spec))

# Arrays of size (·, devices, levels) and (·, px, py, levels), with one slab per device
per_device(a, mesh) = pinned(a, mesh, (nothing, (:y, :x), nothing))
per_tile(a, mesh) = pinned(a, mesh, (nothing, :x, :y, nothing))

# A table of size (·, devices, ·) with size (·, px, py, ·)
tile_table(a, route) = ((_, px, _, py) = route.tiling; Ops.constant(reshape(a, size(a, 1), px, py, :)))

# A panel of size (Mx, My, levels) as tiles, of size (nx, px, ny, py, levels)
function tiles(a, route, mesh)
    nx, px, ny, py = route.tiling
    return pinned(reshaped(a, nx, px, ny, py, size(a, 3)), mesh, (nothing, :x, nothing, :y, nothing))
end

# The columns of each tile at its `nodes`, of size (nodes, devices, 2), as an array of size (nodes, px, py, levels)
function tile_columns(tiles, nodes, route, mesh)
    columns = Ops.gather(tiles, tile_table(nodes, route); offset_dims = [4], collapsed_slice_dims = [1, 3],
                         operand_batching_dims = [2, 4], start_indices_batching_dims = [2, 3], start_index_map = [1, 3],
                         index_vector_dim = 4, slice_sizes = [1, 1, 1, 1, size(tiles, 5)])
    return per_tile(columns, mesh)
end

# The columns of each buffer at its `slots`, of size (slots, devices, 1), as an array of size (slots, devices, levels)
buffer_columns(buffer, slots) =
    Ops.gather(buffer, Ops.constant(slots); offset_dims = [3], collapsed_slice_dims = [1], operand_batching_dims = [2],
               start_indices_batching_dims = [2], start_index_map = [1], index_vector_dim = 3,
               slice_sizes = [1, 1, size(buffer, 3)])

# One message per device: every device receives the buffer of the device `shift` before it
move(buffer, shift, mesh) = per_device(Ops.rotate(plain(buffer), size(buffer, 2) - shift; dimension = 2), mesh)

# The donors of every receiver of `route` in the panels `x`, as an array of size (receivers, S, S, devices, levels)
function donors(x, route::YinYangRoute{S}, mesh) where S
    N, P = size(route.received)
    K = size(x, 3)
    columns = tile_columns(tiles(x, route, mesh), route.pack, route, mesh)
    buffer = per_device(reshaped(columns, size(route.pack, 1), P, K), mesh)

    for (shift, slots) in zip(route.shifts, route.sends)
        sent = per_device(buffer_columns(buffer, slots), mesh)
        buffer = per_device(joined((buffer, move(sent, shift, mesh)), 1), mesh)
    end

    return reshaped(buffer_columns(buffer, reshape(route.stencil, :, P, 1)), N, S, S, P, K)
end

function stencil_weights(route::YinYangRoute{S}) where S
    N, P = size(route.received)
    return Ops.constant(reshape(route.weights.x, N, S, 1, P, 1)), Ops.constant(reshape(route.weights.y, N, 1, S, P, 1))
end

# As `interpolate_donor`. The results have size (receivers, 1, 1, devices, levels).
function interpolated(donors, route)
    wx, wy = stencil_weights(route)
    rows = sum(donors .* wx; dims = 2)
    return sum(rows .* wy; dims = 3)
end

# As `interpolate_donor` on an immersed grid, where `wet` is 1 at wet donors and 0 elsewhere. Also returns whether
# each receiver has a wet donor of positive weight.
function interpolated(donors, wet, route::YinYangRoute{S}) where S
    FT = Reactant.unwrapped_eltype(donors)
    wx, wy = stencil_weights(route)
    weight = ifelse.(wet .> 0, max.(wx .* wy, zero(FT)), zero(FT))
    wet_value = sum(weight .* ifelse.(wet .> 0, donors, zero(FT)); dims = (2, 3))
    wet_weight = sum(weight; dims = (2, 3))
    all_wet = sum(wet; dims = (2, 3)) .== S^2
    coastal_value = wet_value ./ ifelse.(wet_weight .> 0, wet_weight, one(FT))
    return ifelse.(all_wet, interpolated(donors, route), coastal_value), wet_weight .> 0
end

# Values of size (receivers, 1, 1, devices, levels) with size (receivers, px, py, levels)
function tile_values(values, route, mesh)
    N, P = size(route.received)
    _, px, _, py = route.tiling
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

# The panel `c` with `values` at the receivers of `route` where `write`
function filled(c, values, write, route, mesh)
    nx, px, ny, py = route.tiling
    c_tiles = tiles(c, route, mesh)
    values = ifelse.(write, values, tile_columns(c_tiles, route.receivers, route, mesh))
    c_tiles = Ops.scatter((_, value) -> value, [c_tiles], tile_table(route.receivers, route), [plain(values)];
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

# The wet interior nodes of each panel, or `nothing` where every node is wet
wet_nodes(field, grid, ks) = nothing

function wet_nodes(field, grid::ImmersedBoundaryGrid, ks)
    Nx, Ny, _ = size(getregion(grid, 1))
    return ntuple(r -> marked_panel(_mark_wet_nodes!, field, r, ks, 1:Nx, 1:Ny), 2)
end

# As `maskable_receiver_index`: the outermost lower halo face has no stored cell mask on its lower side
maskable_indices(indices, ℓ) = first(indices):last(indices)
maskable_indices(indices, ::Face) = first(indices) + 1:last(indices)

# `values` with zeros at the immersed receivers of panel `r` of the vector component `field`,
# as `immersed_vector_receiver`
zero_immersed_receivers(values, field, grid, r, ks, route, mesh) = values

function zero_immersed_receivers(values, field, grid::ImmersedBoundaryGrid, r, ks, route, mesh)
    data = getregion(field.data, r)
    ℓx, ℓy = horizontal_location(field)
    is, js = maskable_indices(axes(data, 1), ℓx), maskable_indices(axes(data, 2), ℓy)
    immersed = marked_panel(_mark_immersed_periphery!, field, r, ks, is, js)
    immersed = tile_columns(tiles(immersed, route, mesh), route.receivers, route, mesh)
    return ifelse.(immersed .> 0, zero(eltype(grid)), values)
end

# Outside compiled code, the exchange is compiled where it is called, as kernels are
macro compiled(call)
    return esc(:(Reactant.within_compile() ? $call : Reactant.@jit $call))
end

function Oceananigans.MultiRegion.interpolate_from_other_panel!(field, interpolation::RoutedInterpolation, levels, kernel!)
    unowned = kernel! === _interpolate_unowned_scalar!
    @compiled routed_scalar_exchange!(field, interpolation, levels, unowned)
    return nothing
end

function Oceananigans.MultiRegion.interpolate_from_other_panel!(fields::Tuple, interpolation::RoutedInterpolation, levels)
    @compiled routed_vector_exchange!(fields, interpolation, levels)
    return nothing
end

# With `unowned`, as `_interpolate_unowned_scalar!`: immersed receivers keep their value, and the others take the
# value of the first level above that has a wet donor, if there is one
function routed_scalar_exchange!(field, interpolation, field_levels, unowned)
    grid = field.grid
    loc = instantiated_location(field)
    route = interpolation_table(interpolation, loc[1], loc[2])
    isempty(route) && return nothing

    mesh = architecture(grid).connectivity
    ks = field_levels(getregion(field.data, 1), field)
    K = length(ks)
    panels = ntuple(r -> panel_levels(field, r, ks), 2)
    wet = wet_nodes(field, grid, ks)
    received = tile_table(route.received, route)

    if isnothing(wet)
        values = tile_values(interpolated(donors(joined(panels, 3), route, mesh), route), route, mesh)
        new_panels = ntuple(r -> filled(panels[r], level_block(values, 3 - r, K), received, route, mesh), 2)
    else
        all_donors = donors(joined((panels..., wet...), 3), route, mesh)
        new_panels = ntuple(2) do r
            values, found = interpolated(level_block(all_donors, 3 - r, K), level_block(all_donors, 5 - r, K), route)
            values, found = tile_values(values, route, mesh), tile_values(found, route, mesh)
            unowned || return filled(panels[r], values, received, route, mesh)
            loc[3] isa Center && ((values, found) = first_wet_above(values, found))
            wet_receivers = tile_columns(tiles(wet[r], route, mesh), route.receivers, route, mesh) .> 0
            return filled(panels[r], values, received .& found .& wet_receivers, route, mesh)
        end
    end

    foreach(r -> set_panel_levels!(field, r, ks, new_panels[r]), 1:2)
    return nothing
end

# As `_interpolate_yin_yang_vector_component!`
function routed_vector_exchange!((u, v), interpolation, field_levels)
    grid = u.grid
    ℓu, ℓv = horizontal_location(u), horizontal_location(v)
    route(ℓ, ℓ′) = interpolation_table(interpolation, ℓ..., ℓ′...)
    uu, uv, vu, vv = route(ℓu, ℓu), route(ℓu, ℓv), route(ℓv, ℓu), route(ℓv, ℓv)
    isempty(uu) && isempty(vv) && return nothing

    mesh = architecture(grid).connectivity
    ks = field_levels(getregion(u.data, 1), u)
    K = length(ks)
    panels(field) = ntuple(r -> panel_levels(field, r, ks), 2)
    u_panels, v_panels = panels(u), panels(v)
    from(donor_panels, route) = tile_values(interpolated(donors(joined(donor_panels, 3), route, mesh), route), route, mesh)
    rotation(route) = map(a -> tile_table(a, route), route.rotation)

    cosψ, sinψ = rotation(uu)
    new_u = from(u_panels, uu) .* cosψ .- from(v_panels, uv) .* sinψ
    cosψ, sinψ = rotation(vu)
    new_v = from(u_panels, vu) .* sinψ .+ from(v_panels, vv) .* cosψ

    for (field, field_panels, values, route) in ((u, u_panels, new_u, uu), (v, v_panels, new_v, vu)), r in 1:2
        panel_values = zero_immersed_receivers(level_block(values, 3 - r, K), field, grid, r, ks, route, mesh)
        new_panel = filled(field_panels[r], panel_values, tile_table(route.received, route), route, mesh)
        set_panel_levels!(field, r, ks, new_panel)
    end

    return nothing
end
