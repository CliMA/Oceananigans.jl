#####
##### The interpolation between the panels of a Yin-Yang grid on one Reactant device, as operations on whole arrays.
#####
##### The kernels of the serial grid loop over the receivers and the levels and index the fields through the tables.
##### Traced, such a loop becomes a gather and a scatter whose indices are computed for every receiver at every
##### level, in every fill. Here the donors of all the receivers are read by one gather with an index for each
##### receiver, and the halos, which are the four sides of a panel, are written as slices.
#####

const TracedYinYangGrid = MultiRegionGrid{<:Any, <:Any, <:Any, <:Any, <:Any, <:YinYangPartition, <:Any, <:Any, <:ReactantState}
const TracedYinYangField = Field{<:Any, <:Any, <:Any, <:Any, <:TracedYinYangGrid}
const TracedInterpolation = YinYangInterpolation{<:YinYangInterpolationTable}

# The stored nodes (i, j) of the nodes `(; i, j)` of a panel with horizontal `halo`, of size (nodes, 2)
stored_nodes(nodes, (Hx, Hy)) = joined((reshaped(nodes.i .+ Hx, length(nodes.i), 1), reshaped(nodes.j .+ Hy, length(nodes.j), 1)), 2)

# The S × S donors of every receiver of `table` among the levels `donor` of a panel, of size (receivers, S, S, levels)
function stencil_donors(donor, table::YinYangInterpolationTable{S}, halo) where S
    return Ops.gather(plain(donor), stored_nodes(table.donors, halo); offset_dims = [2, 3, 4], collapsed_slice_dims = Int[],
                      operand_batching_dims = Int[], start_indices_batching_dims = Int[], start_index_map = [1, 2],
                      index_vector_dim = 2, slice_sizes = [S, S, size(donor, 3)])
end

# As `interpolate_donor`, with the sums in the same order. The result has size (receivers, levels). For every broadcast
# Reactant adds a function to the program, whose name it searches among all others. These operations add none.
function interpolated(donors, table::YinYangInterpolationTable{S}) where S
    N, _, _, K = size(donors)
    weighted(w, n, values) = Ops.multiply(Ops.broadcast_in_dim(plain(w[:, n]), [1], [N, K]), plain(values))
    row(b) = reduce(Ops.add, [weighted(table.weights.x, a, donors[:, a, b, :]) for a in 1:S])
    return reduce(Ops.add, [weighted(table.weights.y, b, row(b)) for b in 1:S])
end

#####
##### The halo nodes of a panel in the order of `halo_nodes`, row by row: the rows below the interior, the two ends
##### of each row of the interior, and the rows above
#####

struct HaloRing
    below :: Int                 # nodes in the rows below the interior, and in those above
    ends :: Int                  # nodes at the two ends of the rows of the interior
    interior_rows :: UnitRange{Int}
    stored_size :: NTuple{2, Int}
    halo :: NTuple{2, Int}
end

function HaloRing(stored, halo)
    (Mx, My), (Hx, Hy) = size(stored)[1:2], halo
    Ny = My - 2Hy
    return HaloRing(Mx * Hy, 2Hx * Ny, Hy+1:Hy+Ny, (Mx, My), (Hx, Hy))
end

Base.length(ring::HaloRing) = 2 * ring.below + ring.ends

# The halos of the levels `stored`, of size (halo nodes, levels)
function halo_values(stored, ring::HaloRing)
    (Mx, My), (Hx, Hy), rows, K = ring.stored_size, ring.halo, ring.interior_rows, size(stored, 3)
    ends = joined((stored[1:Hx, rows, :], stored[Mx-Hx+1:Mx, rows, :]), 1)
    return joined((reshaped(stored[:, 1:Hy, :], ring.below, K), reshaped(ends, ring.ends, K),
                   reshaped(stored[:, My-Hy+1:My, :], ring.below, K)), 1)
end

# Write `values`, of size (halo nodes, levels), to the halos of the levels `ks` of the stored array
function set_halo_values!(stored, ks, values, ring::HaloRing)
    (Mx, My), (Hx, Hy), rows, K = ring.stored_size, ring.halo, ring.interior_rows, length(ks)
    ends = reshaped(values[ring.below+1:ring.below+ring.ends, :], 2Hx, length(rows), K)
    stored[:, 1:Hy, ks] = reshaped(values[1:ring.below, :], Mx, Hy, K)
    stored[1:Hx, rows, ks] = ends[1:Hx, :, :]
    stored[Mx-Hx+1:Mx, rows, ks] = ends[Hx+1:2Hx, :, :]
    stored[:, My-Hy+1:My, ks] = reshaped(values[ring.below+ring.ends+1:length(ring), :], Mx, Hy, K)
    return nothing
end

# Write `values`, of size (receivers, levels), to the columns of the levels `ks` of the stored array at the
# receivers of `table`, which are not the halos
function set_receiver_values!(stored, ks, values, table, halo)
    columns = Ops.scatter((_, value) -> value, [plain(stored[:, :, ks])], stored_nodes(table.receivers, halo), [plain(values)];
                          update_window_dims = [2], inserted_window_dims = [1, 2], input_batching_dims = Int[],
                          scatter_indices_batching_dims = Int[], scatter_dims_to_operand_dims = [1, 2],
                          index_vector_dim = 2, unique_indices = true)[1]
    stored[:, :, ks] = columns
    return nothing
end

set_values!(stored, ks, values, table, halo, halos) =
    halos ? set_halo_values!(stored, ks, values, HaloRing(stored, halo)) : set_receiver_values!(stored, ks, values, table, halo)

#####
##### Fields. `halos` says whether the receivers are the halo nodes.
#####

# As the kernel of the same name, and as `_interpolate_unowned_scalar!` on a grid without immersed boundaries
new_values(::Any, donors, table, stored, ks, halo) = interpolated(donors, table)

# As `_bound_yin_yang_scalar!`
function new_values(::typeof(_bound_yin_yang_scalar!), donors, table, stored, ks, halo)
    N, K = size(donors, 1), size(donors, 4)
    lower, upper = reshaped(minimum(donors; dims = (2, 3)), N, K), reshaped(maximum(donors; dims = (2, 3)), N, K)
    return clamp.(halo_values(stored[:, :, ks], HaloRing(stored, halo)), lower, upper)
end

function interpolate_scalar!(field, interpolation, levels, kernel!, halos)
    loc = instantiated_location(field)
    table = interpolation_table(interpolation, loc[1], loc[2])
    length(table) == 0 && return nothing

    for r in 1:2
        halo = halo_size(getregion(field.grid, r))[1:2]
        data = getregion(field.data, r)
        ks = levels(data, field)
        donors = stencil_donors(panel_levels(field, 3 - r, ks), table, halo)
        stored, stored_ks = parent(data), parent_levels(data, ks)
        set_values!(stored, stored_ks, new_values(kernel!, donors, table, stored, stored_ks, halo), table, halo, halos)
    end

    return nothing
end

# As `rotated_component`, for all the receivers
rotated_values(::Val{1}, u, v, cosψ, sinψ) = u .* cosψ .- v .* sinψ
rotated_values(::Val{2}, u, v, cosψ, sinψ) = u .* sinψ .+ v .* cosψ

# As `_interpolate_yin_yang_vector_component!` on a grid without immersed boundaries
function interpolate_vector!((u, v), interpolation, levels, halos)
    ℓu, ℓv = horizontal_location(u), horizontal_location(v)
    table(ℓ, ℓ′) = interpolation_table(interpolation, ℓ..., ℓ′...)
    components = ((u, table(ℓu, ℓu), table(ℓu, ℓv), Val(1)), (v, table(ℓv, ℓu), table(ℓv, ℓv), Val(2)))

    for r in 1:2, (c, u_table, v_table, component) in components
        length(u_table) == 0 && continue
        halo = halo_size(getregion(c.grid, r))[1:2]
        data = getregion(c.data, r)
        ks = levels(data, c)
        ũ = interpolated(stencil_donors(panel_levels(u, 3 - r, ks), u_table, halo), u_table)
        ṽ = interpolated(stencil_donors(panel_levels(v, 3 - r, ks), v_table, halo), v_table)
        values = rotated_values(component, ũ, ṽ, u_table.rotation.cosψ, u_table.rotation.sinψ)
        set_values!(parent(data), parent_levels(data, ks), values, u_table, halo, halos)
    end

    return nothing
end

# The interpolation that fills the halos is the one of the grid; the other fills its unowned interior nodes
fills_halos(grid, interpolation) = interpolation === yin_yang_interpolation(grid)

Oceananigans.MultiRegion.interpolate_from_other_panel!(field::TracedYinYangField, interpolation::TracedInterpolation, levels, kernel!) =
    @compiled field.grid interpolate_scalar!(field, interpolation, levels, kernel!, fills_halos(field.grid, interpolation))

Oceananigans.MultiRegion.interpolate_from_other_panel!(fields::Tuple{TracedYinYangField, TracedYinYangField}, interpolation::TracedInterpolation, levels) =
    @compiled first(fields).grid interpolate_vector!(fields, interpolation, levels, fills_halos(first(fields).grid, interpolation))
