using Oceananigans: instantiated_location
using Oceananigans.BoundaryConditions: BoundaryConditions, fill_halo_regions!, fill_bottom_and_top_halo!
using Oceananigans.Grids: immersed_peripheral_node, immersed_inactive_node
using Oceananigans.ImmersedBoundaries: ImmersedBoundaries, ImmersedBoundaryGrid, GridFittedBoundary
using Oceananigans.Utils: launch!
using KernelAbstractions.Extras.LoopInfo: @unroll

# The halos of a mask would be interpolated as a scalar, which a `Bool` cannot hold: only bottoms are immersed
ImmersedBoundaries.materialize_immersed_boundary(::YinYangGrid, ::GridFittedBoundary) =
    throw(ArgumentError("GridFittedBoundary is not supported on a YinYangGrid; use GridFittedBottom or PartialCellBottom."))

#####
##### Halo filling between the Yin and Yang panels. The donor stencils read only interior nodes, so the panels
##### can be filled in either order. The vertical halos are filled first, so that the interpolation also fills
##### those of the halo columns.
#####

without_boundary_conditions(bcs) = isnothing(bcs)
without_boundary_conditions(bcs::MultiRegionObject) = all(isnothing, bcs.regional_objects)

# Fields windowed or reduced in x or y have no seam halos
seam_halos(field) = getregion(field.indices, 1) isa Tuple{Colon, Colon, Any} &&
                    !(field isa Union{YinYangField{<:Nothing}, YinYangField{<:Any, <:Nothing}})

horizontal_location(field) = instantiated_location(field)[1:2]

fill_yin_yang_vertical_halos!(field, args::Vararg{Any, N}) where N =
    apply_regionally!(fill_bottom_and_top_halo!, field.data, field.boundary_conditions, field.indices,
                      instantiated_location(field), field.grid, args...)

"""
    fill_halo_regions!(field::YinYangField, args...; kwargs...)

Fill the vertical halos of `field` from its bottom and top boundary conditions, which receive `args`,
then its horizontal halos by interpolation from the other panel. `field` is interpolated as a scalar:
the components of a horizontal vector must be filled together, as `fill_halo_regions!((u, v))`.
Stencils that cross immersed cells use normalized positive weights from the wet donors.
"""
function BoundaryConditions.fill_halo_regions!(field::YinYangField, args::Vararg{Any, N}; kwargs...) where N
    without_boundary_conditions(field.boundary_conditions) && return nothing
    fill_yin_yang_vertical_halos!(field, args...)
    seam_halos(field) || return nothing
    interpolate_from_other_panel!(field, yin_yang_interpolation(field.grid), all_levels)
    return nothing
end

"""
    fill_unowned_nodes!(field)
    fill_unowned_nodes!((u, v))

On a Yin-Yang grid, replace the interior values of `field`, or of the horizontal vector with panel components
`(u, v)`, at the nodes of each panel that touch no cell the panel owns, with values interpolated from the other
panel, which owns them. The panels then agree where they overlap, up to the interpolation error, instead of
each carrying its own solution there. Values at nodes that touch an owned cell are unchanged, and so are sums
weighted by `owned_weights`. Halos are not filled. On other grids, does nothing.
"""
fill_unowned_nodes!(field) = nothing

function fill_unowned_nodes!(field::YinYangField)
    seam_halos(field) || return nothing
    interpolate_from_other_panel!(field, unowned_node_interpolation(field.grid), interior_levels, _interpolate_unowned_scalar!)
    return nothing
end

"""
    bound_seam_halos!(field)

Clamp the halo values of `field` that `fill_halo_regions!` interpolates from the other panel of a Yin-Yang grid to
the range of their wet donors, which the interpolation overshoots next to sharp gradients.
"""
function bound_seam_halos!(field::YinYangField)
    seam_halos(field) || return nothing
    interpolate_from_other_panel!(field, yin_yang_interpolation(field.grid), all_levels, _bound_yin_yang_scalar!)
    return nothing
end

bound_seam_halos!(field) = nothing

# The fields of an entry of `fill_seams!`: a field, or the components of a horizontal vector
seam_fields(field) = (field,)
seam_fields(fields::Tuple) = fields

"""
    fill_seams!(fields, args...; unowned_nodes = false, bounded = ())

Fill the halos of every entry of the tuple `fields`, which is a field or a horizontal vector `(u, v)`, as
`fill_halo_regions!(entry, args...)`. With `unowned_nodes = true` the unowned nodes of every entry are filled first,
as by `fill_unowned_nodes!`, and the seam halos of the entries in `bounded` are clamped afterwards, as by
`bound_seam_halos!`.

Fields that are ready together are best filled together: on a sharded Yin-Yang grid one message between the devices
then serves all of them, for the unowned nodes, the halos and the bounds.
"""
function fill_seams!(fields::Tuple, args...; unowned_nodes = false, bounded = ())
    isempty(fields) && return nothing
    grid = first(seam_fields(first(fields))).grid
    fill_grid_seams!(grid, fields, args, unowned_nodes, bounded)
    return nothing
end

# Tracers, for example: scalars that are ready together
BoundaryConditions.fill_halo_regions!(fields::Tuple{YinYangField, YinYangField, Vararg{YinYangField}}, args::Vararg{Any, N}; kwargs...) where N =
    fill_seams!(fields, args...)

# The fills of `fill_seams!` on `grid`, one entry after the other
function fill_grid_seams!(grid, fields, args, unowned_nodes, bounded)
    for entry in fields
        unowned_nodes && fill_unowned_nodes!(entry)
        fill_halo_regions!(entry, args...)
    end
    foreach(bound_seam_halos!, bounded)
    return nothing
end

# The vertical indices interpolated by a fill: those of the vertical halos too, or the interior only
all_levels(data, field) = axes(data, 3)
function interior_levels(data, field)
    window = getregion(field.indices, 1)[3]   # the free surface lives at the index Nz + 1 only
    return window isa Colon ? (1:size(field, 3)) : window
end

# Interpolate the receivers of `interpolation` in each panel of `field`, at the vertical indices `levels(data, field)`,
# from the interior of the other panel.
function interpolate_from_other_panel!(field, interpolation, levels, kernel! = _interpolate_yin_yang_scalar!)
    grid = field.grid
    loc = instantiated_location(field)
    table = interpolation_table(interpolation, loc[1], loc[2])
    for r in 1:2
        donor = 3 - r
        data = getregion(field.data, r)
        launch_yin_yang_interpolation!(getregion(grid, r), levels(data, field), table, kernel!,
                                       data, getregion(field.data, donor), getregion(grid, donor), loc, table,
                                       kernel_receiver_grid(kernel!, getregion(grid, r))...)
    end
    return nothing
end

# Interpolate the receivers of `table` at the vertical indices `ks` with `kernel!` on `grid`
function launch_yin_yang_interpolation!(grid, ks, table, kernel!, args::Vararg{Any, N}) where N
    length(table) == 0 && return nothing
    kernel_parameters = KernelParameters((length(table), length(ks)), (0, first(ks) - 1))
    launch!(architecture(grid), grid, kernel_parameters, kernel!, args...)
    return nothing
end

@kernel function _interpolate_yin_yang_scalar!(c, donor, donor_grid, loc, table)
    n, k = @index(Global, NTuple)
    @inbounds begin
        i = table.receivers.i[n]
        j = table.receivers.j[n]
        c[i, j, k] = interpolate_donor(donor, donor_grid, loc, table, n, k)
    end
end

# As above, for interior nodes. The panels resolve the same coast and bottom on different cells, so a wet node may
# have no wet donor: it takes the value of the first level above it that has one. A node keeps its value where it is
# immersed, or where no level above has a wet donor.
@kernel function _interpolate_unowned_scalar!(c, donor, donor_grid, loc, table, grid)
    n, k = @index(Global, NTuple)
    @inbounds begin
        i = table.receivers.i[n]
        j = table.receivers.j[n]
        k′ = donor_level(donor_grid, loc, table, n, k)
        keep = immersed_scalar_node(i, j, k, grid, loc) | (k′ == 0)
        donor_k = ifelse(k′ == 0, k, k′)   # read even where the node keeps its value, so it must be a level of `donor`
        c[i, j, k] = ifelse(keep, c[i, j, k], interpolate_donor(donor, donor_grid, loc, table, n, donor_k))
    end
end

kernel_receiver_grid(kernel!, grid) = ()
kernel_receiver_grid(::typeof(_interpolate_unowned_scalar!), grid) = (grid,)

@inline immersed_scalar_node(i, j, k, grid, loc) = false
@inline immersed_scalar_node(i, j, k, grid::ImmersedBoundaryGrid, loc) = immersed_scalar_donor(i, j, k, grid, loc...)

# The bounds of a receiver without a wet donor are empty, and it keeps its value
@kernel function _bound_yin_yang_scalar!(c, donor, donor_grid, loc, table)
    n, k = @index(Global, NTuple)
    @inbounds begin
        i = table.receivers.i[n]
        j = table.receivers.j[n]
        lower, upper = donor_bounds(donor, donor_grid, loc, table, n, k)
        c[i, j, k] = ifelse(lower ≤ upper, clamp(c[i, j, k], lower, upper), c[i, j, k])
    end
end

@inline function donor_bounds(donor, grid, loc, table::YinYangInterpolationTable{S}, n, k) where S
    lower, upper = typemax(eltype(donor)), typemin(eltype(donor))
    @inbounds begin
        i₀, j₀ = table.donors.i[n], table.donors.j[n]
        @unroll for b in 1:S
            @unroll for a in 1:S
                i, j = i₀ + a - 1, j₀ + b - 1
                immersed = immersed_scalar_node(i, j, k, grid, loc)
                lower = ifelse(immersed, lower, min(lower, donor[i, j, k]))
                upper = ifelse(immersed, upper, max(upper, donor[i, j, k]))
            end
        end
    end
    return lower, upper
end

# The first level at or above `k` with a wet donor of positive weight, or 0
@inline donor_level(grid, loc, table, n, k) = k
@inline function donor_level(grid::ImmersedBoundaryGrid, loc, table, n, k)
    wet_donor(k, grid, loc, table, n) && return k
    loc[3] isa Center || return 0
    for k′ in k+1:size(grid, 3)
        wet_donor(k′, grid, loc, table, n) && return k′
    end
    return 0
end

@inline function wet_donor(k, grid, loc, table::YinYangInterpolationTable{S}, n) where S
    wet = false
    @inbounds i₀, j₀ = table.donors.i[n], table.donors.j[n]
    @unroll for b in 1:S
        @unroll for a in 1:S
            @inbounds weight = table.weights.x[n, a] * table.weights.y[n, b]
            wet |= (weight > 0) & !immersed_scalar_donor(i₀ + a - 1, j₀ + b - 1, k, grid, loc...)
        end
    end
    return wet
end

@inline function interpolate_donor(donor, table::YinYangInterpolationTable{S}, n, k) where S
    @inbounds begin
        i₀, j₀ = table.donors.i[n], table.donors.j[n]
        wx, wy = table.weights.x, table.weights.y
        value = zero(eltype(donor))
        @unroll for b in 1:S
            row = zero(eltype(donor))
            @unroll for a in 1:S
                row += wx[n, a] * donor[i₀ + a - 1, j₀ + b - 1, k]
            end
            value += wy[n, b] * row
        end
    end
    return value
end

# Every donor of a grid without immersed boundaries is wet
@inline interpolate_donor(donor, grid, loc, table, n, k) = interpolate_donor(donor, table, n, k)

@inline function interpolate_donor(donor, grid::ImmersedBoundaryGrid, loc, table::YinYangInterpolationTable{S}, n, k) where S
    value = interpolate_donor(donor, table, n, k)
    wet_value = zero(value)
    wet_weight = zero(value)
    all_wet = true
    @inbounds begin
        i₀, j₀ = table.donors.i[n], table.donors.j[n]
        @unroll for b in 1:S
            @unroll for a in 1:S
                i, j = i₀ + a - 1, j₀ + b - 1
                immersed = immersed_scalar_donor(i, j, k, grid, loc...)
                weight = ifelse(immersed, zero(value), max(0, table.weights.x[n, a] * table.weights.y[n, b]))
                wet_value += weight * ifelse(immersed, zero(value), donor[i, j, k])
                wet_weight += weight
                all_wet &= !immersed
            end
        end
    end
    # A convex wet-only stencil preserves constants without amplifying masked coastal data.
    coastal_value = wet_value / ifelse(wet_weight > 0, wet_weight, one(wet_weight))
    return ifelse(all_wet, value, coastal_value)
end

# The vertical halos take the masks of the bottom and top cells
@inline scalar_mask_index(k, ::Center, grid) = clamp(k, 1, grid.Nz)
@inline scalar_mask_index(k, ::Face, grid) = clamp(k, 1, grid.Nz + 1)

@inline immersed_scalar_donor(i, j, k, grid, ℓx, ℓy, ℓz) =
    immersed_inactive_node(i, j, scalar_mask_index(k, ℓz, grid), grid, ℓx, ℓy, ℓz)

# Vertically integrated nodes are immersed where the entire column is
@inline function column_immersed(immersed_node, i, j, grid, ℓx, ℓy)
    immersed = true
    for k in 1:grid.Nz
        immersed &= immersed_node(i, j, k, grid, ℓx, ℓy, Center())
    end
    return immersed
end

@inline immersed_scalar_donor(i, j, k, grid, ℓx, ℓy, ::Nothing) = column_immersed(immersed_inactive_node, i, j, grid, ℓx, ℓy)

#####
##### Horizontal vectors
#####

const YinYangXComponent = YinYangField{<:Face, <:Center}
const YinYangYComponent = YinYangField{<:Center, <:Face}

"""
    fill_halo_regions!((u, v)::Tuple{YinYangField{Face, Center}, YinYangField{Center, Face}}, args...; kwargs...)

Fill the halos of the horizontal vector `(u, v)`: both components of the other panel are interpolated to each
halo node and rotated into this panel's basis. Interpolated components on immersed boundaries are zeroed;
vertically integrated components are zeroed where the entire column is immersed.
"""
function BoundaryConditions.fill_halo_regions!((u, v)::Tuple{YinYangXComponent, YinYangYComponent}, args::Vararg{Any, N};
                                               kwargs...) where N
    without_boundary_conditions(u.boundary_conditions) && return nothing
    fill_yin_yang_vertical_halos!(u, args...)
    fill_yin_yang_vertical_halos!(v, args...)
    seam_halos(u) || return nothing
    interpolate_from_other_panel!((u, v), yin_yang_interpolation(u.grid), all_levels)
    return nothing
end

function fill_unowned_nodes!((u, v)::Tuple{YinYangXComponent, YinYangYComponent})
    seam_halos(u) || return nothing
    interpolate_from_other_panel!((u, v), unowned_node_interpolation(u.grid), interior_levels)
    return nothing
end

# Each component is interpolated from both donor components, at its own location and at the other's
function interpolate_from_other_panel!((u, v)::Tuple, interpolation, levels)
    grid = u.grid
    ℓu, ℓv = horizontal_location(u), horizontal_location(v)
    table(ℓ, ℓ′) = interpolation_table(interpolation, ℓ..., ℓ′...)
    uu, uv, vu, vv = table(ℓu, ℓu), table(ℓu, ℓv), table(ℓv, ℓu), table(ℓv, ℓv)

    for r in 1:2
        uʳ, vʳ = getregion(u.data, r), getregion(v.data, r)
        uᵈ, vᵈ = getregion(u.data, 3 - r), getregion(v.data, 3 - r)
        panel = getregion(grid, r)
        launch_yin_yang_interpolation!(panel, levels(uʳ, u), uu, _interpolate_yin_yang_vector_component!,
                                       uʳ, uᵈ, vᵈ, panel, instantiated_location(u), (uu, uv), Val(1))
        launch_yin_yang_interpolation!(panel, levels(vʳ, v), vv, _interpolate_yin_yang_vector_component!,
                                       vʳ, uᵈ, vᵈ, panel, instantiated_location(v), (vu, vv), Val(2))
    end
    return nothing
end

@inline rotated_component(::Val{1}, u, v, cosψ, sinψ) = u * cosψ - v * sinψ
@inline rotated_component(::Val{2}, u, v, cosψ, sinψ) = u * sinψ + v * cosψ

# Component 1 or 2 of the donor vector `(uᵈ, vᵈ)` interpolated with `u_table` and `v_table`, which list the same
# receivers in the same order, and rotated into the receivers' basis. Receivers on immersed boundaries of `grid`
# are zeroed; `grid = nothing` leaves every receiver unmasked.
@kernel function _interpolate_yin_yang_vector_component!(c, uᵈ, vᵈ, grid, loc, tables, component)
    n, k = @index(Global, NTuple)
    @inbounds begin
        u_table, v_table = tables
        i = u_table.receivers.i[n]
        j = u_table.receivers.j[n]
        ũ = interpolate_donor(uᵈ, u_table, n, k)
        ṽ = interpolate_donor(vᵈ, v_table, n, k)
        value = rotated_component(component, ũ, ṽ, u_table.rotation.cosψ[n], u_table.rotation.sinψ[n])
        c[i, j, k] = ifelse(immersed_vector_receiver(i, j, k, grid, loc), zero(value), value)
    end
end

@inline immersed_vector_receiver(i, j, k, ::Nothing, loc) = false
@inline immersed_vector_receiver(i, j, k, grid, loc) = immersed_vector_receiver(i, j, k, grid, loc...)

@inline function immersed_vector_receiver(i, j, k, grid, ℓx, ℓy, ℓz)
    # The outermost lower halo face has no stored cell mask on its lower side
    i′ = maskable_receiver_index(i, ℓx, grid.Hx)
    j′ = maskable_receiver_index(j, ℓy, grid.Hy)
    available = (i == i′) & (j == j′)
    return available & immersed_peripheral_node(i′, j′, k, grid, ℓx, ℓy, ℓz)
end

@inline maskable_receiver_index(i, ::Face, H) = max(i, 2 - H)
@inline maskable_receiver_index(i, loc, H) = i

@inline immersed_vector_receiver(i, j, k, grid, ℓx, ℓy, ::Nothing) =
    column_immersed(immersed_vector_receiver, i, j, grid, ℓx, ℓy)
