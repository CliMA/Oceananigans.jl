#####
##### Halo exchange between the six panels in one kernel launch
#####
##### `fill_halo_regions!` launches several kernels per panel and per side. The exchange here copies every halo point of
##### all panels and all fields of a set in one launch, from a table of sources and signs. The table is read off a call of
##### `fill_halo_regions!` on fields that hold their own indices, so both give the same values at every halo point,
##### including those near the cube vertices, where the halos are not a continuation of the grid.
#####

module PanelExchanges

using KernelAbstractions: @kernel, @index

using Oceananigans.Architectures: architecture, convert_to_device, device, on_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: Field
using Oceananigans.Grids: Center, Face, halo_size
using Oceananigans.Utils: getregion

"""
    halo_sources(grid, locations; rings)

The halo points that `fill_halo_regions!` sets within `rings` points of the panels, for one field or for the two components of a
vector at the horizontal `locations`. Each entry is `((i, j, p, n), (iˢ, jˢ, pˢ, nˢ), sign)`: point `(i, j)` of panel `p` of field `n`
is `sign` times point `(iˢ, jˢ)`, in the interior of panel `pˢ`, of field `nˢ`.
"""
function halo_sources(grid, locations; rings = halo_size(getregion(grid, 1))[1])
    N = size(getregion(grid, 1), 1)
    Hx, Hy, _ = halo_size(getregion(grid, 1))
    fields = map(((LX, LY),) -> Field{LX, LY, Nothing}(grid), locations)
    points = CartesianIndices((N, N, 6, length(fields)))
    index = LinearIndices(points)

    for (n, field) in enumerate(fields), p in 1:6
        data = getregion(field, p).data
        values = fill(eltype(grid)(NaN), size(parent(data)))
        for j in 1:N, i in 1:N
            values[i + Hx, j + Hy, 1] = index[i, j, p, n]
        end
        copyto!(parent(data), on_architecture(architecture(grid), values))
    end

    fill_halo_regions!(length(fields) == 1 ? first(fields) : fields)

    entries = Tuple{NTuple{4, Int}, NTuple{4, Int}, Int}[]
    for (n, field) in enumerate(fields), p in 1:6
        data = getregion(field, p).data
        values = Array(parent(data))
        for j in 1-rings:N+rings, i in 1-rings:N+rings
            1 <= i <= N && 1 <= j <= N && continue
            value = values[i + Hx, j + Hy, 1]
            isnan(value) && continue
            push!(entries, ((i, j, p, n), Tuple(points[Int(abs(value))]), Int(sign(value))))
        end
    end

    return entries
end

# The indices in the tables must be exact as floating point numbers
supports_exchange(grid) = 12 * size(getregion(grid, 1), 1)^2 <= maxintfloat(eltype(grid))

# Where point (i, j) of panel p of field n is: the position of the array in `panel_arrays`, and the linear index within a level
function array_position(grid, i, j, p, n)
    g = getregion(grid, 1)
    Hx, Hy, _ = halo_size(g)
    return p + 6 * (n - 1), i + Hx + (size(g, 1) + 2Hx) * (j + Hy - 1)
end

# The number of points in a level of `array`, of levels in the interior, and of levels below
function level_parameters(grid, array)
    Px, Py, Pz = size(array)
    g = getregion(grid, 1)
    return Pz == 1 ? (Px * Py, 1, 0) : (Px * Py, size(g, 3), halo_size(g)[3])
end

struct PanelExchange{T, S}
    points :: T   # 4 × n: member and linear index within a level of the destination, then of the source
    signs :: S
end

"""
    panel_exchange(grid, locations; rings)

An exchange of halos `rings` points wide for fields at `locations`; see [`halo_sources`](@ref).
"""
function panel_exchange(grid, locations; kw...)
    entries = halo_sources(grid, locations; kw...)
    points = zeros(Int32, 4, length(entries))
    signs = zeros(eltype(grid), length(entries))
    for (q, ((i, j, p, n), (iˢ, jˢ, pˢ, nˢ), s)) in enumerate(entries)
        points[:, q] .= (array_position(grid, i, j, p, n)..., array_position(grid, iˢ, jˢ, pˢ, nˢ)...)
        signs[q] = s
    end

    arch = architecture(grid)
    return PanelExchange(on_architecture(arch, points), on_architecture(arch, signs))
end

# Element l of array n of a tuple. Comparisons choose the array: on an H100 the exchange of six wide halos at C360 takes .06 ms with them, and
# .83 ms with `arrays[n][l]`
@inline panel_value(arrays::Tuple{Any}, n, l) = @inbounds first(arrays)[l]
@inline panel_value(arrays::Tuple, n, l) = n == 1 ? (@inbounds first(arrays)[l]) : panel_value(Base.tail(arrays), n - 1, l)

@inline function set_panel_value!(arrays::Tuple{Any}, n, l, value)
    @inbounds first(arrays)[l] = value
    return nothing
end

@inline function set_panel_value!(arrays::Tuple, n, l, value)
    n == 1 || return set_panel_value!(Base.tail(arrays), n - 1, l, value)
    @inbounds first(arrays)[l] = value
    return nothing
end

@kernel function _exchange_panels!(arrays, points, signs, stride, levels_below)
    q, k = @index(Global, NTuple)
    @inbounds begin
        offset = stride * (k + levels_below - 1)
        value = signs[q] * panel_value(arrays, points[3, q], points[4, q] + offset)
        set_panel_value!(arrays, points[1, q], points[2, q] + offset, value)
    end
end

# The arrays of all panels of all fields
panel_arrays(fields) = Tuple(parent(getregion(field, p).data) for field in fields for p in 1:6)

"""
    exchange!(exchange, fields)

Fill the horizontal halos of `fields`, at the locations `exchange` was built for, at the levels in the interior.
"""
function exchange!(exchange::PanelExchange, fields)
    grid = first(fields).grid
    arch = architecture(grid)
    arrays = panel_arrays(fields)
    stride, levels, levels_below = level_parameters(grid, first(arrays))
    points, signs = exchange.points, exchange.signs

    kernel! = _exchange_panels!(device(arch), (64, 1), (length(signs), levels))
    GC.@preserve arrays points signs kernel!(convert_to_device(arch, (arrays, points, signs, stride, levels_below))...)
    return nothing
end

end # module
