module TileWindows

using Adapt: Adapt
using Oceananigans: Oceananigans
using Reactant: Reactant, Ops, MLIR, TracedRArray, TracedRNumber, TracedUtils
using Reactant.ReactantCore: @trace

using Oceananigans.Architectures: ReactantState, architecture
using Oceananigans.Grids: AbstractGrid, Center, Connected, Face, OrthogonalSphericalShellGrid, TwoSided, halo_size, topology
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Fields: Field
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: SplitExplicitFreeSurfaces,
    SplitExplicitFreeSurface, ExtendedHalos, ForwardBackwardScheme, apply_barotropic_kernel!, exchange_extended_halos!,
    _split_explicit_barotropic_velocity!, _split_explicit_free_surface!
using Oceananigans.Utils: KernelParameters, MultiRegionObject, StaticStridesOffsetArray, configure_kernel, getregion
using OffsetArrays: OffsetArrays

using ..Architectures: ShardedDistributed, device_mesh, horizontal_axes
using ..MultiRegion: plain, reshaped, joined, pinned

#####
##### Windows: the tile of each device together with a halo of its neighbours' nodes
#####
##### An array of size (Mx, My, ...) that is split over px × py devices holds one tile of nx × ny nodes per device.
##### Its windows have size (px, py, nx + 2wx, ny + 2wy, ...). Kernels are traced for one window and batched over the
##### devices, so that a stencil never reaches across devices: only building the windows communicates.
#####

struct Tiling{M}
    mesh :: M
    tiles :: NTuple{4, Int} # (nx, px, ny, py)
    halo :: NTuple{2, Int}  # (wx, wy)
end

function Tiling(grid)
    arch = architecture(grid)
    Nx, Ny, _ = size(grid)
    Hx, Hy, _ = halo_size(grid)
    px, py, _ = arch.ranks
    return Tiling(arch.connectivity, ((Nx + 2Hx) ÷ px, px, (Ny + 2Hy) ÷ py, py), (Hx, Hy))
end

tile_sharding(a, (x, y)) = (nothing, x, nothing, y, ntuple(_ -> nothing, ndims(a) - 4)...)
window_sharding(a, (x, y)) = (x, y, ntuple(_ -> nothing, ndims(a) - 2)...)
constrained(a, mesh, sharding) = pinned(a, device_mesh(mesh), sharding(a, horizontal_axes(mesh)))

# The nodes `a` of every tile, taken from the tile `shift` devices away along `dimension`, around the mesh
function from_neighbor(a, mesh, dimension, shift)
    strip = constrained(a, mesh, tile_sharding)
    return constrained(Ops.rotate(plain(strip), mod(-shift, size(a, dimension)); dimension), mesh, tile_sharding)
end

function windows(a, (; mesh, tiles, halo))
    nx, px, ny, py = tiles
    wx, wy = halo
    rest = ntuple(Returns(:), ndims(a) - 2)
    T = constrained(reshaped(a, nx, px, ny, py, size(a)[3:end]...), mesh, tile_sharding)
    W = joined((from_neighbor(T[nx-wx+1:nx, :, :, :, rest...], mesh, 2, 1), T, from_neighbor(T[1:wx, :, :, :, rest...], mesh, 2, -1)), 1)
    W = constrained(W, mesh, tile_sharding)
    W = joined((from_neighbor(W[:, :, ny-wy+1:ny, :, rest...], mesh, 4, 1), W, from_neighbor(W[:, :, 1:wy, :, rest...], mesh, 4, -1)), 3)
    W = constrained(W, mesh, tile_sharding)
    return constrained(Ops.transpose(plain(W), [2, 4, 1, 3, 5:ndims(W)...]), mesh, window_sharding)
end

function assembled(W, (; mesh, tiles, halo))
    nx, px, ny, py = tiles
    wx, wy = halo
    rest = ntuple(Returns(:), ndims(W) - 4)
    T = Ops.transpose(plain(W[:, :, wx+1:wx+nx, wy+1:wy+ny, rest...]), [3, 1, 4, 2, 5:ndims(W)...])
    T = constrained(T, mesh, tile_sharding)
    return constrained(reshaped(T, nx * px, ny * py, size(W)[5:end]...), mesh, window_sharding)
end

# `len` nodes of every window along `dimension`, starting on device `i` at `starts[i]`: nothing travels
function device_slices(W, starts, len, dimension, device_dimension, mesh)
    slice(i) = plain(W[ntuple(d -> d == dimension ? (starts[i]:starts[i]+len-1) : Colon(), ndims(W))...])
    S = slice(1)
    for i in 2:length(starts)
        starts[i] == starts[1] && continue
        S = Ops.select(on_device(i, device_dimension, dimension, size(S)), slice(i), S)
    end
    return constrained(S, mesh, window_sharding)
end

# The windows over a field's nodes of an array that is stored with `margins` around them, without cropping it:
# an array with margins is split at other nodes than a field, so each device's window starts at another node
function margin_windows(a, (lower, upper), tiling)
    lower == upper == (0, 0) && return windows(a, tiling)
    (; mesh, tiles, halo) = tiling
    nx, px, ny, py = tiles
    excess = ((lower[1] + upper[1]) ÷ px, (lower[2] + upper[2]) ÷ py)
    deep = (halo[1] + max(lower[1], upper[1]), halo[2] + max(lower[2], upper[2]))
    W = windows(a, Tiling(mesh, (nx + excess[1], px, ny + excess[2], py), deep))
    starts(d, p) = Int[1 - (i - 1) * excess[d] - halo[d] + lower[d] + deep[d] for i in 1:p]
    W = device_slices(W, starts(1, px), nx + 2halo[1], 3, 1, mesh)
    return device_slices(W, starts(2, py), ny + 2halo[2], 4, 2, mesh)
end

# The windows of each of the `arrays`, built from one stack of them so that they travel together
function stacked_windows(arrays, margins, tiling)
    windowed = Vector{Any}(undef, length(arrays))
    kinds = Any[(Reactant.unwrapped_eltype(arrays[n]), margins[n]) for n in eachindex(arrays)]
    for kind in unique(kinds)
        group = Int[n for n in eachindex(arrays) if kinds[n] == kind]
        levels = Int[prod(size(arrays[n])[3:end]; init = 1) for n in group]
        stack = joined(Any[reshaped(arrays[n], size(arrays[n], 1), size(arrays[n], 2), levels[m]) for (m, n) in enumerate(group)], 3)
        W = margin_windows(stack, kind[2], tiling)
        last_level = 0
        for (m, n) in enumerate(group)
            part = W[:, :, :, :, last_level+1:last_level+levels[m]]
            windowed[n] = constrained(reshaped(part, size(W)[1:4]..., size(arrays[n])[3:end]...), tiling.mesh, window_sharding)
            last_level += levels[m]
        end
    end
    return windowed
end

# A value that every device holds, once per device
function per_device(a, (; tiles))
    _, px, _, py = tiles
    a = a isa TracedRNumber ? TracedRArray{Reactant.unwrapped_eltype(a), 0}((), TracedUtils.get_mlir_data(a), ()) : plain(a)
    return Ops.broadcast_in_dim(a, collect(Int, 3:ndims(a)+2), [px, py, size(a)...])
end

#####
##### Traced values of a state, and their substitution
#####

const TracedValue = Union{TracedRArray, TracedRNumber}

function index_of(list, a)
    for n in eachindex(list)
        list[n] === a && return n
    end
    return nothing
end

# Finds the traced values of what it adapts, and replaces those that it holds a replacement for. The `margins` are
# the nodes by which each array extends below and above the split arrays of the tiling, or nothing for a value
# that is not split.
struct Substitution{T}
    tiling :: T
    found :: Vector{Any}
    margins :: Vector{Any}
    replacements :: IdDict{Any, Any}
end

Substitution(tiling) = Substitution(tiling, [], [], IdDict())

function found!(s::Substitution, a, margin)
    isnothing(index_of(s.found, a)) && (push!(s.found, a); push!(s.margins, margin))
    return nothing
end

function split_margin(a, offsets, (; tiles, halo))
    ndims(a) ≥ 2 || return nothing
    lower = (-offsets[1] - halo[1], -offsets[2] - halo[2])
    upper = (size(a, 1) - tiles[1] * tiles[2] - lower[1], size(a, 2) - tiles[3] * tiles[4] - lower[2])
    return all(≥(0), lower) && all(≥(0), upper) ? (lower, upper) : nothing
end

function Adapt.adapt_storage(s::Substitution, a::TracedValue)
    haskey(s.replacements, a) && return s.replacements[a]
    found!(s, a, a isa TracedRArray ? split_margin(a, (-s.tiling.halo[1], -s.tiling.halo[2]), s.tiling) : nothing)
    return a
end

# A window is indexed from the first node of its tile, whatever the halo of the array it is taken from
function Adapt.adapt_structure(s::Substitution, a::StaticStridesOffsetArray{<:Any, <:Any, <:Any, <:Any, <:TracedRArray})
    array, offsets = parent(a), OffsetArrays.offsets(a)
    if haskey(s.replacements, array)
        replacement = s.replacements[array]
        size(replacement) == size(array) && return StaticStridesOffsetArray(replacement, offsets...)
        return StaticStridesOffsetArray(replacement, -s.tiling.halo[1], -s.tiling.halo[2], offsets[3:end]...)
    end
    found!(s, array, split_margin(array, offsets, s.tiling))
    return a
end

function traced_values(state, tiling)
    substitution = Substitution(tiling)
    Adapt.adapt(substitution, state)
    return substitution.found, substitution.margins
end

function substituted(state, tiling, values, replacements)
    substitution = Substitution(tiling)
    for n in eachindex(values)
        substitution.replacements[values[n]] = replacements[n]
    end
    return Adapt.adapt(substitution, state)
end

fresh(a::TracedRArray) = TracedRArray{Reactant.unwrapped_eltype(a), ndims(a)}((), TracedUtils.get_mlir_data(a), size(a))
fresh(a::TracedRNumber) = TracedRNumber{Reactant.unwrapped_eltype(a)}((), TracedUtils.get_mlir_data(a))

# A traced value with the type and the shape of one device's part of `batched`
function sample(value, batched)
    FT = Reactant.unwrapped_eltype(batched)
    return value isa TracedRNumber ? fresh(Ops.constant(zero(FT))) : fresh(Ops.fill(zero(FT), size(batched)[3:end]))
end

# The state whose windows a function is being traced for. A closure over it would take its traced values as arguments.
const global_state = Ref{Any}()

"""
    Windowed(state, tiling)

The `state`, any structure that `Adapt` walks, with each of its traced arrays that is split over the devices of
`tiling` held as windows.
"""
struct Windowed{S, T}
    state :: S
    tiling :: T
    leaves :: Vector{Any}  # the traced values of `state`
    margins :: Vector{Any}
    batched :: Vector{Any} # each of them per device: windows, or copies of what is not split
end

function Windowed(state, tiling)
    # What `Adapt` computes, as the time of a clock in the precision of the kernels, a window has to find among its arguments
    state = Adapt.adapt(Substitution(tiling), state)
    leaves, margins = traced_values(state, tiling)
    batched = Any[isnothing(margins[n]) ? per_device(leaves[n], tiling) : nothing for n in eachindex(leaves)]
    split = Int[n for n in eachindex(leaves) if !isnothing(margins[n])]
    batched[split] = stacked_windows(leaves[split], margins[split], tiling)
    return Windowed(state, tiling, leaves, margins, batched)
end

# The positions in `windowed` of the arrays of `fields`
function field_indices(windowed, fields)
    arrays, _ = traced_values(fields, windowed.tiling)
    return Int[index_of(windowed.leaves, a) for a in arrays if a isa TracedRArray && !isnothing(index_of(windowed.leaves, a))]
end

function update_windows!(windowed, fields)
    indices = field_indices(windowed, fields)
    windowed.batched[indices] = stacked_windows(windowed.leaves[indices], windowed.margins[indices], windowed.tiling)
    return nothing
end

function assemble!(windowed, fields)
    for n in field_indices(windowed, fields)
        tiles = assembled(windowed.batched[n], windowed.tiling)
        TracedUtils.set_mlir_data!(windowed.leaves[n], TracedUtils.get_mlir_data(tiles))
    end
    return nothing
end

"""
    map_windows!(f!, windowed)

Call `f!(state)` on every device, with the state of `windowed` restricted to the window of that device, and keep
the arrays as `f!` leaves them. `f!` is traced once and batched over the devices.
"""
function map_windows!(f!, windowed)
    (; tiling, leaves, margins, batched) = windowed
    _, px, _, py = tiling.tiles

    samples = Tuple(Any[sample(leaves[n], batched[n]) for n in eachindex(leaves)])
    global_state[] = (windowed.state, tiling, leaves)

    function on_window(window_leaves...)
        f!(substituted(global_state[]..., window_leaves))
        return Tuple(Any[a for a in window_leaves if a isa TracedRArray])
    end

    # A function traced within a sharded program takes the sharding of its arguments from this cache
    cache = Reactant.Compiler.sdycache()
    saved = collect(cache)
    empty!(cache)
    traced = try
        TracedUtils.make_mlir_fn(on_window, samples, (), "window", false;
                                 args_in_result = :result, do_transpose = false, argprefix = gensym("windowarg"))
    finally
        global_state[] = nothing
        for (key, value) in saved
            cache[key] = value
        end
    end

    inputs = TracedRArray[a for a in batched]
    types = MLIR.IR.Type[MLIR.IR.TensorType([px, py, size(r)...], MLIR.IR.Type(Reactant.unwrapped_eltype(r))) for r in traced.linear_results]
    results = Ops.batch(inputs, types, [px, py]; fn = traced.f)

    arrays = Int[n for n in eachindex(leaves) if leaves[n] isa TracedRArray]
    for (n, result) in zip(arrays, results)
        # Not constrained: in reverse the arrays that are only read would add a constrained zero in each pass of a loop
        isnothing(margins[n]) || (batched[n] = result)
    end

    return nothing
end

#####
##### Exchange between the windows of a tripolar grid, without global arrays: two messages in x, then two in y and one
##### across the fold, whatever the number of fields. The first and the last tile of a direction hold the halo of the
##### grid, which their neighbors around the mesh fill at the same nodes as the halo of the grid, not at those of the window.
#####

"""
    connected(grid)

The `grid` as the kernels of a window see it: the nodes beyond a tile belong to its neighbors, not to a wall.
A closed side of the domain has to lie within the immersed boundary.
"""
connected(grid::ImmersedBoundaryGrid) = ImmersedBoundaryGrid{connected_topology(grid)...}(connected(grid.underlying_grid),
                                                                                          grid.immersed_boundary, nothing, nothing)

function connected(grid::OrthogonalSphericalShellGrid)
    properties = Any[getfield(grid, name) for name in fieldnames(typeof(grid)) if name != :architecture]
    return OrthogonalSphericalShellGrid{eltype(grid), connected_topology(grid)..., Nothing}(nothing, properties...)
end

connected_topology(grid) = (TwoSided{Connected, Connected}, TwoSided{Connected, Connected}, topology(grid, 3))

# The numbers 1, 2, ... along the dimension `d` of an array of size `dims`
index_along(d, dims) = Ops.iota(Int32, collect(Int, dims); iota_dimension = d) .+ Int32(1)

nodes(W, range, dimension) = W[ntuple(d -> d == dimension ? range : Colon(), ndims(W))...]
choose(condition, a, b) = Ops.select(condition, plain(a), plain(b))

# Whether the nodes of an array of size `dims` are those of the device `i` along `device_dimension`. The nodes along
# `dimension` are numbered through all devices: Reactant turns a condition on the device alone into a slice of one
# device, and the partitioner moves what is computed from it to the first device and back.
function on_device(i, device_dimension, dimension, dims)
    K = dims[dimension]
    node = index_along(device_dimension, dims) .* Int32(K) .+ index_along(dimension, dims)
    return (node .> Int32(i * K)) .& (node .≤ Int32((i + 1) * K))
end

# What the device `shift` devices away along `device_dimension` holds, around the mesh
function from_device(strip, mesh, device_dimension, shift)
    strip = constrained(strip, mesh, window_sharding) # else equal shifts of two strips become one of the whole window
    received = Ops.rotate(plain(strip), mod(-shift, size(strip, device_dimension)); dimension = device_dimension)
    return constrained(received, mesh, window_sharding)
end

function exchange_x(W, (; mesh, tiles, halo))
    nx, px, _, _ = tiles
    H, _ = halo
    eastward = device_slices(W, Int[p == px ? nx - H + 1 : nx + 1 for p in 1:px], H, 3, 1, mesh)
    westward = device_slices(W, Int[p == 1 ? 2H + 1 : H + 1 for p in 1:px], H, 3, 1, mesh)
    west = from_device(eastward, mesh, 1, 1)
    east = from_device(westward, mesh, 1, -1)

    edge = (px, size(W, 2), 2H, size(W)[4:5]...)
    low = choose(on_device(1, 1, 3, edge), joined((nodes(W, 1:H, 3), west), 3), joined((west, nodes(W, H+1:2H, 3)), 3))
    high = choose(on_device(px, 1, 3, edge), joined((east, nodes(W, nx+H+1:nx+2H, 3)), 3), joined((nodes(W, nx+1:nx+H, 3), east), 3))
    return constrained(joined((low, nodes(W, 2H+1:nx, 3), high), 3), mesh, window_sharding)
end

# The `rows` 0:H from the last one of the grid, as the fold mirrors them, for one level of `mirror`
function folded(rows, mirror, (ℓx, ℓy), sign, Nx, (; tiles, halo))
    nx, px, _, _ = tiles
    H, _ = halo
    K = size(rows, 4)
    mirror = ℓx isa Face ? joined((nodes(rows, 1:1, 3), nodes(mirror, 1:nx+2H-1, 3) .* sign), 3) : mirror .* sign
    ℓy isa Face && return joined((nodes(rows, 1:1, 4), nodes(mirror, 1:K-1, 4)), 4)

    # The last row lies on the fold: its redundant half is replaced too
    i = index_along(3, size(rows)) .+ (index_along(1, size(rows)) .- Int32(1)) .* Int32(nx) .- Int32(2H)
    i = ifelse.(i .< Int32(1), i .+ Int32(Nx), ifelse.(i .> Int32(Nx), i .- Int32(Nx), i))
    redundant = Int32(2) .* i .> Int32(ℓx isa Face ? Nx + 2 : Nx + 1)
    return choose((index_along(4, size(rows)) .> Int32(1)) .| redundant, mirror, rows)
end

function exchange_y(W, locations, signs, Nx, (; mesh, tiles, halo))
    _, _, ny, py = tiles
    _, H = halo
    south = from_device(nodes(W, ny+1:ny+H, 4), mesh, 2, 1)
    north = from_device(nodes(W, H+1:2H, 4), mesh, 2, -1)
    # One message for all fields: without the barrier each field takes its slice before the strip is sent
    mirror = Ops.reverse(plain(nodes(W, ny-H:ny, 4)); dimensions = [1, 3, 4])
    mirror = only(Ops.optimization_barrier(constrained(mirror, mesh, window_sharding)))

    rows = nodes(W, ny:ny+H, 4)
    FT = Reactant.unwrapped_eltype(W)
    fold = joined([folded(rows[:, :, :, :, n:n], mirror[:, :, :, :, n:n], locations[n], convert(FT, signs[n]), Nx, (; tiles, halo))
                   for n in eachindex(locations)], 5)

    edge(K) = (size(W)[1:3]..., K, size(W, 5))
    low = choose(on_device(1, 2, 4, edge(H)), nodes(W, 1:H, 4), south)
    high = choose(on_device(py, 2, 4, edge(2H + 1)), joined((fold, nodes(W, ny+H+1:ny+2H, 4)), 4), joined((rows, north), 4))
    return constrained(joined((low, nodes(W, H+1:ny-1, 4), high), 4), mesh, window_sharding)
end

"""
    exchange_windows!(windowed, fields)

Fill the halos of the windows of `fields`, two-dimensional fields on a tripolar grid whose northern boundary conditions
fold them, from the windows of the neighbors.
"""
function exchange_windows!(windowed, fields)
    (; tiling, batched) = windowed
    indices = Int[only(field_indices(windowed, field)) for field in fields]
    locations = [Oceananigans.instantiated_location(field) for field in fields]
    signs = [field.boundary_conditions.north.condition for field in fields]
    W = exchange_x(joined(batched[indices], 5), tiling)
    W = exchange_y(W, locations, signs, first(fields).grid.Nx, tiling)
    for (n, index) in enumerate(indices)
        batched[index] = constrained(W[:, :, :, :, n:n], tiling.mesh, window_sharding)
    end
    return nothing
end

# The step of a loop. A loop takes the traced values that its body names as arguments, but not those that it finds here.
const loop = Ref{Any}()

function step_loop!(carried)
    (; f!, windowed, indices) = loop[]
    outside = copy(windowed.batched)
    windowed.batched[indices] = collect(Any, carried)
    f!(windowed)
    for (a, n) in zip(carried, indices)
        TracedUtils.set_mlir_data!(a, TracedUtils.get_mlir_data(windowed.batched[n]))
    end
    copyto!(windowed.batched, outside)
    return nothing
end

"""
    repeat_windows!(f!, windowed, fields, iterations)

Call `f!(windowed)` `iterations` times in a compiled loop that carries the windows of `fields`. What `f!` does to other
windows is lost.
"""
function repeat_windows!(f!, windowed, fields, iterations)
    indices = field_indices(windowed, fields)
    carried = Tuple(windowed.batched[indices])
    loop[] = (; f!, windowed, indices)
    @trace track_numbers=false for _ in 1:iterations
        step_loop!(carried)
    end
    loop[] = nothing
    windowed.batched[indices] = collect(Any, carried)
    return nothing
end

#####
##### The barotropic substeps between two exchanges, on the window of each device
#####

regions(a::MultiRegionObject) = a.regional_objects
regions(a) = (a,)

# The halos of a direction that is not `Connected` are neither extended nor exchanged between the substeps, and its walls
# or its period are at nodes of the grid rather than of a window
const ConnectedGrid = AbstractGrid{<:Any, TwoSided{Connected, Connected}, TwoSided{Connected, Connected}}
const ConnectedField = Field{<:Any, <:Any, <:Any, <:Any, <:ConnectedGrid}
const ForwardBackwardExtendedHalos = SplitExplicitFreeSurface{ExtendedHalos, <:ConnectedField, <:Any, <:Any, <:Any, <:Any, <:Any, <:ForwardBackwardScheme}

function SplitExplicitFreeSurfaces.barotropic_substeps!(arch::ShardedDistributed, free_surface::ForwardBackwardExtendedHalos,
                                                        substepper, clock, start_time, Δτᴮ, weights, transport_weights,
                                                        substeps, exchange_interval)

    grid = free_surface.displacement.grid
    U, V = free_surface.barotropic_velocities
    exchanged = (U, V, free_surface.displacement)
    fields = (exchanged, free_surface.filtered_state)
    Nregions = length(regions(substepper.U_args))

    panels = ntuple(Nregions) do r
        region_grid = getregion(grid, r)
        tiling = Tiling(region_grid)
        (nx, _, ny, _), (wx, wy) = tiling.tiles, tiling.halo
        parameters = KernelParameters(-wx+2:nx+wx-1, -wy+2:ny+wy-1)
        velocity_kernel!, _ = configure_kernel(ReactantState(), region_grid, parameters, _split_explicit_barotropic_velocity!)
        free_surface_kernel!, _ = configure_kernel(ReactantState(), region_grid, parameters, _split_explicit_free_surface!)
        state = (; U_args = regions(substepper.U_args)[r], η_args = regions(substepper.η_args)[r], Δτᴮ,
                   averaging_weights = ntuple(n -> weights[substeps[n]], length(substeps)),
                   transport_weights = ntuple(n -> transport_weights[substeps[n]], length(substeps)))
        (; windowed = Windowed(state, tiling), velocity_kernel!, free_surface_kernel!)
    end

    for start in first(substeps):exchange_interval:last(substeps)
        group = start:min(start + exchange_interval - 1, last(substeps))
        if first(group) > first(substeps)
            for r in 1:Nregions
                assemble!(panels[r].windowed, getregion(exchanged, r))
            end
            exchange_extended_halos!(free_surface, true)
            for r in 1:Nregions
                update_windows!(panels[r].windowed, getregion(exchanged, r))
            end
        end

        for (; windowed, velocity_kernel!, free_surface_kernel!) in panels
            map_windows!(windowed) do state
                for m in group
                    n = m - first(substeps) + 1
                    sᵐ = (2m - 1) * state.Δτᴮ / 2
                    apply_barotropic_kernel!(velocity_kernel!, state.U_args, state.averaging_weights[n], sᵐ)
                    apply_barotropic_kernel!(free_surface_kernel!, state.η_args, state.averaging_weights[n], state.transport_weights[n])
                end
            end
        end
    end

    for r in 1:Nregions
        assemble!(panels[r].windowed, getregion(fields, r))
    end

    return nothing
end

end # module
