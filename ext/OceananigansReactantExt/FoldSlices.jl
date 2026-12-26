module FoldSlices

using KernelAbstractions: Kernel, StaticSize, ndrange
using Oceananigans.Architectures: ReactantState, architecture
using Oceananigans.BoundaryConditions: BoundaryConditions, FBC, FZBC, ZBC, fill_halo_event!, pivot_shift, pivot_type
using Oceananigans.Grids: Center, Face
using Oceananigans.Utils: OffsetStaticSize, StaticStridesOffsetArray
using Reactant: Reactant, Ops

using ..MultiRegion: joined, plain

#####
##### The north fold of a tripolar grid on one device, in compiled code. A row beyond the fold is a row of the interior,
##### reversed and shifted by at most one column. The kernels look up the mirror `i′` of every column `i`, which the
##### compiler turns into gathers, and into scatters in the reverse. Slices need neither.
#####

const TracedOffsetArray = StaticStridesOffsetArray{<:Any, 3, <:Any, <:Any, <:Reactant.AnyTracedRArray}

# The indices that a configured kernel is launched over, or `nothing` if its type does not hold them
launch_ranges(kernel!) = launch_ranges(ndrange(kernel!))
launch_ranges(::Type) = nothing
launch_ranges(::Type{StaticSize{S}}) where S = map(n -> 1:n, S)
launch_ranges(::Type{OffsetStaticSize{S}}) where S = S

# The mirror of the column `i` is `mod1(Nx + 1 - i + column_shift, Nx)`
column_shift(::Center, P) = pivot_shift(P)
column_shift(::Face, P) = pivot_shift(P) + 1

# The columns of the fold row that repeat others, and that the fill replaces. They are contiguous.
redundant_columns(::ZBC, Nx, shift) = (columns = findall(i -> i > mod1(Nx + 1 - i + shift, Nx), 1:Nx); first(columns):last(columns))
redundant_columns(::FZBC, Nx, shift) = Nx ÷ 2 + 1 : Nx

# The last row that is mirrored about itself or about the edge north of it, and whether it lies on the fold
fold_row(::ZBC,  ::Center, Ny) = Ny, true
fold_row(::ZBC,  ::Face,   Ny) = Ny, false
fold_row(::FZBC, ::Center, Ny) = Ny, false
fold_row(::FZBC, ::Face,   Ny) = Ny + 1, true

with_sign(a, sign) = sign .* a
with_sign(a, sign::Integer) = isone(sign) ? a : convert(Reactant.unwrapped_eltype(a), sign) .* a

function fill_fold!(c, bc, (ℓx, ℓy, _), grid, ks)
    data = parent(c)
    Nx, Ny, Hy = grid.Nx, grid.Ny, grid.Hy
    west, south, bottom = map(r -> first(r) - 1, axes(c))    # the index `i` of `c` is `i - west` of its parent
    columns(is) = is .- west
    rows(js) = js .- south
    levels = ks .- bottom

    last_row, on_fold = fold_row(bc, ℓy, Ny)
    donors = on_fold ? (last_row-Hy:last_row) : (last_row-Hy+1:last_row)
    mirror = Ops.reverse(plain(data[columns(1:Nx), rows(donors), levels]); dimensions = [1, 2])
    shift = column_shift(ℓx, pivot_type(bc.classification))
    cut = Nx - mod(shift, Nx)
    cut == Nx || (mirror = joined((mirror[cut+1:Nx, :, :], mirror[1:cut, :, :]), 1))
    mirror = with_sign(mirror, bc.condition)

    if on_fold
        replaced = redundant_columns(bc, Nx, shift)
        data[columns(replaced), rows(last_row:last_row), levels] = mirror[replaced, 1:1, :]
        mirror = mirror[:, 2:Hy+1, :]
    end

    data[columns(1:Nx), rows(last_row+1:last_row+Hy), levels] = mirror
    return nothing
end

fill_south!(c, kernel!, ::Union{Nothing, Missing}, loc, grid, is, ks, args...; kwargs...) = nothing
fill_south!(c, kernel!, south, loc, grid, is, ks, args...; kwargs...) =
    fill_halo_event!(c, kernel!, (south, nothing), loc, grid, args...; kwargs...)

function fill_south!(c, kernel!, ::FBC, loc, grid, is, ks, args...; kwargs...)
    is, j, ks = is .- (first(axes(c, 1)) - 1), 2 - first(axes(c, 2)), ks .- (first(axes(c, 3)) - 1)    # `j` is the row 1
    data = parent(c)
    data[is, j-1:j-1, ks] = data[is, j:j, ks]
    return nothing
end

# A field that is a window in x or y does not hold the donors. A split grid has its own fold, see ShardedFold.jl.
function folds_with_slices(c, grid, ranges)
    architecture(grid) isa ReactantState && !isnothing(ranges) || return false
    whole = axes(c, 1) == 1-grid.Hx:grid.Nx+grid.Hx && first(axes(c, 2)) == 1 - grid.Hy
    return whole && first(ranges) == 1:grid.Nx && grid.Ny > 2grid.Hy
end

function BoundaryConditions.fill_halo_event!(c::TracedOffsetArray, kernel!::Kernel, bcs::Tuple{Any, ZBC}, loc, grid, args...; kwargs...)
    ranges = launch_ranges(kernel!)
    if folds_with_slices(c, grid, ranges)
        south, north = bcs
        fill_south!(c, kernel!, south, loc, grid, ranges..., args...; kwargs...)
        fill_fold!(c, north, loc, grid, last(ranges))
    else
        invoke(fill_halo_event!, Tuple{Any, Any, Tuple{Any, Any}, Any, Any, Vararg{Any}}, c, kernel!, bcs, loc, grid, args...; kwargs...)
    end
    return nothing
end

end # module
