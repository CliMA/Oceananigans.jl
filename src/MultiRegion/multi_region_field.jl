using Oceananigans.AbstractOperations: AbstractOperation, compute_computed_field!
using Oceananigans.BoundaryConditions: FieldBoundaryConditions, MCBC, NoFluxBoundaryCondition, default_auxiliary_bc,
                                       regularize_field_boundary_conditions
using Oceananigans.Diagnostics: Diagnostics, hasnan
using Oceananigans.DistributedComputations: reconstruct_global_field
using Oceananigans.Fields: FunctionField, AbstractField, ZeroField, Scan, compute!, compute_at!, data_summary,
                           Fields, indices, instantiated_location, interior, set!, validate_indices
using Oceananigans.Grids: xnodes, ynodes
using Oceananigans.Operators: assumed_field_location
using Oceananigans.OutputWriters: output_indices

using Base: @propagate_inbounds

# Field and FunctionField (both fields with "grids attached")
const MultiRegionField{LX, LY, LZ, O} = Field{LX, LY, LZ, O, <:MultiRegionGrids} where {LX, LY, LZ, O}
const MultiRegionComputedField{LX, LY, LZ, O} = Field{LX, LY, LZ, <:Union{AbstractOperation, FunctionField}, <:MultiRegionGrids} where {LX, LY, LZ}
const MultiRegionFunctionField{LX, LY, LZ, C, P, F} = FunctionField{LX, LY, LZ, C, P, F, <:MultiRegionGrids} where {LX, LY, LZ, C, P, F}
const MultiRegionScannedField{LX, LY, LZ} = Field{LX, LY, LZ, <:Scan, <:MultiRegionGrids} where {LX, LY, LZ}

const GriddedMultiRegionField = Union{MultiRegionField, MultiRegionFunctionField}

# A multi-region field holds one buffer per region rather than wrapping a single one, so it is its own ancestor
Adapt.parent_type(T::Type{<:MultiRegionField}) = T

# Utils
Base.size(f::GriddedMultiRegionField) = size(getregion(f, 1))
Fields.axes_indices(f::AbstractField{<:Any, <:Any, <:Any, <:MultiRegionGrids}) = getregion(something(indices(f), (:, :, :)), 1)
Base.:(==)(a::MultiRegionField, b::MultiRegionField) = all(construct_regionally(==, a, b).regional_objects)
@inline Utils.isregional(f::GriddedMultiRegionField) = true
@inline Utils.regions(f::GriddedMultiRegionField) = regions(f.grid)

@inline Utils.getregion(f::MultiRegionFunctionField{LX, LY, LZ}, r) where {LX, LY, LZ} =
    FunctionField{LX, LY, LZ}(_getregion(f.func, r),
                              _getregion(f.grid, r),
                              clock = _getregion(f.clock, r),
                              parameters = _getregion(f.parameters, r))

@inline Utils.getregion(f::MultiRegionField{LX, LY, LZ}, r) where {LX, LY, LZ} =
    Field{LX, LY, LZ}(_getregion(f.grid, r),
                      _getregion(f.data, r),
                      _getregion(f.boundary_conditions, r),
                      _getregion(f.indices, r),
                      _getregion(f.operand, r),
                      _getregion(f.status, r),
                      _getregion(f.communication_buffers, r))

@inline Utils._getregion(f::MultiRegionFunctionField{LX, LY, LZ}, r) where {LX, LY, LZ} =
    FunctionField{LX, LY, LZ}(getregion(f.func, r),
                              getregion(f.grid, r),
                              clock = getregion(f.clock, r),
                              parameters = getregion(f.parameters, r))

@inline Utils._getregion(f::MultiRegionField{LX, LY, LZ}, r) where {LX, LY, LZ} =
    Field{LX, LY, LZ}(getregion(f.grid, r),
                      getregion(f.data, r),
                      getregion(f.boundary_conditions, r),
                      getregion(f.indices, r),
                      getregion(f.operand, r),
                      getregion(f.status, r),
                      getregion(f.communication_buffers, r))

"""
$(TYPEDSIGNATURES)

Reconstruct a global field from `mrf::MultiRegionField` on the `CPU`.
"""
function DistributedComputations.reconstruct_global_field(mrf::MultiRegionField)

    # TODO: Reconstruct global field on the architecture of the grid. Use on_architecture to switch from GPU to CPU.
    global_grid  = on_architecture(CPU(), reconstruct_global_grid(mrf.grid))
    indices      = reconstruct_global_indices(mrf.indices, mrf.grid.partition, size(global_grid))
    global_field = Field(instantiated_location(mrf), global_grid; indices)

    data = construct_regionally(interior, mrf)
    data = construct_regionally(Array, data)
    compact_data!(global_field, global_grid, data, mrf.grid.partition)

    fill_halo_regions!(global_field)
    return global_field
end

function reconstruct_global_indices(indices, p::XPartition, N)
    idx1 = getregion(indices, 1)[1]
    idxl = getregion(indices, length(p))[1]

    if idx1 == Colon() && idxl == Colon()
        idx_x = Colon()
    else
        idx_x = UnitRange(idx1 == Colon() ? 1 : first(idx1), idxl == Colon() ? N[1] : last(idxl))
    end

    idx_y = getregion(indices, 1)[2]
    idx_z = getregion(indices, 1)[3]

    return (idx_x, idx_y, idx_z)
end

function reconstruct_global_indices(indices, p::YPartition, N)
    idx1 = getregion(indices, 1)[2]
    idxl = getregion(indices, length(p))[2]

    if idx1 == Colon() && idxl == Colon()
        idx_y = Colon()
    else
        idx_y = UnitRange(idx1 == Colon() ? 1 : first(idx1), idxl == Colon() ? N[2] : last(idxl))
    end

    idx_x = getregion(indices, 1)[1]
    idx_z = getregion(indices, 1)[3]

    return (idx_x, idx_y, idx_z)
end

## Functions applied regionally
Fields.set!(mrf::MultiRegionField, v)  = apply_regionally!(set!,  mrf, v)
Base.fill!(mrf::MultiRegionField, v) = apply_regionally!(fill!, mrf, v)

Fields.set!(mrf::MultiRegionField, a::Number)  = apply_regionally!(set!,  mrf, a)
Base.fill!(mrf::MultiRegionField, a::Number) = apply_regionally!(fill!, mrf, a)

Fields.set!(mrf::MultiRegionField, f::Function, args...) = apply_regionally!(set!, mrf, f)
Fields.set!(mrf::MultiRegionField, a::Union{Array, AbstractOffsetArray}) = apply_regionally!(set!, mrf, a)
Fields.set!(mrf::MultiRegionField, v::Field) = apply_regionally!(set!, mrf, v)
Fields.set!(mrf::MultiRegionField, z::ZeroField) = apply_regionally!(set!, mrf, z)
Fields.set!(::MultiRegionField, ::Nothing) = nothing
Fields.compute!(mrf::GriddedMultiRegionField, time=nothing) = apply_regionally!(compute!, mrf, time)
Fields.compute!(mrf::MultiRegionScannedField, time=nothing) = apply_regionally!(compute!, mrf, time)

# Disambiguation (same as computed_field.jl:64)
function Fields.compute!(comp::MultiRegionComputedField, time=nothing)
    # First compute `dependencies`:
    compute_at!(comp.operand, time)

    # Now perform the primary computation
    @apply_regionally compute_computed_field!(comp)

    fill_halo_regions!(comp)

    return comp
end

function Fields.interior(mrf::MultiRegionField)
    @apply_regionally interior_mrf = interior(mrf)
    return interior_mrf
end

function Fields.interior(mrf::MultiRegionField, I...)
    @apply_regionally interior_mrf = interior(mrf, I...)
    return interior_mrf
end

@inline Diagnostics.hasnan(field::MultiRegionField) = any(construct_regionally(hasnan, field).regional_objects)

Fields.validate_indices(indices, loc, mrg::MultiRegionGrids) =
    construct_regionally(validate_indices, indices, loc, mrg.region_grids)

Fields.communication_buffers(grid::MultiRegionGrid, data, bcs) = construct_regionally(regional_buffers, grid, data, bcs)

# A region exchanges one whole halo strip on every side that communicates with another region
function regional_buffers(grid, data, bcs)
    arch = architecture(grid)
    Hx, Hy, _ = halo_size(grid)
    Tx, Ty, Tz = size(parent(data))
    FT = eltype(data)

    strip_buffers(bc, nx, ny) = bc isa MCBC ? (send = zeros(arch, FT, nx, ny, Tz), recv = zeros(arch, FT, nx, ny, Tz)) : nothing

    west  = strip_buffers(bcs.west,  Hx, Ty)
    east  = strip_buffers(bcs.east,  Hx, Ty)
    south = strip_buffers(bcs.south, Tx, Hy)
    north = strip_buffers(bcs.north, Tx, Hy)

    return (; west, east, south, north)
end

Fields.communication_buffers(grid::MultiRegionGrid, data, ::Nothing) = nothing
Fields.communication_buffers(grid::MultiRegionGrid, data, ::Missing) = nothing

# Yin-Yang halos are interpolated from the other panel's data without buffers
Fields.communication_buffers(grid::YinYangGrid, data, ::MultiRegionObject) = nothing

function BoundaryConditions.regularize_field_boundary_conditions(bcs::FieldBoundaryConditions,
                                                                 mrg::MultiRegionGrids,
                                                                 field_name::Symbol,
                                                                 prognostic_field_name=nothing)

  reg_bcs = regularize_field_boundary_conditions(bcs, mrg.region_grids[1], field_name, prognostic_field_name)
  loc = assumed_field_location(field_name)

  return FieldBoundaryConditions(mrg, loc; west = reg_bcs.west,
                                           east = reg_bcs.east,
                                           south = reg_bcs.south,
                                           north = reg_bcs.north,
                                           bottom = reg_bcs.bottom,
                                           top = reg_bcs.top,
                                           immersed = reg_bcs.immersed)
end

BoundaryConditions.regularize_field_boundary_conditions(bcs::MultiRegionObject, mrg::MultiRegionGrids, field_name::Symbol, prognostic_field_name=nothing) =
    construct_regionally(regularize_field_boundary_conditions, bcs, mrg, field_name, prognostic_field_name)

function inject_regional_bcs(grid, connectivity, loc, indices;
                             west = default_auxiliary_bc(grid, Val(:west), loc),
                             east = default_auxiliary_bc(grid, Val(:east), loc),
                             south = default_auxiliary_bc(grid, Val(:south), loc),
                             north = default_auxiliary_bc(grid, Val(:north), loc),
                             bottom = default_auxiliary_bc(grid, Val(:bottom),loc),
                             top = default_auxiliary_bc(grid, Val(:top), loc),
                             immersed = NoFluxBoundaryCondition())

    west  =  inject_west_boundary(connectivity, west)
    east  =  inject_east_boundary(connectivity, east)
    south = inject_south_boundary(connectivity, south)
    north = inject_north_boundary(connectivity, north)

    return FieldBoundaryConditions(indices, west, east, south, north, bottom, top, immersed)
end

Base.show(io::IO, field::MultiRegionScannedField) = show_multi_region_field(io, field)
Base.show(io::IO, field::MultiRegionField) = show_multi_region_field(io, field)

function show_multi_region_field(io::IO, field::MultiRegionField)
    bcs = getregion(field, 1).boundary_conditions

    prefix =
        string("$(summary(field))\n",
                "├── grid: ", summary(field.grid), "\n",
                "├── boundary conditions: ", summary(bcs), "\n")
    middle = isnothing(field.operand) ? "" :
        string("├── operand: ", summary(field.operand), "\n",
                "├── status: ", summary(field.status), "\n")

    suffix = string("└── data: ", summary(field.data), "\n",
                    "    └── ", data_summary(field))

    print(io, prefix, middle, suffix)
end

Grids.xnodes(ψ::AbstractField{<:Any, <:Any, <:Any, <:OrthogonalSphericalShellGrid}) = xnodes((location(ψ, 1), location(ψ, 2)), ψ.grid)
Grids.ynodes(ψ::AbstractField{<:Any, <:Any, <:Any, <:OrthogonalSphericalShellGrid}) = ynodes((location(ψ, 1), location(ψ, 2)), ψ.grid)

# Convenience
@propagate_inbounds Base.getindex(mrf::MultiRegionField, r::Int) = getregion(mrf, r)
@propagate_inbounds Base.lastindex(mrf::MultiRegionField) = lastindex(mrf.grid)
