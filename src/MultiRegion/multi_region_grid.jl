using Oceananigans.BoundaryConditions: FieldBoundaryConditions
using Oceananigans.DistributedComputations: reconstruct_global_grid
using Oceananigans.Grids: RectilinearGrid, LatitudeLongitudeGrid, metrics_precomputed,
                          pop_flat_elements, grid_name, new_data, halo_size, with_halo,
                          minimum_xspacing, minimum_yspacing, minimum_zspacing
using Oceananigans.ImmersedBoundaries: GridFittedBottom, PartialCellBottom, GridFittedBoundary,
                                       height_field, set_bottom_height!
using Oceananigans.Models: PrescribedVelocityFields
using Oceananigans.Models.HydrostaticFreeSurfaceModels: HydrostaticFreeSurfaceModels
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: SplitExplicitFreeSurfaces,
                                                                                  SplitExplicitFreeSurface,
                                                                                  FixedSubstepNumber,
                                                                                  FixedTimeStepSize,
                                                                                  materialize_kernel_parameters

mutable struct MultiRegionGrid{FT, TX, TY, TZ, CZ, P, C, G, Arch <: AbstractSerialArchitecture, R} <: AbstractUnderlyingGrid{FT, TX, TY, TZ, CZ, Arch, Nothing}
    const architecture :: Arch
    const partition :: P
    const connectivity :: C
    const region_grids :: G
    const region_grid_references :: R # one for each region, shared by the fields on that region

    function MultiRegionGrid{FT, TX, TY, TZ, CZ}(arch::A, partition::P, connectivity::C, region_grids::G) where {FT, TX, TY, TZ, CZ, P, C, G, A <: AbstractSerialArchitecture}
        references = map(grid_reference, Tuple(region_grids.regional_objects))
        R = typeof(references)
        return new{FT, TX, TY, TZ, CZ, P, C, G, A, R}(arch, partition, connectivity, region_grids, references)
    end
end

const ImmersedMultiRegionGrid{FT, TX, TY, TZ} = ImmersedBoundaryGrid{FT, TX, TY, TZ, <:MultiRegionGrid, <:Any, <:Any, <:Any, <:AbstractSerialArchitecture}

const MultiRegionGrids{FT, TX, TY, TZ} = Union{MultiRegionGrid{FT, TX, TY, TZ}, ImmersedMultiRegionGrid{FT, TX, TY, TZ}}

@inline Utils.isregional(mrg::MultiRegionGrids) = true
@inline Utils.regions(mrg::MultiRegionGrids) = 1:length(mrg.region_grids)

@inline  Utils.getregion(mrg::MultiRegionGrid, r) = _getregion(mrg.region_grids, r)
@inline Utils._getregion(mrg::MultiRegionGrid, r) =  getregion(mrg.region_grids, r)

# The reference to a region's grid that the fields on that region share.
# Other multi-region grids have none, and return the region's grid. The two methods alternate like `getregion` and `_getregion`.
@inline  region_grid_reference(mrg::MultiRegionGrid, r) = mrg.region_grid_references[r]
@inline _region_grid_reference(mrg::MultiRegionGrid, r) = mrg.region_grid_references[r]
@inline  region_grid_reference(grid, r) =  getregion(grid, r)
@inline _region_grid_reference(grid, r) = _getregion(grid, r)

# Convenience
@inline Base.getindex(mrg::MultiRegionGrids, r::Int) = getregion(mrg, r)
@inline Base.first(mrg::MultiRegionGrids) = mrg[1]
@inline Base.lastindex(mrg::MultiRegionGrids) = length(mrg)
number_of_regions(mrg::MultiRegionGrids) = lastindex(mrg)

Grids.minimum_xspacing(grid::MultiRegionGrid) =
    minimum(minimum_xspacing(grid[r]) for r in 1:number_of_regions(grid))

Grids.minimum_yspacing(grid::MultiRegionGrid) =
    minimum(minimum_yspacing(grid[r]) for r in 1:number_of_regions(grid))

Grids.minimum_zspacing(grid::MultiRegionGrid) =
    minimum(minimum_zspacing(grid[r]) for r in 1:number_of_regions(grid))

Grids.minimum_xspacing(grid::MultiRegionGrid, ℓx, ℓy, ℓz) =
    minimum(minimum_xspacing(grid[r], ℓx, ℓy, ℓz) for r in 1:number_of_regions(grid))

Grids.minimum_yspacing(grid::MultiRegionGrid, ℓx, ℓy, ℓz) =
    minimum(minimum_yspacing(grid[r], ℓx, ℓy, ℓz) for r in 1:number_of_regions(grid))

Grids.minimum_zspacing(grid::MultiRegionGrid, ℓx, ℓy, ℓz) =
    minimum(minimum_zspacing(grid[r], ℓx, ℓy, ℓz) for r in 1:number_of_regions(grid))

@inline Base.length(mrg::MultiRegionGrid)         = Base.length(mrg.region_grids)
@inline Base.length(mrg::ImmersedMultiRegionGrid) = Base.length(mrg.underlying_grid.region_grids)

# the default free surface solver; see Models.HydrostaticFreeSurfaceModels
HydrostaticFreeSurfaceModels.default_free_surface(grid::MultiRegionGrid; gravitational_acceleration=Oceananigans.defaults.gravitational_acceleration) =
    SplitExplicitFreeSurface(; substeps=50, gravitational_acceleration)

BoundaryConditions.FieldBoundaryConditions(mrg::MultiRegionGrids, loc::Tuple, indices=(:, :, :); kwargs...) =
    construct_regionally(inject_regional_bcs, mrg, mrg.connectivity, Reference(loc), indices; kwargs...)

"""
$(SIGNATURES)

Split a `global_grid` into different regions.

Positional Arguments
====================

- `global_grid`: the grid to be divided into regions.

Keyword Arguments
=================

- `partition`: the partitioning required. The implemented partitioning are `XPartition`
               (division along the ``x`` direction) and `YPartition` (division along
               the ``y`` direction).

Example
=======

```@example multiregion
julia> using Oceananigans

julia> using Oceananigans.MultiRegion: MultiRegionGrid, XPartition

julia> grid = RectilinearGrid(size=(12, 12), extent=(1, 1), topology=(Bounded, Bounded, Flat));

julia> multi_region_grid = MultiRegionGrid(grid, partition = XPartition(4))
```
"""
function MultiRegionGrid(global_grid; partition = XPartition(2))

    @warn "MultiRegion functionalities are experimental: help the development by reporting bugs or non-implemented features!"

    if length(partition) == 1
        return global_grid
    end

    arch = architecture(global_grid)
    connectivity = Connectivity(partition, global_grid)

    global_grid  = on_architecture(CPU(), global_grid)
    local_size   = MultiRegionObject(partition_size(partition, global_grid))
    local_extent = MultiRegionObject(partition_extent(partition, global_grid))
    local_topo   = MultiRegionObject(partition_topology(partition, global_grid))

    global_topo  = topology(global_grid)

    FT = eltype(global_grid)

    args = (Reference(global_grid),
            Reference(arch),
            local_topo,
            local_size,
            local_extent,
            Reference(partition),
            Iterate(1:length(partition)))

    region_grids = construct_regionally(construct_grid, args...)

    # Propagate the vertical coordinate type in the `MultiRegionGrid`
    CZ = typeof(global_grid.z)

    return MultiRegionGrid{FT, global_topo[1], global_topo[2], global_topo[3], CZ}(arch, partition, connectivity, region_grids)
end

function construct_grid(grid::RectilinearGrid, child_arch, topo, size, extent, args...)
    halo = halo_size(grid)
    size = pop_flat_elements(size, topo)
    halo = pop_flat_elements(halo, topo)
    FT   = eltype(grid)

    return RectilinearGrid(child_arch, FT; size = size, halo = halo, topology = topo, extent...)
end

function construct_grid(grid::LatitudeLongitudeGrid, child_arch, topo, size, extent, args...)
    halo = halo_size(grid)
    FT   = eltype(grid)
    lon, lat, z = extent
    return LatitudeLongitudeGrid(child_arch, FT;
                                 size = size, halo = halo, radius = grid.radius,
                                 latitude = lat, longitude = lon, z = z, topology = topo,
                                 precompute_metrics = metrics_precomputed(grid))
end

"""
$(TYPEDSIGNATURES)

Reconstruct the `mrg` global grid associated with the `MultiRegionGrid` on `architecture(mrg)`.
"""
function DistributedComputations.reconstruct_global_grid(mrg::MultiRegionGrid)
    size   = reconstruct_size(mrg, mrg.partition)
    extent = reconstruct_extent(mrg, mrg.partition)
    topo   = topology(mrg)
    return construct_grid(mrg.region_grids[1], architecture(mrg), topo, size, extent)
end

#####
##### `ImmersedMultiRegionGrid` functionalities
#####

function DistributedComputations.reconstruct_global_grid(mrg::ImmersedMultiRegionGrid)
    global_grid     = reconstruct_global_grid(mrg.underlying_grid)
    global_immersed_boundary = reconstruct_global_immersed_boundary(mrg.immersed_boundary, mrg.underlying_grid)
    global_immersed_boundary = on_architecture(architecture(mrg), global_immersed_boundary)

    return ImmersedBoundaryGrid(global_grid, global_immersed_boundary)
end

function reconstruct_global_immersed_boundary(ib::GridFittedBottom, mrg::MultiRegionGrids)
    bottom_field  = height_field(ib.bottom_height, mrg)
    global_bottom = reconstruct_global_field(bottom_field)
    return GridFittedBottom(interior(global_bottom), ib.immersed_condition)
end

function reconstruct_global_immersed_boundary(ib::PartialCellBottom, mrg::MultiRegionGrids)
    bottom_field  = height_field(ib.bottom_height, mrg)
    global_bottom = reconstruct_global_field(bottom_field)
    return PartialCellBottom(interior(global_bottom), ib.minimum_fractional_cell_height)
end

reconstruct_global_immersed_boundary(g::GridFittedBoundary{<:Field}, ::MultiRegionGrids) = GridFittedBoundary(reconstruct_global_field(g.mask))

# The immersed boundary of a connected region is materialized on the whole multi-region grid, so it moves to
# another architecture as it is, without being materialized again on the region alone.
# Distributed local grids also have connected topologies, but every rank must materialize them (with a halo exchange).
const RegionalConnectedTopology = Union{TwoSided{Connected, Connected}, TwoSided{Connected, <:BoundarySide}, TwoSided{<:BoundarySide, Connected}}
const RegionalGrid = Union{RectilinearGrid, LatitudeLongitudeGrid, OrthogonalSphericalShellGrid}

const ImmersedRegionalGrid = Union{ImmersedBoundaryGrid{<:Any, <:RegionalConnectedTopology, <:Any, <:Any, <:RegionalGrid, <:Any, <:Any, <:Any, <:AbstractSerialArchitecture},
                                   ImmersedBoundaryGrid{<:Any, <:Any, <:RegionalConnectedTopology, <:Any, <:RegionalGrid, <:Any, <:Any, <:Any, <:AbstractSerialArchitecture}}

function Oceananigans.Architectures.on_architecture(arch, ibg::ImmersedRegionalGrid)
    underlying_grid = on_architecture(arch, ibg.underlying_grid)
    immersed_boundary = on_architecture(arch, ibg.immersed_boundary)
    TX, TY, TZ = topology(ibg)
    return ImmersedBoundaryGrid{TX, TY, TZ}(underlying_grid, immersed_boundary, nothing, nothing)
end

# On a multi-region grid the stored bottom height is a `MultiRegionObject` of per-region halo-inclusive
# `StaticStridesOffsetArray`s; strip each region's halos before copying (the bare-`AbstractOffsetArray` method does this per region).
Oceananigans.ImmersedBoundaries.set_bottom_height!(bottom_field, bottom_height::MultiRegionObject) =
    @apply_regionally set_bottom_height!(bottom_field, bottom_height)

@inline  Utils.getregion(mrg::ImmersedMultiRegionGrid{FT, TX, TY, TZ}, r) where {FT, TX, TY, TZ} = ImmersedBoundaryGrid{TX, TY, TZ}(_getregion(mrg.underlying_grid, r),
                                                                                                                              _getregion(mrg.immersed_boundary, r),
                                                                                                                              _getregion(mrg.interior_active_cells, r),
                                                                                                                              _getregion(mrg.active_z_columns, r))

@inline Utils._getregion(mrg::ImmersedMultiRegionGrid{FT, TX, TY, TZ}, r) where {FT, TX, TY, TZ} = ImmersedBoundaryGrid{TX, TY, TZ}(getregion(mrg.underlying_grid, r),
                                                                                                                              getregion(mrg.immersed_boundary, r),
                                                                                                                              getregion(mrg.interior_active_cells, r),
                                                                                                                              getregion(mrg.active_z_columns, r))

"""
$(TYPEDSIGNATURES)

Adapt an array `a` to be compatible with a `MultiRegionGrid`.
"""
function multi_region_object_from_array(a::AbstractArray, mrg::MultiRegionGrid)
    local_size = construct_regionally(size, mrg)
    arch = architecture(mrg)
    a  = on_architecture(CPU(), a)
    ma = construct_regionally(partition, a, mrg.partition, local_size, Iterate(1:length(mrg)), arch)
    return ma
end

# Fallback!
multi_region_object_from_array(a::AbstractArray, grid) = on_architecture(architecture(grid), a)

####
#### Utilities for MultiRegionGrid
####

Grids.new_data(::Type{FT}, mrg::MultiRegionGrids, args...) where FT = construct_regionally(new_data, FT, mrg, args...)

# This is kind of annoying but it is necessary to have compatible MultiRegion and Distributed
function Grids.with_halo(new_halo, mrg::MultiRegionGrid)
    partition = mrg.partition
    cpu_mrg   = on_architecture(CPU(), mrg)

    global_grid = reconstruct_global_grid(cpu_mrg)
    new_global  = with_halo(new_halo, global_grid)
    new_global  = on_architecture(architecture(mrg), new_global)

    return MultiRegionGrid(new_global; partition)
end

function Grids.on_architecture(arch, mrg::MultiRegionGrid{FT, TX, TY, TZ, CZ}) where {FT, TX, TY, TZ, CZ}
    arch == architecture(mrg) && return mrg
    new_grids = on_architecture(arch, mrg.region_grids)
    new_connectivity = on_architecture(arch, mrg.connectivity)
    return MultiRegionGrid{FT, TX, TY, TZ, CZ}(arch, mrg.partition, new_connectivity, new_grids)
end

Base.summary(mrg::MultiRegionGrids{FT, TX, TY, TZ}) where {FT, TX, TY, TZ} =
    "MultiRegionGrid{$FT, $(prettysummary(TX)), $(prettysummary(TY)), $(prettysummary(TZ))} with $(summary(mrg.partition)) on $(nameof(typeof(mrg.region_grids[1])))"

function Base.show(io::IO, mrg::MultiRegionGrids{FT}) where FT
    nTX, nTY, nTZ = map(prettysummary, topology(mrg))
    return print(io, "$(grid_name(mrg)){$FT, $nTX, $nTY, $nTZ} partitioned on $(summary(architecture(mrg))): \n",
                     "├── region_grids: $(summary(mrg.region_grids[1])) \n",
                     "├── partition: $(summary(mrg.partition)) \n",
                     "└── connectivity: $(summary(mrg.connectivity))")
end

function Base.:(==)(mrg₁::MultiRegionGrids, mrg₂::MultiRegionGrids)
    #check if grids are of the same type
    vals = construct_regionally(Base.:(==), mrg₁, mrg₂)
    return all(vals.regional_objects)
end

####
#### This works only for homogenous partitioning
####

Base.size(mrg::MultiRegionGrids) = size(getregion(mrg, 1))
Grids.halo_size(mrg::MultiRegionGrids) = halo_size(getregion(mrg, 1))

Base.size(mrg::MultiRegionGrids, loc::Tuple, indices::MultiRegionObject) =
    size(getregion(mrg, 1), loc, getregion(indices, 1))

####
#### Get property for `MultiRegionGrid` (gets the properties of region 1)
#### In general getproperty should never be used as a MultiRegionGrid
#### Should be used only in combination with an @apply_regionally
####

grids(mrg::MultiRegionGrid) = mrg.region_grids

getmultiproperty(mrg::MultiRegionGrid, x::Symbol) = construct_regionally(Base.getproperty, grids(mrg), x)

const MRG = MultiRegionGrid

@inline Base.getproperty(mrg::MRG, property::Symbol)                 = get_multi_property(mrg, Val(property))
@inline get_multi_property(mrg::MRG, ::Val{property}) where property = getproperty(getindex(getfield(mrg, :region_grids), 1), property)
@inline get_multi_property(mrg::MRG, ::Val{:architecture})           = getfield(mrg, :architecture)
@inline get_multi_property(mrg::MRG, ::Val{:partition})              = getfield(mrg, :partition)
@inline get_multi_property(mrg::MRG, ::Val{:connectivity})           = getfield(mrg, :connectivity)
@inline get_multi_property(mrg::MRG, ::Val{:region_grids})           = getfield(mrg, :region_grids)
@inline get_multi_property(mrg::MRG, ::Val{:region_grid_references}) = getfield(mrg, :region_grid_references)

@inline multiregion_split_explicit_halos(old_halos, step_halo, ::XPartition) = (max(step_halo, old_halos[1]), old_halos[2], old_halos[3])
@inline multiregion_split_explicit_halos(old_halos, step_halo, ::YPartition) = (old_halos[1], max(step_halo, old_halos[2]), old_halos[3])

function SplitExplicitFreeSurfaces.maybe_extend_halos(TX, TY, grid::MultiRegionGrids, substepping::FixedSubstepNumber; stages = 1)
    old_halos = halo_size(grid)
    step_halo = stages * length(substepping.averaging_weights) + 2

    new_halos = multiregion_split_explicit_halos(old_halos, step_halo, grid.partition)

    if new_halos == old_halos
        return grid
    else
        return with_halo(new_halos, grid)
    end
end

@inline augmented_kernel_size(grid, ::XPartition) = (size(grid, 1) + 2halo_size(grid)[1]-2, size(grid, 2))
@inline augmented_kernel_size(grid, ::YPartition) = (size(grid, 1), size(grid, 2) + 2halo_size(grid)[2]-2)

@inline augmented_kernel_offsets(grid, ::XPartition) = (-halo_size(grid)[1] + 1, 0)
@inline augmented_kernel_offsets(grid, ::YPartition) = (0, -halo_size(grid)[2] + 1)

function SplitExplicitFreeSurfaces.materialize_kernel_parameters(TX, TY, grid::MultiRegionGrids, substepping::FixedSubstepNumber, strategy)
    @apply_regionally kernel_parameters = materialize_kernel_parameters(TX, TY, grid, grid.partition, substepping)
    return kernel_parameters
end

function SplitExplicitFreeSurfaces.materialize_kernel_parameters(TX, TY, grid::MultiRegionGrids, substepping::FixedTimeStepSize, strategy)
    @apply_regionally kernel_parameters = materialize_kernel_parameters(TX, TY, grid, substepping, strategy)
    return kernel_parameters
end

function SplitExplicitFreeSurfaces.materialize_kernel_parameters(TX, TY, grid, partition::Union{XPartition, YPartition}, ::FixedSubstepNumber)
    kernel_size    = augmented_kernel_size(grid, partition)
    kernel_offsets = augmented_kernel_offsets(grid, partition)

    return KernelParameters(kernel_size, kernel_offsets)
end

materialize_free_surface(::SplitExplicitFreeSurface, ::PrescribedVelocityFields, ::MultiRegionGrids, bcs) = nothing
