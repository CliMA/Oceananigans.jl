module MultiRegion

export MultiRegionGrid, MultiRegionField
export XPartition, YPartition, Connectivity
export CubedSpherePartition, ConformalCubedSphereGrid, CubedSphereField
export Circumcentric, save_cubed_sphere_grid
export YinYangGrid, YinYangConservationFixer, owned_weights

using Adapt: Adapt, adapt
using DocStringExtensions: TYPEDFIELDS
using KernelAbstractions: KernelAbstractions as KA
using KernelAbstractions: @kernel, @index
using OffsetArrays: OffsetArrays, AbstractOffsetArray

using Oceananigans: Oceananigans
using Oceananigans.Architectures: AbstractArchitecture, AbstractSerialArchitecture, CPU, architecture
using Oceananigans.BoundaryConditions: BoundaryConditions, East, North, South, SouthAndNorth, West, WestAndEast,
                                       fill_halo_regions!
using Oceananigans.DistributedComputations: DistributedComputations, insert_connected_topology
using Oceananigans.Fields: Field, location
using Oceananigans.Grids: Grids, AbstractGrid, AbstractUnderlyingGrid, BoundarySide, Bounded, Center, Connected, Face,
                          OrthogonalSphericalShellGrid, Periodic, TwoSided, halo_size, on_architecture
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Utils: KernelParameters, Iterate, MultiRegionObject, Reference, StaticStridesOffsetArray, Utils,
                          @apply_regionally, @regional, apply_regionally!, construct_regionally, isregional, getregion, _getregion, regions, prettysummary, SIGNATURES, TYPEDSIGNATURES

abstract type AbstractMultiRegionGrid{FT, TX, TY, TZ, Arch, SZ} <: AbstractGrid{FT, TX, TY, TZ, Arch, SZ} end

abstract type AbstractPartition end

abstract type AbstractConnectivity end

struct XPartition{N} <: AbstractPartition
    div :: N

    function XPartition(sizes)
        div = length(sizes) > 1 && allequal(sizes) ? length(sizes) : sizes

        return new{typeof(div)}(div)
    end
end

struct YPartition{N} <: AbstractPartition
    div :: N

    function YPartition(sizes)
        div = length(sizes) > 1 && allequal(sizes) ? length(sizes) : sizes

        return new{typeof(div)}(div)
    end
end

include("multi_region_utils.jl")
include("multi_region_connectivity.jl")
include("x_partitions.jl")
include("y_partitions.jl")
include("cubed_sphere_partitions.jl")
include("cubed_sphere_connectivity.jl")
include("yin_yang_masks.jl")
include("yin_yang_interpolation.jl")
include("multi_region_grid.jl")
include("cubed_sphere_grid.jl")
include("cubed_sphere_field.jl")
include("cubed_sphere_boundary_conditions.jl")
include("yin_yang_grid.jl")
include("yin_yang_halo_reconstruction.jl")
include("yin_yang_remapping.jl")
include("multi_region_field.jl")
include("multi_region_abstract_operations.jl")
include("multi_region_boundary_conditions.jl")
include("multi_region_reductions.jl")
include("yin_yang_reductions.jl")
include("multi_region_models.jl")
include("yin_yang_conservation_fixers.jl")
include("multi_region_output_writers.jl")
include("cubed_sphere_corner_vorticity.jl")
export CubedSphereCornerVorticity, update_corner_vorticity!
include("cubed_sphere_covariant_operators.jl")
include("cubed_sphere_covariant_shallow_water.jl")
include("cubed_sphere_kinetic_energy.jl")
include("cubed_sphere_vortex_force.jl")
include("cubed_sphere_vector_invariant.jl")

end #module
