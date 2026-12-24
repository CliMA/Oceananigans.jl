module MultiRegion

using Oceananigans: Oceananigans, instantiated_location
using Oceananigans.Architectures: CPU, architecture, on_architecture
using Oceananigans.Grids: Center, Face, OrthogonalSphericalShellGrid, halo_size, immersed_peripheral_node, offset_data,
                           topology
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.MultiRegion: MultiRegionGrid, YinYangGrid, YinYangConnectivity, YinYangInterpolation,
                                YinYangInterpolationTable, YinYangMasks, YinYangPartition, getregion,
                                column_immersed, horizontal_location, immersed_scalar_donor,
                                interpolation_table, _bound_yin_yang_scalar!, _interpolate_unowned_scalar!
using Oceananigans.Utils: KernelParameters, MultiRegionObject, launch!

using KernelAbstractions: @kernel, @index
using Reactant: Reactant, Ops, Sharding, TracedUtils

using ..Architectures: ShardedDistributed
using ..Grids: sharded_z_direction
using ..OceananigansReactantExt: reactant_compile_options

#####
##### Tracing. The element type and the vertical coordinate type of a `MultiRegionGrid` are those of its regions,
##### so they follow from the traced type of the regions.
#####

Reactant.ancestor(T::Type{<:MultiRegionObject}) = T
Reactant.ancestor(x::MultiRegionObject) = x

Base.@nospecializeinfer function Reactant.traced_type_inner(
    @nospecialize(OA::Type{<:MultiRegionGrid}),
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    @nospecialize(runtime)
)
    FT, TX, TY, TZ, CZ, P, C, G, Arch = OA.parameters
    P2 = Reactant.traced_type_inner(P, seen, mode, track_numbers, sharding, runtime)
    C2 = Reactant.traced_type_inner(C, seen, mode, track_numbers, sharding, runtime)
    G2 = Reactant.traced_type_inner(G, seen, mode, track_numbers, sharding, runtime)
    region = fieldtype(fieldtype(G2, :regional_objects), 1)
    return MultiRegionGrid{eltype(region), TX, TY, TZ, fieldtype(region, :z), P2, C2, G2, Arch}
end

#####
##### Sharded Yin-Yang grids: both panels are sharded over the same devices in x and y
#####

include("yin_yang_sharded_interpolation.jl")
include("yin_yang_sharded_exchange.jl")

horizontal_sharding(arch) = Sharding.DimsSharding(arch.connectivity, (1, 2), (:x, :y))

shard_property(arch, a) = a
shard_property(arch, a::AbstractArray) = Reactant.to_rarray(a; sharding = horizontal_sharding(arch))

function shard_panel(arch, panel::OrthogonalSphericalShellGrid)
    TX, TY, TZ = topology(panel)
    replicated = Sharding.Replicated(arch.connectivity)
    properties = (name === :z ? sharded_z_direction(panel.z; sharding = replicated) :
                                shard_property(arch, getfield(panel, name))
                  for name in fieldnames(OrthogonalSphericalShellGrid) if name !== :architecture)
    return OrthogonalSphericalShellGrid{TX, TY, TZ}(arch, properties...)
end

# The arrays of `panel`, halos included, must split evenly over the devices
function shard_interpolation(arch, interpolation, panel)
    Nx, Ny, _ = size(panel)
    Hx, Hy, _ = halo_size(panel)
    Mx, My = Nx + 2Hx, Ny + 2Hy
    px, py, pz = arch.ranks

    pz == 1 && Mx % px == 0 && My % py == 0 ||
        throw(ArgumentError("A $px × $py × $pz partition does not evenly divide the $Mx × $My columns, halos included, " *
                            "of each YinYangGrid panel."))

    return YinYangInterpolation((ShardedInterpolationTable(getfield(interpolation, name), (Mx, My), (Hx, Hy), (px, py))
                                 for name in fieldnames(YinYangInterpolation))...)
end

Oceananigans.MultiRegion.YinYangGrid(arch::ShardedDistributed, FT::DataType = Oceananigans.defaults.FloatType; kwargs...) =
    on_architecture(arch, YinYangGrid(CPU(), FT; kwargs...))

const HostYinYangGrid = MultiRegionGrid{<:Any, <:Any, <:Any, <:Any, <:Any, <:YinYangPartition, <:Any, <:Any, CPU}

function Oceananigans.Architectures.on_architecture(arch::ShardedDistributed, grid::HostYinYangGrid)
    c = grid.connectivity
    panel = getregion(grid, 1)
    masks = YinYangMasks(shard_property(arch, c.masks.cell_weights))
    connectivity = YinYangConnectivity(c.overlap, c.core_size, c.stencil_width, masks,
                                       shard_interpolation(arch, c.interpolation, panel),
                                       shard_interpolation(arch, c.unowned_interpolation, panel))
    panels = MultiRegionObject(Tuple(shard_panel(arch, getregion(grid, r)) for r in 1:2))
    return MultiRegionGrid{eltype(grid), topology(grid)..., typeof(getregion(panels, 1).z)}(arch, YinYangPartition(), connectivity, panels)
end

end # module
