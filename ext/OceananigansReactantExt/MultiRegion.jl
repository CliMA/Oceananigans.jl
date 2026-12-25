module MultiRegion

using Oceananigans: Oceananigans, instantiated_location
using Oceananigans.Architectures: CPU, ReactantState, architecture, on_architecture
using Oceananigans.Fields: Field
using Oceananigans.Grids: Center, Face, OrthogonalSphericalShellGrid, halo_size, immersed_peripheral_node, offset_data,
                           topology
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.MultiRegion: MultiRegionGrid, YinYangGrid, YinYangConnectivity, YinYangInterpolation,
                                YinYangInterpolationTable, YinYangMasks, YinYangPartition, getregion,
                                all_levels, column_immersed, fill_yin_yang_vertical_halos!, horizontal_location,
                                immersed_scalar_donor, interior_levels, interpolation_table, seam_fields, seam_halos,
                                unowned_node_interpolation, without_boundary_conditions, yin_yang_interpolation,
                                _bound_yin_yang_scalar!, _interpolate_unowned_scalar!, _interpolate_yin_yang_scalar!
using Oceananigans.Utils: KernelParameters, MultiRegionObject, launch!

using KernelAbstractions: @kernel, @index
using Reactant: Reactant, Ops, Sharding, TracedUtils

using ..Architectures: ShardedDistributed, TransposedMesh, device_mesh, horizontal_sharding, replicated, transposed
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
##### Sharded Yin-Yang grids. Yin is split along the axes `(:x, :y)` of the mesh of devices. Yang is split along
##### `(:y, :x)` where that leaves fewer donors on other devices than their receivers, and as Yin otherwise.
#####

const ShardedYinYangPanels = MultiRegionGrid{<:Any, <:Any, <:Any, <:Any, <:Any, <:YinYangPartition, <:Any, <:Any, <:ShardedDistributed}
const ShardedYinYangGrid = Union{ShardedYinYangPanels,
                                 ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:ShardedYinYangPanels}}

include("yin_yang_sharded_interpolation.jl")
include("yin_yang_sharded_exchange.jl")
include("yin_yang_traced_interpolation.jl")

shard_property(arch, a) = a
shard_property(arch, a::AbstractArray) = Reactant.to_rarray(a; sharding = horizontal_sharding(arch))

function shard_panel(arch, panel::OrthogonalSphericalShellGrid)
    TX, TY, TZ = topology(panel)
    properties = (name === :z ? sharded_z_direction(panel.z; sharding = replicated(arch)) :
                                shard_property(arch, getfield(panel, name))
                  for name in fieldnames(OrthogonalSphericalShellGrid) if name !== :architecture)
    return OrthogonalSphericalShellGrid{TX, TY, TZ}(arch, properties...)
end

# The architecture of each panel
function panel_architectures(arch, connectivity, panel)
    halo = halo_size(panel)[1:2]
    sent(archs) = sum(donors_on_other_devices(table, map(a -> PanelTiling(a, panel), archs), halo)
                      for interpolation in (connectivity.interpolation, connectivity.unowned_interpolation)
                      for table in tables(interpolation))

    Mx, My = size(panel)[1:2] .+ 2 .* halo
    px, py, _ = arch.ranks
    transposable = Mx % py == 0 && My % px == 0
    return transposable && sent((arch, transposed(arch))) < sent((arch, arch)) ? (arch, transposed(arch)) : (arch, arch)
end

Oceananigans.MultiRegion.YinYangGrid(arch::ShardedDistributed, FT::DataType = Oceananigans.defaults.FloatType; kwargs...) =
    on_architecture(arch, YinYangGrid(CPU(), FT; kwargs...))

const HostYinYangGrid = MultiRegionGrid{<:Any, <:Any, <:Any, <:Any, <:Any, <:YinYangPartition, <:Any, <:Any, CPU}

function Oceananigans.Architectures.on_architecture(arch::ShardedDistributed, grid::HostYinYangGrid)
    c = grid.connectivity
    panel = getregion(grid, 1)
    halo = halo_size(panel)[1:2]
    archs = panel_architectures(arch, c, panel)
    tilings = map(a -> PanelTiling(a, panel), archs)

    # Each panel has the weights of its cells on its own devices
    masks = YinYangMasks(MultiRegionObject(map(a -> shard_property(a, c.masks.cell_weights), archs)))
    interpolations = shard_interpolations((c.interpolation, c.unowned_interpolation), tilings, halo, device_mesh(arch))
    connectivity = YinYangConnectivity(c.overlap, c.core_size, c.stencil_width, masks, interpolations...)
    panels = MultiRegionObject(Tuple(shard_panel(archs[r], getregion(grid, r)) for r in 1:2))
    return MultiRegionGrid{eltype(grid), topology(grid)..., typeof(getregion(panels, 1).z)}(arch, YinYangPartition(), connectivity, panels)
end

end # module
