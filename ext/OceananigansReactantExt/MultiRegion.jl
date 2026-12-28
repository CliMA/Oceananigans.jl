module MultiRegion

using Oceananigans: Oceananigans
using Oceananigans.Architectures: CPU
using Oceananigans.Grids: OrthogonalSphericalShellGrid, topology
using Oceananigans.MultiRegion: MultiRegionGrid, YinYangGrid, YinYangConnectivity, YinYangInterpolation,
                                YinYangInterpolationTable, YinYangMasks, YinYangPartition, map_table
using Oceananigans.Utils: MultiRegionObject, getregion
using Reactant: Reactant, Sharding

using ..Architectures: ShardedDistributed
using ..Grids: sharded_z_direction

#####
##### Tracing. The element type and the vertical coordinate type of a `MultiRegionGrid` are those of its regions,
##### so they follow from the traced type of the regions.
#####

# The regions are separate arrays, so there is no single parent array
Reactant.ancestor(T::Type{<:MultiRegionObject}) = T
Reactant.ancestor(object::MultiRegionObject) = object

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
##### Sharded Yin-Yang grids: both panels are sharded over the same devices in x and y. The interpolation tables
##### are replicated.
#####

replicate(arch, a::NamedTuple) = map(x -> replicate(arch, x), a)
replicate(arch, a::AbstractArray) = Reactant.to_rarray(a; sharding = Sharding.Replicated(arch.connectivity))
replicate(arch, table::YinYangInterpolationTable) = map_table(x -> replicate(arch, x), table)
replicate(arch, t::YinYangInterpolation) =
    YinYangInterpolation((replicate(arch, getfield(t, name)) for name in fieldnames(YinYangInterpolation))...)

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

function Oceananigans.MultiRegion.YinYangGrid(arch::ShardedDistributed,
                                              FT::DataType = Oceananigans.defaults.FloatType; kwargs...)
    grid = YinYangGrid(CPU(), FT; kwargs...)
    c = grid.connectivity
    masks = YinYangMasks(shard_property(arch, c.masks.cell_weights))
    connectivity = YinYangConnectivity(c.overlap, c.core_size, c.stencil_width, masks,
                                       replicate(arch, c.interpolation), replicate(arch, c.dependent_interpolation))
    panels = MultiRegionObject(Tuple(shard_panel(arch, getregion(grid, r)) for r in 1:2))
    return MultiRegionGrid{FT, topology(grid)..., typeof(getregion(panels, 1).z)}(arch, YinYangPartition(), connectivity, panels)
end

end # module
