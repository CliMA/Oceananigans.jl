module MultiRegion

using Oceananigans: Oceananigans, instantiated_location
using Oceananigans.Architectures: CPU, ReactantState, architecture, on_architecture
using Oceananigans.BoundaryConditions: needs_halo_fill_args
using Oceananigans.Fields: Field
using Oceananigans.Grids: Grids, Center, Face, halo_size, immersed_peripheral_node, offset_data,
                           topology, with_halo
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.MultiRegion: MultiRegionGrid, YinYangGrid, YinYangConnectivity, YinYangInterpolation,
                                YinYangInterpolationTable, YinYangMasks, YinYangPartition, getregion,
                                all_levels, column_immersed, fill_yin_yang_vertical_halos!, horizontal_location,
                                immersed_scalar_donor, interior_levels, interpolation_table, seam_fields, seam_halos,
                                unowned_node_interpolation, without_boundary_conditions, yin_yang_interpolation,
                                yin_yang_panel_face_coordinates,
                                _bound_yin_yang_scalar!, _interpolate_unowned_scalar!, _interpolate_yin_yang_scalar!
using Oceananigans.Utils: KernelParameters, MultiRegionObject, launch!

using KernelAbstractions: @kernel, @index
using Reactant: Reactant, MLIR, Ops, Sharding, TracedRArray, TracedUtils

using ..Architectures: ShardedDistributed, TransposedMesh, device_mesh, horizontal_sharding, replicated, transposed
using ..Grids: shard_property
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

include("yin_yang_donor_routes.jl")
include("yin_yang_sharded_interpolation.jl")
include("yin_yang_sharded_exchange.jl")
include("yin_yang_traced_interpolation.jl")

"""
    SameLayout()

Both panels of a sharded `YinYangGrid` split their arrays over the devices in the same way.
"""
struct SameLayout end

"""
    CheapestLayout()

The Yang panel of a sharded `YinYangGrid` splits its arrays along the other axes of the device mesh when the exchange
between the panels then sends fewer donors between devices. A compiled time step
can then send whole tiles of masks between devices that are not neighbors, with an all-to-all if `Rx != Ry`, because the
compiler keeps one copy of a mask that is the same on both panels.
"""
struct CheapestLayout end

# The architecture of each panel
panel_architectures(::SameLayout, arch, connectivity, panel) = (arch, arch)

function panel_architectures(::CheapestLayout, arch, connectivity, panel)
    halo = halo_size(panel)[1:2]
    sent(archs) = sum(donors_on_other_devices(table, map(a -> PanelTiling(a, panel), archs), halo)
                      for interpolation in (connectivity.interpolation, connectivity.unowned_interpolation)
                      for table in tables(interpolation))

    Mx, My = size(panel)[1:2] .+ 2 .* halo
    px, py, _ = arch.ranks
    transposable = Mx % py == 0 && My % px == 0
    return transposable && sent((arch, transposed(arch))) < sent((arch, arch)) ? (arch, transposed(arch)) : (arch, arch)
end

# The layout of another sharded grid
panel_architectures(grid::ShardedYinYangPanels, arch, connectivity, panel) = ntuple(r -> architecture(getregion(grid, r)), 2)

function Grids.with_halo(new_halo, grid::ShardedYinYangPanels)
    host_grid = with_halo(new_halo, on_architecture(CPU(), grid))
    return on_architecture(architecture(grid), host_grid; layout = grid, communication = communication(donor_route(grid)))
end

Oceananigans.MultiRegion.YinYangGrid(arch::ShardedDistributed, FT::DataType = Oceananigans.defaults.FloatType;
                                     layout = SameLayout(), communication = AllToAll(), kwargs...) =
    on_architecture(arch, YinYangGrid(CPU(), FT; kwargs...); layout, communication)

const HostYinYangGrid = MultiRegionGrid{<:Any, <:Any, <:Any, <:Any, <:Any, <:YinYangPartition, <:Any, <:Any, CPU}

function Oceananigans.Architectures.on_architecture(arch::ShardedDistributed, grid::HostYinYangGrid;
                                                       layout = SameLayout(), communication = AllToAll())
    c = grid.connectivity
    panel = getregion(grid, 1)
    halo = halo_size(panel)[1:2]
    archs = panel_architectures(layout, arch, c, panel)
    tilings = map(a -> PanelTiling(a, panel), archs)

    # Each panel has the weights of its cells on its own devices
    masks = YinYangMasks(MultiRegionObject(map(a -> shard_property(a, c.masks.cell_weights), archs)))
    interpolations = shard_interpolations((c.interpolation, c.unowned_interpolation), tilings, halo, device_mesh(arch), communication)
    connectivity = YinYangConnectivity(c.overlap, c.core_size, c.stencil_width, masks, interpolations...)
    panels = MultiRegionObject(Tuple(on_architecture(archs[r], getregion(grid, r)) for r in 1:2))
    return MultiRegionGrid{eltype(grid), topology(grid)..., typeof(getregion(panels, 1).z)}(arch, YinYangPartition(), connectivity, panels)
end

# The interpolation tables of a sharded grid are divided over its devices: the host grid computes its own
function Oceananigans.Architectures.on_architecture(arch::CPU, grid::ShardedYinYangPanels)
    c = grid.connectivity
    FT = eltype(grid)
    panels = on_architecture(arch, grid.region_grids)
    panel = getregion(panels, 1)
    faces = yin_yang_panel_face_coordinates(c.core_size, c.overlap)
    interpolation = YinYangInterpolation(arch, FT, faces, halo_size(panel)[1:2], c.stencil_width)
    unowned_interpolation = unowned_node_interpolation(arch, FT, faces, c.stencil_width)
    connectivity = YinYangConnectivity(c.overlap, c.core_size, c.stencil_width, on_architecture(arch, c.masks),
                                       interpolation, unowned_interpolation)
    return MultiRegionGrid{FT, topology(grid)..., typeof(panel.z)}(arch, YinYangPartition(), connectivity, panels)
end

end # module
