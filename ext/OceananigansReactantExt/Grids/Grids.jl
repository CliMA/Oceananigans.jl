module Grids

export constant_with_arch

using Adapt: Adapt
using Reactant: Reactant, ConcreteRArray, Sharding, TracedRArray, XLA
using OffsetArrays: OffsetArrays, OffsetArray

using Oceananigans: Oceananigans
using Oceananigans.Architectures: ReactantState, CPU, on_architecture
using Oceananigans.DistributedComputations: Distributed
using Oceananigans.Grids: AbstractGrid, AbstractUnderlyingGrid, AbstractVerticalCoordinate, StaticVerticalDiscretization, MutableVerticalDiscretization,
                          LatitudeLongitudeGrid, RectilinearGrid, OrthogonalSphericalShellGrid,
                          Face, Flat, Periodic, Bounded, FaceExtendedTopology
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid, GridFittedVerticalBoundaries
using Oceananigans.MultiRegion: MultiRegionGrid
using Oceananigans.OrthogonalSphericalShellGrids: OrthogonalSphericalShellGrids, RotatedLatitudeLongitudeGrid, TripolarGrid
using Oceananigans.Utils: StaticStridesOffsetArray, unparameterized_type

using ..OceananigansReactantExt: OceananigansReactantExt, deconcretize
using ..Architectures: AnyConcreteReactantArray, ShardedDistributed, TransposedMesh, horizontal_sharding, replicated

const ReactantGrid{FT, TX, TY, TZ} = Union{
    AbstractGrid{FT, TX, TY, TZ, <:ReactantState},
    AbstractGrid{FT, TX, TY, TZ, <:Distributed{<:ReactantState}}
}

const ReactantImmersedBoundaryGrid{FT, TX, TY, TZ, G, I, M, S} = Union{
    ImmersedBoundaryGrid{FT, TX, TY, TZ, G, I, M, S, <:ReactantState},
    ImmersedBoundaryGrid{FT, TX, TY, TZ, G, I, M, S, <:Distributed{<:ReactantState}},
}

const ReactantUnderlyingGrid{FT, TX, TY, TZ, CZ} = Union{
    AbstractUnderlyingGrid{FT, TX, TY, TZ, CZ, <:ReactantState},
    AbstractUnderlyingGrid{FT, TX, TY, TZ, CZ, <:Distributed{<:ReactantState}},
}

const ShardedGrid{FT, TX, TY, TZ} = AbstractGrid{FT, TX, TY, TZ, <:ShardedDistributed}

include("serial_grids.jl")
include("sharded_grids.jl")

const ReactantStateLatitudeLongitudeGrid =
    LatitudeLongitudeGrid{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                          <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:ReactantState}

# The generic `==(::AbstractGrid, ::AbstractGrid)` compares node *values*
# (`x1 == x2 && ...`). On a LatitudeLongitudeGrid the coordinate arrays are
# materialized, so under Reactant they are traced/concrete arrays and that
# comparison yields a `TracedRNumber{Bool}` that cannot drive the short-circuiting
# `&&`/`||` used by callers such as `AbstractOperations.validate_grid`. Compare
# structural metadata instead, which is what equality means for a traced grid.
function Base.:(==)(grid1::ReactantStateLatitudeLongitudeGrid, grid2::ReactantStateLatitudeLongitudeGrid)
    return topology(grid1) == topology(grid2) && size(grid1) == size(grid2) && halo_size(grid1) == halo_size(grid2)
end

# The plural node accessors (`xnodes`, `λnodes`, `rnodes`, ...) are host conveniences built on views of a grid's
# coordinate arrays, which on `ReactantState` are device arrays: reducing or broadcasting over those views reads
# them element by element on the host. All of them take the arrays through `_property`, so it hands them host
# copies. Inside a compiled function or a kernel the arrays are traced or adapted, not concrete, and unaffected.
const ConcreteCoordinate = Union{Reactant.AbstractConcreteArray, OffsetArray{<:Any, <:Any, <:Reactant.AbstractConcreteArray}}

host_coordinate(ξ::Reactant.AbstractConcreteArray) = Array(ξ)
host_coordinate(ξ::OffsetArray) = OffsetArray(Array(parent(ξ)), ξ.offsets)

Oceananigans.Grids._property(ξ::ConcreteCoordinate, ℓ, T, N, H, with_halos) =
    Oceananigans.Grids._property(host_coordinate(ξ), ℓ, T, N, H, with_halos)

Oceananigans.Grids._property(ξ::ConcreteCoordinate, ℓx, ℓy, Tx, Ty, Nx, Ny, Hx, Hy, with_halos) =
    Oceananigans.Grids._property(host_coordinate(ξ), ℓx, ℓy, Tx, Ty, Nx, Ny, Hx, Hy, with_halos)

# Outside `@compile`/`@jit`, compute minimum spacings on the host for serial `ReactantState` grids to avoid
# tracing, compiling, and launching one-off reduction kernels during model construction.
# Narrowed to serial `ReactantState` so MPI-distributed grids still perform cross-rank reductions and large
# sharded grids do not gather global metrics onto the host.
const SerialReactantGrid{FT, TX, TY, TZ} = AbstractGrid{FT, TX, TY, TZ, <:ReactantState}
const ReactantMultiRegionGrid = MultiRegionGrid{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:ReactantState}

for (min_fn, sp_fn) in ((:minimum_xspacing, :xspacings),
                        (:minimum_yspacing, :yspacings),
                        (:minimum_zspacing, :zspacings))
    @eval begin
        function Oceananigans.Grids.$min_fn(grid::SerialReactantGrid)
            if Reactant.within_compile()
                return minimum(Oceananigans.Grids.$sp_fn(grid))
            end
            return Oceananigans.Grids.$min_fn(on_architecture(CPU(), grid))
        end

        function Oceananigans.Grids.$min_fn(grid::SerialReactantGrid, loc...)
            if Reactant.within_compile()
                return minimum(Oceananigans.Grids.$sp_fn(grid, loc...))
            end
            return Oceananigans.Grids.$min_fn(on_architecture(CPU(), grid), loc...)
        end

        function Oceananigans.Grids.$min_fn(grid::ReactantMultiRegionGrid)
            return minimum(Oceananigans.Grids.$min_fn(grid[r]) for r in 1:length(grid))
        end

        function Oceananigans.Grids.$min_fn(grid::ReactantMultiRegionGrid, ℓx, ℓy, ℓz)
            return minimum(Oceananigans.Grids.$min_fn(grid[r], ℓx, ℓy, ℓz) for r in 1:length(grid))
        end
    end
end

function Oceananigans.Grids.total_size(grid::ShardedGrid, loc, indices)
    sz = size(grid)
    halo_sz = halo_size(grid)
    topo = topology(grid)
    return reactant_total_size(loc, topo, sz, halo_sz, indices)
end

function reactant_total_size(loc, topo, sz, halo_sz, indices=default_indices(Val(length(loc))))
    D = length(loc)
    return Tuple(reactant_total_length(instantiate(loc[d]), instantiate(topo[d]), sz[d], halo_sz[d], indices[d]) for d = 1:D)
end

reactant_total_length(loc, topo, N, H, ::Colon) = reactant_total_length(loc, topo, N, H)
reactant_total_length(loc, topo, N, H, ind::AbstractUnitRange) = min(reactant_total_length(loc, topo, N, H), length(ind))
reactant_total_length(loc, topo, N, H) = Oceananigans.Grids.total_length(loc, topo, N, H)
reactant_total_length(::Face, ::FaceExtendedTopology, N, H=0) = N + 2H

reactant_offset_indices(loc, topo, N, H=0) = 1 - H : N + H
reactant_offset_indices(::Nothing, topo, N, H=0) = 1:1
reactant_offset_indices(ℓ,         topo, N, H, ::Colon) = reactant_offset_indices(ℓ, topo, N, H)
reactant_offset_indices(ℓ,         topo, N, H, r::AbstractUnitRange) = r
reactant_offset_indices(::Nothing, topo, N, H, ::AbstractUnitRange) = 1:1

function Oceananigans.Grids.new_data(FT::DataType, arch::ShardedDistributed,
                                     loc, topo, sz, halo_sz, indices=default_indices(length(loc)))

    Tsz = reactant_total_size(loc, topo, sz, halo_sz, indices)
    underlying_data = zeros(arch, FT, Tsz...)
    indices = validate_indices(indices, loc, topo, sz, halo_sz)

    return reactant_offset_data(underlying_data, loc, topo, sz, halo_sz, indices)
end

# The type parameter for indices helps / encourages the compiler to fully type infer `offset_data`
function reactant_offset_data(underlying_data::Union{ConcreteRArray, TracedRArray}, loc, topo, N, H, indices::T=default_indices(length(loc))) where T
    loc = map(instantiate, loc)
    topo = map(instantiate, topo)
    ii = map(reactant_offset_indices, loc, topo, N, H, indices)
    # Add extra indices for arrays of higher dimension than loc, topo, etc.
    # Use the "`ntuple` trick" so the compiler can infer the type of `extra_ii`
    extra_ii = ntuple(Val(ndims(underlying_data)-length(ii))) do i
        Base.@_inline_meta
        axes(underlying_data, i+length(ii))
    end

    return StaticStridesOffsetArray(underlying_data, map(r -> first(r) - 1, (ii..., extra_ii...))...)
end

end # module
