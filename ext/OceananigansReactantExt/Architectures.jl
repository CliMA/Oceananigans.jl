module Architectures

using Adapt: Adapt
using MPI: MPI
using Reactant: Reactant, ConcreteRArray, Sharding

using Oceananigans: Oceananigans
using Oceananigans.Architectures: CPU, ReactantState, ReshapedHostArray, child_architecture, on_architecture
using Oceananigans.DistributedComputations: DistributedComputations, Distributed, OneDBuffer, TwoDBuffer, CornerBuffer
using Oceananigans.Grids: LatitudeLongitudeGrid, topology
using Oceananigans.OrthogonalSphericalShellGrids: TripolarXBuffer, TwoDZipperBuffer, ZipperCornerBuffer

const ReactantKernelAbstractionsExt = Base.get_extension(
    Reactant, :ReactantKernelAbstractionsExt
)

const ReactantBackend = ReactantKernelAbstractionsExt.ReactantBackend
const AnyConcreteReactantArray = Union{Reactant.AnyConcretePJRTArray,
                                       Reactant.AnyConcreteIFRTArray}

"""
    TransposedMesh(mesh)

The devices of `mesh` for arrays whose first dimension is split along the `:y` axis of `mesh` and whose second
dimension is split along `:x`. The tile `(a, b)` of such an array is on the device that holds the tile `(b, a)` of an
array split along `(:x, :y)`.
"""
struct TransposedMesh{M <: Sharding.Mesh}
    mesh :: M
end

const ShardedDistributed = Distributed{<:ReactantState, <:Any, <:Any, <:Any, <:Any, <:Any, <:Union{Sharding.Mesh, TransposedMesh}}

device_mesh(mesh::Sharding.Mesh) = mesh
device_mesh(mesh::TransposedMesh) = mesh.mesh
device_mesh(arch::ShardedDistributed) = device_mesh(arch.connectivity)

# The axes of the mesh along which the two horizontal dimensions of arrays are split
horizontal_axes(::Sharding.Mesh) = (:x, :y)
horizontal_axes(::TransposedMesh) = (:y, :x)
horizontal_axes(arch::ShardedDistributed) = horizontal_axes(arch.connectivity)

horizontal_sharding(arch::ShardedDistributed) = Sharding.DimsSharding(device_mesh(arch), (1, 2), horizontal_axes(arch))

replicated(arch::ShardedDistributed) = Sharding.Replicated(device_mesh(arch))

"""
    warn_global_fill(fill, c, arch)

Warn, once for each horizontal size, that the halos of `c` are filled by the kernel for global arrays although `c` is split
over devices: XLA may then move much more than the halos between them, without any other sign.
"""
function warn_global_fill(fill, c, arch)
    M, P = size(parent(c)), map(axis -> size(device_mesh(arch), axis), horizontal_axes(arch))
    @warn "The $fill halos of a field of $(join(M, " × ")) nodes, halos included, are not filled tile by tile on " *
          "$(join(P, " × ")) devices. This needs equal tiles with more nodes than two halos, and a field that is not windowed." _id=(fill, M[1:2], P) maxlog=1
    return nothing
end

Oceananigans.Architectures.device(::ReactantState) = ReactantBackend()

# Workgroups divide the launch size: in a partly filled workgroup, Reactant 0.2.318 can shift the elements that a loop
# over a column reads
@inline Oceananigans.Utils.workgroup_layout(::ReactantBackend, grid_size, launch_size) = map(N -> gcd(N, 16), launch_size[1:min(2, end)])

Oceananigans.Architectures.architecture(::AnyConcreteReactantArray) = ReactantState()
Oceananigans.Architectures.architecture(::Reactant.AnyTracedRArray) = ReactantState()

# ConcreteRArray can refer to either a PJRT or IFRT array based on Reactant preferences
Oceananigans.Architectures.array_type(::ReactantState) = ConcreteRArray

Oceananigans.Architectures.on_architecture(::ReactantState, a::Reactant.AnyTracedRArray) = a
Oceananigans.Architectures.on_architecture(::CPU, a::AnyConcreteReactantArray) = Array(a)

using OffsetArrays: OffsetArrays
using Oceananigans.Utils: StaticStridesOffsetArray
const ConcreteReactantOffsetArray = StaticStridesOffsetArray{<:Any, <:Any, <:Any, <:Any, <:AnyConcreteReactantArray}
Oceananigans.Architectures.on_architecture(::CPU, a::ConcreteReactantOffsetArray) = StaticStridesOffsetArray(Array(parent(a)), OffsetArrays.offsets(a)...)

const ArraysToRArray = Union{Array,
    Reactant.AnyConcretePJRTArray,
    # Reactant.AnyConcreteIFRTArray, # needed?
    BitArray,
    SubArray{<:Any,<:Any,<:Array}}

Oceananigans.Architectures.on_architecture(::ReactantState, a::ArraysToRArray) = Reactant.to_rarray(a)

# Reactant cannot hold `Union{Missing, T}` (EnzymeAD/Reactant.jl#3569): such an array, e.g. read from a NetCDF
# file, moves as a float array with `missing` as NaN. Not undone by a move back to the CPU.
Oceananigans.Architectures.on_architecture(::ReactantState, a::Union{Array{Union{Missing, T}}, SubArray{Union{Missing, T}, <:Any, <:Array}}) where T <: AbstractFloat =
    Reactant.to_rarray(coalesce.(a, convert(T, NaN)))

# Reshaped host data is collected on the host, so it arrives as a device array of its own shape rather than as a
# `Base.ReshapedArray` around one, which kernels cannot take (EnzymeAD/Reactant.jl#3204)
Oceananigans.Architectures.on_architecture(arch::ReactantState, a::ReshapedHostArray{<:Union{Missing, Real}}) = on_architecture(arch, collect(a))
Oceananigans.Architectures.cpu_architecture(arch::ShardedDistributed) = CPU()

# A device array stays as it is, so that it keeps its split over the devices and is shared rather than copied
Oceananigans.Architectures.on_architecture(::ShardedDistributed, a::ConcreteReactantOffsetArray) = a

Oceananigans.Architectures.unified_array(::ReactantState, a) = a

@inline Oceananigans.Architectures.device_copy_to!(dst::AnyConcreteReactantArray, src::AnyConcreteReactantArray; kw...) = Base.copyto!(dst, src)

#####
##### Distributed architectures
#####

function Oceananigans.Distributed(arch::ReactantState; devices=nothing,
                                  partition=nothing, communicator=nothing, synchronized_communication=true, kw...)

    # ReactantMPI case
    if !isnothing(communicator)
        synchronized_communication || throw(ArgumentError("Asynchronous communication is not supported for Distributed(ReactantState(); communicator)."))
        mpi_arch = DistributedComputations.distributed_architecture(arch; devices, partition, communicator, synchronized_communication, kw...)
        DistributedComputations.validate_distributed_configuration(mpi_arch)
        return mpi_arch
    end

    # ShardedDistributed case
    if devices === nothing
        devices = Reactant.devices()

        if any(!Reactant.XLA.is_addressable, devices)
            # This means we are using a distributed environment
            if !Reactant.Distributed.is_initialized()
                # Try to setup the distributed environment. This will automatically
                # fail if not possible
                Reactant.Distributed.initialize()
            end
            devices = Reactant.devices()
        end
    end

    if partition === nothing
        partition = Oceananigans.Partition(length(devices))
    end

    ranks = Rx, Ry, Rz = size(partition)
    total_ranks = Rx * Ry * Rz

    if total_ranks != length(devices)
        throw(ArgumentError("Partition($Rx, $Ry, $Rz) [$total_ranks ranks] \
                             inconsistent with $(length(devices)) devices"))
    end

    local_rank = Reactant.Distributed.local_rank()
    local_index = Oceananigans.DistributedComputations.rank2index(local_rank, Rx, Ry, Rz)

    partition_size = size(partition)
    @assert length(partition_size) == 3
    if partition_size[3] == 1
        mesh = Sharding.Mesh(
            reshape(devices, partition_size[1], partition_size[2]), (:x, :y),
        )
    else
        mesh = Sharding.Mesh(reshape(devices, partition_size...), (:x, :y, :z))
    end

    # Syncronized communication does not mean anything in this case so we set it to nothing
    return Oceananigans.Distributed{nothing}(arch, partition, ranks, local_rank, local_index,
                                             mesh, nothing, Threads.Atomic{UInt64}(0), devices)
end

"""
    transposed(arch)

Return the sharded architecture `arch` with its devices as a [`TransposedMesh`](@ref): `Rx × Ry` devices that
split arrays into `Ry × Rx` tiles.
"""
function transposed(arch::ShardedDistributed)
    arch.connectivity isa TransposedMesh && return arch
    Rx, Ry, Rz = arch.ranks
    Rz == 1 || throw(ArgumentError("An architecture with $Rz ranks in z cannot be transposed."))
    return Oceananigans.Distributed{nothing}(child_architecture(arch), Oceananigans.Partition(Ry, Rx), (Ry, Rx, Rz), arch.local_rank,
                                             arch.local_index, TransposedMesh(arch.connectivity), nothing, arch.field_count, arch.devices)
end

#####
##### MPI halo requests
#####

const ConcreteReactantBuffer = Union{OneDBuffer{<:AnyConcreteReactantArray},
                                     TwoDBuffer{<:AnyConcreteReactantArray},
                                     CornerBuffer{<:AnyConcreteReactantArray},
                                     TripolarXBuffer{<:Any, <:AnyConcreteReactantArray},
                                     TwoDZipperBuffer{<:Any, <:Any, <:Any, <:AnyConcreteReactantArray},
                                     ZipperCornerBuffer{<:Any, <:Any, <:Any, <:AnyConcreteReactantArray}}

struct ReactantRequests
    requests :: Vector{Any}
    host_receives :: Vector{Any} # only needed outside a trace - (device array, host array) pairs of receives
end

# MPI.UnsafeMultiRequest(2) is not supported in Reactant
DistributedComputations.side_requests(::ConcreteReactantBuffer) = ReactantRequests([], [])

# The generic methods submit! a HaloMessage to the progress-worker thread - not
# supported on Reactant. Post the call directly on the calling thread instead.
DistributedComputations.isend!(state, array, rank, tag, communicator, side::ReactantRequests) = push!(side.requests, MPI.Isend(array, rank, tag, communicator))
DistributedComputations.irecv!(state, array, rank, tag, communicator, side::ReactantRequests) = push!(side.requests, MPI.Irecv!(array, rank, tag, communicator))

# Outside a trace messages go through host copies and regular MPI.jl
DistributedComputations.isend!(state, array::AnyConcreteReactantArray, rank, tag, communicator, side::ReactantRequests) =
    push!(side.requests, MPI.Isend(Array(array), rank, tag, communicator))

function DistributedComputations.irecv!(state, array::AnyConcreteReactantArray, rank, tag, communicator, side::ReactantRequests)
    host_array = Array{eltype(array)}(undef, size(array))
    push!(side.host_receives, (array, host_array))
    push!(side.requests, MPI.Irecv!(host_array, rank, tag, communicator))
    return nothing
end

# One `Waitall` for all sides lets Reactant fuse (dag fusion of jit calls) each pass's sends, receives and
# wait into a single call.
function DistributedComputations.waitall_requests!(sides::Tuple{Vararg{Union{Nothing, ReactantRequests}}})
    active_sides = filter(side -> side isa ReactantRequests, sides)
    requests = [request for side in active_sides for request in side.requests]
    isempty(requests) || MPI.Waitall(requests)

    for side in active_sides
        foreach(((device_array, host_array),) -> copyto!(device_array, host_array), side.host_receives)
        # cleanup requests and host buffers
        empty!(side.requests)
        empty!(side.host_receives)
    end

    return nothing
end

#####
##### Grids
#####

Oceananigans.Grids.unwrapped_eltype(T::Type{<:Reactant.TracedRNumber}) = Reactant.unwrapped_eltype(T)
Oceananigans.Grids.unwrapped_eltype(T::Type{<:Reactant.ConcretePJRTNumber}) = Reactant.unwrapped_eltype(T)
Oceananigans.Grids.unwrapped_eltype(T::Type{<:Reactant.ConcreteIFRTNumber}) = Reactant.unwrapped_eltype(T)


# Materialize CPU data into ConcreteRArrays, ranges included (StepRangeLen with TwicePrecision internals
# among them). `Adapt.adapt` recurses through any struct with an `adapt_structure` method, so every
# vertical coordinate, including those defined by downstream packages, is rebuilt with its arrays moved.
_to_reactant(x) = Adapt.adapt(Reactant.ConcreteRArrayAdaptor(materialize_ranges = true), x)

# Build LLG on CPU (evaluating TwicePrecision + precomputing metrics in plain Julia),
# then transfer the materialized arrays to Reactant. This avoids Float64 leakage from
# StepRangeLen internals during Reactant tracing, while keeping RectilinearGrid unaffected
# (RG retains StepRangeLen coordinates which sidestep the CuTracedArray VX type constraint).
function Oceananigans.Grids.LatitudeLongitudeGrid(arch::ReactantState, FT::DataType = Oceananigans.defaults.FloatType; kwargs...)
    return on_architecture(arch, LatitudeLongitudeGrid(CPU(), FT; kwargs...))
end

function Oceananigans.Architectures.on_architecture(arch::ReactantState, grid::LatitudeLongitudeGrid)
    TX, TY, TZ = topology(grid)
    props = Tuple(_to_reactant(getfield(grid, n)) for n in fieldnames(typeof(grid))
                  if n ∉ (:architecture, :Nx, :Ny, :Nz, :Hx, :Hy, :Hz, :Lx, :Ly, :Lz, :radius, :south_pole, :north_pole))
    return LatitudeLongitudeGrid{TX, TY, TZ}(arch,
        grid.Nx, grid.Ny, grid.Nz, grid.Hx, grid.Hy, grid.Hz,
        grid.Lx, grid.Ly, grid.Lz, props..., grid.radius, grid.south_pole, grid.north_pole)
end

function Oceananigans.Architectures.on_architecture(new_arch::ShardedDistributed, old_grid::LatitudeLongitudeGrid)
    child_arch = child_architecture(new_arch)
    old_properties = (old_grid.Δλᶠᵃᵃ, old_grid.Δλᶜᵃᵃ, old_grid.λᶠᵃᵃ,  old_grid.λᶜᵃᵃ,
                      old_grid.Δφᵃᶠᵃ, old_grid.Δφᵃᶜᵃ, old_grid.φᵃᶠᵃ,  old_grid.φᵃᶜᵃ,
                      old_grid.z,
                      old_grid.Δxᶜᶜᵃ, old_grid.Δxᶠᶜᵃ, old_grid.Δxᶜᶠᵃ, old_grid.Δxᶠᶠᵃ,
                      old_grid.Δyᶠᶜᵃ, old_grid.Δyᶜᶠᵃ,
                      old_grid.Azᶜᶜᵃ, old_grid.Azᶠᶜᵃ, old_grid.Azᶜᶠᵃ, old_grid.Azᶠᶠᵃ,
                      old_grid.Δx⁻¹ᶜᶜᵃ, old_grid.Δx⁻¹ᶠᶜᵃ, old_grid.Δx⁻¹ᶜᶠᵃ, old_grid.Δx⁻¹ᶠᶠᵃ,
                      old_grid.Δy⁻¹ᶠᶜᵃ, old_grid.Δy⁻¹ᶜᶠᵃ,
                      old_grid.Az⁻¹ᶜᶜᵃ, old_grid.Az⁻¹ᶠᶜᵃ, old_grid.Az⁻¹ᶜᶠᵃ, old_grid.Az⁻¹ᶠᶠᵃ)

    sharding = Sharding.DimsSharding(new_arch.connectivity, (1, 2), (:x, :y))
    new_properties = Tuple(Reactant.to_rarray(p; sharding) for p in old_properties)

    TX, TY, TZ = topology(old_grid)

    return LatitudeLongitudeGrid{TX, TY, TZ}(new_arch,
                                             old_grid.Nx, old_grid.Ny, old_grid.Nz,
                                             old_grid.Hx, old_grid.Hy, old_grid.Hz,
                                             old_grid.Lx, old_grid.Ly, old_grid.Lz,
                                             new_properties...,
                                             old_grid.radius, old_grid.south_pole, old_grid.north_pole)
end

end # module
