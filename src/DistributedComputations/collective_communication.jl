using GPUArraysCore: AnyGPUArray

using Oceananigans.BoundaryConditions: DistributedFillHalo

#####
##### Collective communication libraries: NCCL on NVIDIA GPUs and RCCL on AMD GPUs
#####
##### Halo exchanges, corner exchanges, and transposes move device buffers with the library's grouped
##### send/receive. Everything else (reductions, broadcasts, communicator splits, tag checks) still
##### goes through the MPI communicator the library communicator mirrors.
#####
##### RCCL is a port of NCCL with the same C API, so a library extension only implements the
##### functions in the "Library interface" section below; the communication logic lives here.
#####

abstract type CollectiveCommunicationLibrary end

"""
    NCCLLibrary()

NVIDIA's collective communication library. Requires `using CUDA, NCCL`.
"""
struct NCCLLibrary <: CollectiveCommunicationLibrary end

"""
    RCCLLibrary()

AMD's collective communication library. Requires `using AMDGPU, RCCL`.
"""
struct RCCLLibrary <: CollectiveCommunicationLibrary end

Base.summary(::NCCLLibrary) = "NCCL"
Base.summary(::RCCLLibrary) = "RCCL"

required_packages(::NCCLLibrary) = "CUDA and NCCL"
required_packages(::RCCLLibrary) = "AMDGPU and RCCL"

#####
##### Library interface, implemented by each library's extension
#####

# `true` once the extension for `library` is loaded.
library_loaded(library) = false

# A new unique identifier for a library communicator, as its 128 raw bytes.
function collective_unique_id end

# `collective_communicator(library, nranks, rank, unique_id)` joins the library communicator
# identified by `unique_id` (as returned by `collective_unique_id`). Blocks until all ranks join.
function collective_communicator end

function destroy_collective_communicator end

# Wait for all work on the current device.
function synchronize_collective_device end

# A new non-blocking stream on the current device, for communication.
function communication_stream end

# The stream that kernels are launched on.
function current_stream end

# Record an event on `stream` and return it.
function record_stream_event end

# `wait_for_stream_event!(library, event, stream)` makes `stream` wait for `event` without blocking the host.
function wait_for_stream_event! end

function collective_group_start end
function collective_group_end end

# `collective_send!(library, communicator, pointer, count, T, peer, stream)` enqueues a send of
# `count` elements of type `T`, which is one of the library's data types.
function collective_send! end
function collective_recv! end

#####
##### Element types
#####

# The libraries have neither a Bool nor a complex data type: send Bool as UInt8 (same size) and
# Complex{R} as twice as many elements of R.
collective_element_type(T) = T
collective_element_type(::Type{Bool}) = UInt8
collective_element_type(::Type{Complex{R}}) where R = R

collective_count(T, count) = count * (sizeof(T) ÷ sizeof(collective_element_type(T)))

function collective_send!(library, communicator, array::AbstractArray, peer, stream)
    T = eltype(array)
    count = collective_count(T, length(array))
    collective_send!(library, communicator, pointer(array), count, collective_element_type(T), peer, stream)
    return nothing
end

function collective_recv!(library, communicator, array::AbstractArray, peer, stream)
    T = eltype(array)
    count = collective_count(T, length(array))
    collective_recv!(library, communicator, pointer(array), count, collective_element_type(T), peer, stream)
    return nothing
end

#####
##### Creating library communicators
#####

# Keep every library communicator we create alive for the lifetime of the process.
#
# `NCCL.Communicator` and `RCCL.Communicator` install a finalizer that calls `ncclCommDestroy`, which
# is itself a blocking collective. Julia's GC runs at uncoordinated times across MPI ranks, so if a
# communicator is allowed to become garbage, GC on one rank can fire `ncclCommDestroy` while the other
# ranks are inside an unrelated collective (`ncclCommInitRank` during the creation of another
# communicator, or a send/receive during a halo fill) — and the job deadlocks. Rooting the
# communicators here means their finalizers never run at an uncoordinated point; they are released
# together at process teardown instead.
#
# A normal simulation creates a single, long-lived communicator and never hits this. The hazard is
# specific to creating several communicators in one process (e.g. a test suite that sweeps
# decompositions), which is exactly where the deadlock was observed.
#
# Left to their finalizers at process exit, the communicators are destroyed after MPI and the GPU
# runtime have shut down, and every rank segfaults after the simulation has finished. So the first
# communicator registers an `atexit` hook that destroys them all on a clean exit. Julia runs `atexit`
# hooks last-in first-out, and MPI is already initialized here, so the hook runs before MPI's own
# finalizer.
const persistent_collective_communicators = Any[]
const destroy_at_exit_registered = Ref(false)

function destroy_persistent_collective_communicators(exitcode)
    exitcode == 0 || return nothing
    for (library, communicator, mpi_communicator) in persistent_collective_communicators
        synchronize_collective_device(library)
        MPI.Barrier(mpi_communicator)
        destroy_collective_communicator(library, communicator)
    end
    empty!(persistent_collective_communicators)
    return nothing
end

function check_library_loaded(library)
    library_loaded(library) && return nothing
    name = summary(library)
    throw(ArgumentError("$(name)Distributed requires the $(name) extension; load it with `using $(required_packages(library))`"))
end

"""
$(TYPEDSIGNATURES)

Create a `library` communicator that mirrors the MPI communicator `mpi_communicator`.
Rank 0 generates the unique identifier and broadcasts it through MPI, then all ranks
join the library communicator.

Return `nothing` if `mpi_communicator` has only one rank, which needs no communication.
"""
function collective_communicator_from_mpi(library, mpi_communicator)
    nranks = MPI.Comm_size(mpi_communicator)
    nranks == 1 && return nothing

    # The unique identifier broadcast and `ncclCommInitRank` (inside `collective_communicator`) are
    # blocking collectives that every rank must enter together. Julia's GC is uncoordinated across ranks;
    # if it fires here it can run a stale communicator finalizer — which calls `ncclCommDestroy`, itself a
    # blocking collective — on one rank while the others are mid `ncclCommInitRank`, deadlocking the job.
    # Disable GC across the collective creation so no finalizer can interleave with it. A single
    # long-lived communicator never hits this; it bites code that creates several communicators in one
    # process (e.g. the test suite).
    gc_was_enabled = GC.enable(false)
    try
        rank = MPI.Comm_rank(mpi_communicator)
        unique_id = rank == 0 ? collect(collective_unique_id(library)) : Vector{Cchar}(undef, 128)
        MPI.Bcast!(unique_id, mpi_communicator; root=0)

        # Without this barrier, ranks on other nodes can wait in `MPI.Bcast!` forever as every rank
        # now blocks in `ncclCommInitRank` and makes no further MPI call.
        MPI.Barrier(mpi_communicator)

        unique_id = ntuple(i -> unique_id[i], Val(128))
        communicator = collective_communicator(library, nranks, rank, unique_id)
        push!(persistent_collective_communicators, (library, communicator, mpi_communicator))

        if !destroy_at_exit_registered[]
            atexit(destroy_persistent_collective_communicators)
            destroy_at_exit_registered[] = true
        end

        return communicator
    finally
        GC.enable(gc_was_enabled)
    end
end

#####
##### CollectiveCommunicator
#####

struct CollectiveCommunicator{L, C, M, S}
    library :: L # NCCLLibrary or RCCLLibrary
    collective :: C # NCCL.Communicator or RCCL.Communicator
    mpi :: M # The MPI communicator that `collective` mirrors
    stream :: S # Stream for asynchronous communication
end

Base.summary(c::CollectiveCommunicator) = string(summary(c.library), "Communicator")

# Forward MPI operations to the inner MPI communicator
MPI.Comm_rank(c::CollectiveCommunicator) = MPI.Comm_rank(c.mpi)
MPI.Comm_size(c::CollectiveCommunicator) = MPI.Comm_size(c.mpi)
MPI.Allreduce!(sendbuf, recvbuf, op, c::CollectiveCommunicator) = MPI.Allreduce!(sendbuf, recvbuf, op, c.mpi)
MPI.Allreduce!(buf, op, c::CollectiveCommunicator) = MPI.Allreduce!(buf, op, c.mpi)
MPI.Allreduce(buf, op, c::CollectiveCommunicator) = MPI.Allreduce(buf, op, c.mpi)
MPI.Comm_split(c::CollectiveCommunicator, color, key) = MPI.Comm_split(c.mpi, color, key)
MPI.Comm_split_type(c::CollectiveCommunicator, t, key; kwargs...) = MPI.Comm_split_type(c.mpi, t, key; kwargs...)
MPI.Barrier(c::CollectiveCommunicator) = MPI.Barrier(c.mpi)
MPI.Bcast!(buf, c::CollectiveCommunicator; kwargs...) = MPI.Bcast!(buf, c.mpi; kwargs...)
MPI.Isend(buf, dest, tag, c::CollectiveCommunicator) = MPI.Isend(buf, dest, tag, c.mpi)
MPI.Irecv!(buf, src, tag, c::CollectiveCommunicator) = MPI.Irecv!(buf, src, tag, c.mpi)
mpi_communicator(c::CollectiveCommunicator) = c.mpi
check_field_tags(c::CollectiveCommunicator, field_count) = check_field_tags(c.mpi, field_count)

# The host MPI library need not be GPU-aware: device buffers reaching these forwarded
# collectives (e.g. the tiny result arrays of distributed field reductions) must be
# staged through the host, or MPI's host memcpy segfaults on the device pointer.
function MPI.Allreduce!(sendbuf::AnyGPUArray, recvbuf::AnyGPUArray, op, c::CollectiveCommunicator)
    host_sendbuf = Array(sendbuf)
    host_recvbuf = similar(host_sendbuf)
    MPI.Allreduce!(host_sendbuf, host_recvbuf, op, c.mpi)
    copyto!(recvbuf, host_recvbuf)
    return recvbuf
end

function MPI.Allreduce!(sendrecvbuf::AnyGPUArray, op, c::CollectiveCommunicator)
    host_buffer = Array(sendrecvbuf)
    MPI.Allreduce!(host_buffer, op, c.mpi)
    copyto!(sendrecvbuf, host_buffer)
    return sendrecvbuf
end

MPI.Allreduce(sendbuf::AnyGPUArray, op, c::CollectiveCommunicator) = MPI.Allreduce(Array(sendbuf), op, c.mpi)

function MPI.Bcast!(buf::AnyGPUArray, c::CollectiveCommunicator; kwargs...)
    host_buffer = Array(buf)
    MPI.Bcast!(host_buffer, c.mpi; kwargs...)
    copyto!(buf, host_buffer)
    return buf
end

#####
##### Type aliases for dispatch
#####

# The child architecture is a GPU for NCCL and RCCL; CPUs are allowed so the logic here can be tested
# on CPUs. The grid alias mirrors the CPU|GPU union of `DistributedGrid` so its methods are more specific.
const CollectiveDistributedArchitecture = Distributed{<:Union{CPU, GPU}, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:CollectiveCommunicator}
const CollectiveDistributedGrid = Union{
    AbstractGrid{<:Any, <:Any, <:Any, <:Any, <:Distributed{<:CPU, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:CollectiveCommunicator}},
    AbstractGrid{<:Any, <:Any, <:Any, <:Any, <:Distributed{<:GPU, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:CollectiveCommunicator}},
}
const CollectiveDistributedField = Field{<:Any, <:Any, <:Any, <:Any, <:CollectiveDistributedGrid}

#####
##### Constructors
#####

"""
$(TYPEDSIGNATURES)

Return a `Distributed` architecture on `child_architecture` that exchanges halos and transposes
fields with the collective communication `library` instead of MPI. The remaining keyword arguments
are passed to `Distributed`.
"""
function CollectiveDistributed(library::CollectiveCommunicationLibrary, child_architecture; kwargs...)
    check_library_loaded(library)
    mpi_architecture = distributed_architecture(child_architecture; kwargs...)
    collective = collective_communicator_from_mpi(library, mpi_architecture.communicator)
    stream = communication_stream(library)
    communicator = CollectiveCommunicator(library, collective, mpi_architecture.communicator, stream)

    S = mpi_architecture isa SynchronizedDistributed
    architecture = Distributed{S}(mpi_architecture.child_architecture,
                                  mpi_architecture.partition,
                                  mpi_architecture.ranks,
                                  mpi_architecture.local_rank,
                                  mpi_architecture.local_index,
                                  mpi_architecture.connectivity,
                                  communicator,
                                  mpi_architecture.field_count,
                                  mpi_architecture.devices)

    validate_distributed_configuration(architecture)

    return architecture
end

"""
    NCCLDistributed(child_architecture = GPU(); kwargs...)

Return a `Distributed` architecture on NVIDIA GPUs that exchanges halos and transposes
fields with NCCL instead of MPI, so MPI need not be GPU-aware. Requires `using CUDA, NCCL`.
The keyword arguments are passed to `Distributed`.
"""
NCCLDistributed(child_architecture = GPU(); kwargs...) = CollectiveDistributed(NCCLLibrary(), child_architecture; kwargs...)

"""
    RCCLDistributed(child_architecture = GPU(AMDGPU.ROCBackend()); kwargs...)

Return a `Distributed` architecture on AMD GPUs that exchanges halos and transposes
fields with RCCL instead of MPI, so MPI need not be GPU-aware. Requires `using AMDGPU, RCCL`.
The keyword arguments are passed to `Distributed`.
"""
function RCCLDistributed end

RCCLDistributed(child_architecture; kwargs...) = CollectiveDistributed(RCCLLibrary(), child_architecture; kwargs...)

#####
##### Halo filling
#####
##### Sync mode (async=false):  pack → send/receive on the communication stream → wait → unpack
##### Async mode (async=true):  pack → send/receive on the communication stream → defer unpack
#####   Interior computation proceeds on the current stream while transfers proceed on the
#####   communication stream. `synchronize_communication!` later waits for them and unpacks.
#####

# Storage for pending asynchronous unpacks: (c, buffers, grid, side, event) named tuples
const pending_unpacks = Vector{Any}()
const pending_unpacks_lock = ReentrantLock()

function distributed_fill_halo_event!(c, kernel!::DistributedFillHalo, bcs, loc,
                                      arch::CollectiveDistributedArchitecture, grid, buffers, args;
                                      async = false, only_local_halos = false,
                                      fill_open_bcs = true, kwargs...)
    only_local_halos && return nothing

    communicator = arch.communicator
    library = communicator.library
    buffer_side = kernel!.side

    # Pack send buffers, then make the communication stream wait for the pack to complete.
    fill_send_buffers!(c, buffers, grid, buffer_side)
    pack_done = record_stream_event(library, current_stream(library))
    wait_for_stream_event!(library, pack_done, communicator.stream)

    collective_group_start(library)
    enqueue_send_recv!(kernel!, bcs, communicator, buffers)
    collective_group_end(library)

    communication_done = record_stream_event(library, communicator.stream)

    if async
        lock(pending_unpacks_lock) do
            push!(pending_unpacks, (; c, buffers, grid, side=buffer_side, event=communication_done))
        end
        return nothing
    end

    # Sync: have the current stream wait for this fill's transfers, then unpack.
    wait_for_stream_event!(library, communication_done, current_stream(library))
    recv_from_buffers!(c, buffers, grid, buffer_side)
    return nothing
end

#####
##### synchronize_communication! waits for the asynchronous transfers, then unpacks the receive buffers.
#####

function synchronize_communication!(field::CollectiveDistributedField)
    library = architecture(field.grid).communicator.library

    # Synchronize when mixing library and MPI communication
    wait_for_messages!(field)

    lock(pending_unpacks_lock) do
        if !isempty(pending_unpacks)
            # Wait on each fill's completion event before unpacking; this also
            # fences the next iteration's packs behind the finished transfers.
            for pending in pending_unpacks
                wait_for_stream_event!(library, pending.event, current_stream(library))
                recv_from_buffers!(pending.c, pending.buffers, pending.grid, pending.side)
            end
            empty!(pending_unpacks)
        end
    end
    return nothing
end

#####
##### Corner communication
#####

function fill_corners!(c, connectivity, arch::CollectiveDistributedArchitecture,
                       grid, buffers; only_local_halos=false, kw...)
    only_local_halos && return nothing

    isnothing(connectivity.southwest) && isnothing(connectivity.southeast) &&
    isnothing(connectivity.northwest) && isnothing(connectivity.northeast) && return nothing

    fill_send_buffers!(c, buffers, grid, Val(:corners))

    communicator = arch.communicator
    library = communicator.library
    # The libraries pair messages by post order per peer, so receive in the reverse of the send order: what arrives
    # in corner X was sent as the peer's opposite corner, and on a 2×2 partition all corners share one peer.
    collective_group_start(library)
    corner_send!(communicator, connectivity.southwest, buffers.southwest)
    corner_send!(communicator, connectivity.southeast, buffers.southeast)
    corner_send!(communicator, connectivity.northwest, buffers.northwest)
    corner_send!(communicator, connectivity.northeast, buffers.northeast)
    corner_recv!(communicator, connectivity.northeast, buffers.northeast)
    corner_recv!(communicator, connectivity.northwest, buffers.northwest)
    corner_recv!(communicator, connectivity.southeast, buffers.southeast)
    corner_recv!(communicator, connectivity.southwest, buffers.southwest)
    collective_group_end(library)

    recv_from_buffers!(c, buffers, grid, Val(:corners))
    return nothing
end

# Corners go on the current stream, like the halo fill they follow.
function corner_send!(communicator, corner_rank, buffers)
    isnothing(corner_rank) || isnothing(buffers) || send!(communicator, buffers.send, corner_rank, current_stream(communicator.library))
    return nothing
end

function corner_recv!(communicator, corner_rank, buffers)
    isnothing(corner_rank) || isnothing(buffers) || recv!(communicator, buffers.recv, corner_rank, current_stream(communicator.library))
    return nothing
end

#####
##### Enqueue send/receive (called between collective_group_start and collective_group_end)
#####

send!(communicator, array, peer, stream=communicator.stream) =
    collective_send!(communicator.library, communicator.collective, array, peer, stream)

recv!(communicator, array, peer, stream=communicator.stream) =
    collective_recv!(communicator.library, communicator.collective, array, peer, stream)

function send_recv_pair!(buffer, bc, communicator)
    isnothing(buffer) && return nothing
    send!(communicator, buffer.send, bc.condition.to)
    recv!(communicator, buffer.recv, bc.condition.to)
    return nothing
end

# The libraries match sends and receives by post order per peer, not by tag. When west and
# east share one peer (2-rank periodic axis), reversing receive order relative to send order
# pairs each side with the opposite-side receive on the peer, as MPI's send_tag/recv_tag
# scheme does; no-op when the peers differ.
function send_recv_dual!(buffer₁, bc₁, buffer₂, bc₂, communicator)
    isnothing(buffer₁) && return send_recv_pair!(buffer₂, bc₂, communicator)
    isnothing(buffer₂) && return send_recv_pair!(buffer₁, bc₁, communicator)
    send!(communicator, buffer₁.send, bc₁.condition.to)
    send!(communicator, buffer₂.send, bc₂.condition.to)
    recv!(communicator, buffer₂.recv, bc₂.condition.to)
    recv!(communicator, buffer₁.recv, bc₁.condition.to)
    return nothing
end

enqueue_send_recv!(::DistributedFillHalo{<:WestAndEast}, bcs, communicator, buffers) =
    send_recv_dual!(buffers.west, bcs[1], buffers.east, bcs[2], communicator)

enqueue_send_recv!(::DistributedFillHalo{<:SouthAndNorth}, bcs, communicator, buffers) =
    send_recv_dual!(buffers.south, bcs[1], buffers.north, bcs[2], communicator)

enqueue_send_recv!(::DistributedFillHalo{<:West}, bcs, communicator, buffers) = send_recv_pair!(buffers.west, bcs[1], communicator)
enqueue_send_recv!(::DistributedFillHalo{<:East}, bcs, communicator, buffers) = send_recv_pair!(buffers.east, bcs[1], communicator)
enqueue_send_recv!(::DistributedFillHalo{<:South}, bcs, communicator, buffers) = send_recv_pair!(buffers.south, bcs[1], communicator)
enqueue_send_recv!(::DistributedFillHalo{<:North}, bcs, communicator, buffers) = send_recv_pair!(buffers.north, bcs[1], communicator)

enqueue_send_recv!(::DistributedFillHalo{<:BottomAndTop}, args...) = nothing
enqueue_send_recv!(::DistributedFillHalo{<:Bottom}, args...) = nothing
enqueue_send_recv!(::DistributedFillHalo{<:Top}, args...) = nothing

#####
##### Transposes
#####
##### `TransposableField` creates MPI subcommunicators (comms.xy, comms.yz) with MPI.Comm_split.
##### We create matching library communicators lazily and cache them by MPI communicator.
#####

const collective_subcommunicators = Dict{Tuple{Any, MPI.Comm}, Any}()
const collective_subcommunicators_lock = ReentrantLock()

function collective_subcommunicator(library, mpi_communicator)
    lock(collective_subcommunicators_lock) do
        get!(collective_subcommunicators, (library, mpi_communicator)) do
            collective_communicator_from_mpi(library, mpi_communicator)
        end
    end
end

# An all-to-all built from per-rank sends and receives inside one group, with a local copy in
# place of the self-send. This matches what `Alltoall` would do but keeps the local copy off the network.
function collective_alltoall!(buffer, counts, library, mpi_communicator)
    rank = MPI.Comm_rank(mpi_communicator)
    nranks = MPI.Comm_size(mpi_communicator)
    count = counts[1]

    local_offset = rank * count
    copyto!(buffer.recv, local_offset + 1, buffer.send, local_offset + 1, count)

    nranks == 1 && return nothing

    communicator = collective_subcommunicator(library, mpi_communicator)
    stream = current_stream(library)
    T = eltype(buffer.send)
    element_type = collective_element_type(T)
    element_count = collective_count(T, count)

    collective_group_start(library)
    for peer in 0:(nranks - 1)
        peer == rank && continue
        send_pointer = pointer(buffer.send, peer * count + 1)
        recv_pointer = pointer(buffer.recv, peer * count + 1)
        collective_send!(library, communicator, send_pointer, element_count, element_type, peer, stream)
        collective_recv!(library, communicator, recv_pointer, element_count, element_type, peer, stream)
    end
    collective_group_end(library)

    return nothing
end

for (transpose!, pack_buffer!, unpack_buffer!, buffer, communicator, from_field, to_field) in (
        (:transpose_y_to_x!, :pack_buffer_y_to_x!, :unpack_buffer_x_from_y!, :xybuff, :xy, :yfield, :xfield),
        (:transpose_x_to_y!, :pack_buffer_x_to_y!, :unpack_buffer_y_from_x!, :xybuff, :xy, :xfield, :yfield),
        (:transpose_z_to_y!, :pack_buffer_z_to_y!, :unpack_buffer_y_from_z!, :yzbuff, :yz, :zfield, :yfield),
        (:transpose_y_to_z!, :pack_buffer_y_to_z!, :unpack_buffer_z_from_y!, :yzbuff, :yz, :yfield, :zfield))

    @eval function $transpose!(arch::CollectiveDistributedArchitecture, pf::TransposableField)
        $pack_buffer!(pf.$buffer, pf.$from_field)
        collective_alltoall!(pf.$buffer, pf.counts.$communicator, arch.communicator.library, pf.comms.$communicator)
        $unpack_buffer!(pf.$to_field, pf.$from_field, pf.$buffer)
        return nothing
    end
end
