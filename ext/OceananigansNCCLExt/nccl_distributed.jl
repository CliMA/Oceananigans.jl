using Oceananigans.BoundaryConditions: DistributedFillHalo, WestAndEast, SouthAndNorth,
                                       West, East, South, North, BottomAndTop, Bottom, Top

#####
##### NCCLCommunicator
#####

struct NCCLCommunicator{NC, MC, CS}
    nccl        :: NC   # NCCL.Communicator
    mpi         :: MC   # MPI.Comm
    comm_stream :: CS   # Dedicated CUDA stream for async NCCL ops
end

# Forward MPI operations to the inner MPI comm
MPI.Comm_rank(c::NCCLCommunicator) = MPI.Comm_rank(c.mpi)
MPI.Comm_size(c::NCCLCommunicator) = MPI.Comm_size(c.mpi)
MPI.Allreduce!(sendbuf, recvbuf, op, c::NCCLCommunicator) = MPI.Allreduce!(sendbuf, recvbuf, op, c.mpi)
MPI.Allreduce!(buf, op, c::NCCLCommunicator) = MPI.Allreduce!(buf, op, c.mpi)
MPI.Allreduce(buf, op, c::NCCLCommunicator) = MPI.Allreduce(buf, op, c.mpi)
MPI.Comm_split(c::NCCLCommunicator, color, key) = MPI.Comm_split(c.mpi, color, key)
MPI.Comm_split_type(c::NCCLCommunicator, t, key; kwargs...) = MPI.Comm_split_type(c.mpi, t, key; kwargs...)
MPI.Barrier(c::NCCLCommunicator) = MPI.Barrier(c.mpi)
MPI.Bcast!(buf, c::NCCLCommunicator; kwargs...) = MPI.Bcast!(buf, c.mpi; kwargs...)
MPI.Isend(buf, dest, tag, c::NCCLCommunicator) = MPI.Isend(buf, dest, tag, c.mpi)
MPI.Irecv!(buf, src, tag, c::NCCLCommunicator) = MPI.Irecv!(buf, src, tag, c.mpi)
DC.mpi_communicator(c::NCCLCommunicator) = c.mpi
DC.check_field_tags(c::NCCLCommunicator, field_count) = DC.check_field_tags(c.mpi, field_count)

# The host MPI library need not be CUDA-aware: device buffers reaching these forwarded
# collectives (e.g. the tiny result arrays of distributed field reductions) must be
# staged through the host, or MPI's host memcpy segfaults on the device pointer.
function MPI.Allreduce!(sendbuf::CUDA.AnyCuArray, recvbuf::CUDA.AnyCuArray, op, c::NCCLCommunicator)
    host_sendbuf = Array(sendbuf)
    host_recvbuf = similar(host_sendbuf)
    MPI.Allreduce!(host_sendbuf, host_recvbuf, op, c.mpi)
    copyto!(recvbuf, host_recvbuf)
    return recvbuf
end

function MPI.Allreduce!(sendrecvbuf::CUDA.AnyCuArray, op, c::NCCLCommunicator)
    host_buffer = Array(sendrecvbuf)
    MPI.Allreduce!(host_buffer, op, c.mpi)
    copyto!(sendrecvbuf, host_buffer)
    return sendrecvbuf
end

MPI.Allreduce(sendbuf::CUDA.AnyCuArray, op, c::NCCLCommunicator) = MPI.Allreduce(Array(sendbuf), op, c.mpi)

const NCCLReductionOperator = Union{typeof(+), typeof(*), typeof(max), typeof(min)}
const NCCLReducibleArray = CUDA.DenseCuArray{<:Union{Int8, UInt8, Int32, UInt32, Int64, UInt64, Float16, Float32, Float64}}

# Reductions that NCCL supports stay on the device, ordered on the task's stream.
MPI.Allreduce!(sendbuf::NCCLReducibleArray, recvbuf::NCCLReducibleArray, op::NCCLReductionOperator, c::NCCLCommunicator) =
    NCCL.Allreduce!(sendbuf, recvbuf, op, c.nccl; stream = CUDA.stream())

MPI.Allreduce!(sendrecvbuf::NCCLReducibleArray, op::NCCLReductionOperator, c::NCCLCommunicator) =
    NCCL.Allreduce!(sendrecvbuf, op, c.nccl; stream = CUDA.stream())

function MPI.Bcast!(buf::CUDA.AnyCuArray, c::NCCLCommunicator; kwargs...)
    host_buffer = Array(buf)
    MPI.Bcast!(host_buffer, c.mpi; kwargs...)
    copyto!(buf, host_buffer)
    return buf
end

#####
##### Type aliases for dispatch
#####

const NCCLDistributedArchitecture = Distributed{<:GPU, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:NCCLCommunicator}
const NCCLDistributedGrid{FT, TX, TY, TZ}  = Oceananigans.Grids.AbstractGrid{FT, TX, TY, TZ, <:NCCLDistributedArchitecture}
const NCCLDistributedField = Oceananigans.Fields.Field{<:Any, <:Any, <:Any, <:Any, <:NCCLDistributedGrid}

# NCCL reductions are ordered on the device stream, and the host-staged ones copy through it.
DC.synchronize_before_reduction!(::NCCLDistributedArchitecture) = nothing

#####
##### NCCLDistributed constructor
#####

function DC.NCCLDistributed(child_arch = GPU(); partition = nothing, kwargs...)
    mpi_arch = DC.distributed_architecture(child_arch; partition, kwargs...)
    nccl_comm = create_nccl_comm_from_mpi(mpi_arch.communicator)
    comm_stream = CUDA.CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
    nccl_communicator = NCCLCommunicator(nccl_comm, mpi_arch.communicator, comm_stream)

    S = mpi_arch isa DC.SynchronizedDistributed
    arch = Distributed{S}(mpi_arch.child_architecture,
                          mpi_arch.partition,
                          mpi_arch.ranks,
                          mpi_arch.local_rank,
                          mpi_arch.local_index,
                          mpi_arch.connectivity,
                          nccl_communicator,
                          mpi_arch.field_count,
                          mpi_arch.devices)

    DC.validate_distributed_configuration(arch)

    return arch
end

#####
##### distributed_fill_halo_event! for NCCLDistributedGrid
#####
##### Sync mode (async=false):  pack → NCCL on comm_stream → wait → unpack
##### Async mode (async=true):  pack → NCCL on comm_stream → defer unpack
#####   Interior computation proceeds on default stream while NCCL transfers on comm_stream.
#####   synchronize_communication! later waits for comm_stream and unpacks.
#####

# Storage for pending async unpacks: (data, buffers, grid, side, event) tuples
const pending_unpacks = Vector{Any}()
const pending_unpacks_lock = ReentrantLock()

function DC.distributed_fill_halo_event!(c, kernel!::DistributedFillHalo, bcs, loc,
                                         arch::NCCLDistributedArchitecture, grid, buffers, args;
                                         async = false, only_local_halos = false,
                                         fill_open_bcs = true, kwargs...)
    only_local_halos && return nothing

    communicator = arch.communicator
    nccl_comm = communicator.nccl
    buffer_side = kernel!.side

    # Pack send buffers, then make comm_stream wait for the pack to complete.
    DC.fill_send_buffers!(c, buffers, grid, buffer_side)
    pack_done = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
    CUDA.record(pack_done)
    CUDA.wait(pack_done, communicator.comm_stream)

    NCCL.groupStart()
    enqueue_nccl_send_recv!(kernel!, bcs, nccl_comm, buffers; stream=communicator.comm_stream)
    NCCL.groupEnd()

    comm_done = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
    CUDA.record(comm_done, communicator.comm_stream)

    if async
        lock(pending_unpacks_lock) do
            push!(pending_unpacks, (; c, buffers, grid, side=buffer_side, event=comm_done))
        end
        return nothing
    end

    # Sync: have the default stream wait for this fill's NCCL ops, then unpack.
    CUDA.wait(comm_done, CUDA.stream())
    DC.recv_from_buffers!(c, buffers, grid, buffer_side)
    return nothing
end

#####
##### synchronize_communication! for NCCLDistributedField
#####
##### Waits for async NCCL comm_stream to complete, then unpacks recv buffers.
#####

function DC.synchronize_communication!(field::NCCLDistributedField)
    arch = AC.architecture(field.grid)

    # Synchronize when using heterogeneous NCCL/MPI
    DC.wait_for_messages!(field)

    lock(pending_unpacks_lock) do
        if !isempty(pending_unpacks)
            # Wait on each fill's completion event before unpacking; this also
            # fences the next iteration's packs behind the finished transfers.
            for pending in pending_unpacks
                CUDA.wait(pending.event, CUDA.stream())
                DC.recv_from_buffers!(pending.c, pending.buffers, pending.grid, pending.side)
            end
            empty!(pending_unpacks)
        end
    end
    return nothing
end

#####
##### NCCL corner communication
#####

function DC.fill_corners!(c, connectivity, arch::NCCLDistributedArchitecture,
                          grid, buffers; only_local_halos=false, kw...)
    only_local_halos && return nothing

    isnothing(connectivity.southwest) && isnothing(connectivity.southeast) &&
    isnothing(connectivity.northwest) && isnothing(connectivity.northeast) && return nothing

    DC.fill_send_buffers!(c, buffers, grid, Val(:corners))

    nccl_comm = arch.communicator.nccl
    # NCCL pairs messages by post order per peer, so receive in the reverse of the send order: what arrives
    # in corner X was sent as the peer's opposite corner, and on a 2×2 partition all corners share one peer.
    NCCL.groupStart()
    nccl_corner_send!(nccl_comm, connectivity.southwest, buffers.southwest)
    nccl_corner_send!(nccl_comm, connectivity.southeast, buffers.southeast)
    nccl_corner_send!(nccl_comm, connectivity.northwest, buffers.northwest)
    nccl_corner_send!(nccl_comm, connectivity.northeast, buffers.northeast)
    nccl_corner_recv!(nccl_comm, connectivity.northeast, buffers.northeast)
    nccl_corner_recv!(nccl_comm, connectivity.northwest, buffers.northwest)
    nccl_corner_recv!(nccl_comm, connectivity.southeast, buffers.southeast)
    nccl_corner_recv!(nccl_comm, connectivity.southwest, buffers.southwest)
    NCCL.groupEnd()

    DC.recv_from_buffers!(c, buffers, grid, Val(:corners))
    return nothing
end

function nccl_corner_send!(nccl_comm, corner_rank, buffers)
    isnothing(corner_rank) || isnothing(buffers) || NCCL.Send(nccl_buffer(buffers.send), nccl_comm; dest=corner_rank)
    return nothing
end

function nccl_corner_recv!(nccl_comm, corner_rank, buffers)
    isnothing(corner_rank) || isnothing(buffers) || NCCL.Recv!(nccl_buffer(buffers.recv), nccl_comm; source=corner_rank)
    return nothing
end

#####
##### Enqueue NCCL Send/Recv (called inside groupStart/groupEnd)
#####

# NCCL has no Bool dtype; reinterpret as UInt8 (same size)
nccl_buffer(a::AbstractArray{Bool}) = reinterpret(UInt8, a)
nccl_buffer(a) = a

function _nccl_send_recv_pair!(buf, bc, nccl_comm; stream_kw...)
    isnothing(buf) && return nothing
    NCCL.Send(nccl_buffer(buf.send), nccl_comm; dest=bc.condition.to, stream_kw...)
    NCCL.Recv!(nccl_buffer(buf.recv), nccl_comm; source=bc.condition.to, stream_kw...)
    return nothing
end

# NCCL matches Send/Recv by post order per peer, not by tag. When west and
# east share one peer (2-rank periodic axis), reversing recv order relative
# to send order pairs each side with the opposite-side recv on the peer, as
# MPI's send_tag/recv_tag scheme does; no-op when the peers differ.
function _nccl_send_recv_dual!(buf1, bc1, buf2, bc2, nccl_comm; stream_kw...)
    isnothing(buf1) && return _nccl_send_recv_pair!(buf2, bc2, nccl_comm; stream_kw...)
    isnothing(buf2) && return _nccl_send_recv_pair!(buf1, bc1, nccl_comm; stream_kw...)
    NCCL.Send(nccl_buffer(buf1.send), nccl_comm; dest=bc1.condition.to, stream_kw...)
    NCCL.Send(nccl_buffer(buf2.send), nccl_comm; dest=bc2.condition.to, stream_kw...)
    NCCL.Recv!(nccl_buffer(buf2.recv), nccl_comm; source=bc2.condition.to, stream_kw...)
    NCCL.Recv!(nccl_buffer(buf1.recv), nccl_comm; source=bc1.condition.to, stream_kw...)
    return nothing
end

function enqueue_nccl_send_recv!(::DistributedFillHalo{<:WestAndEast}, bcs, nccl_comm, bufs; stream_kw...)
    _nccl_send_recv_dual!(bufs.west, bcs[1], bufs.east, bcs[2], nccl_comm; stream_kw...)
    return nothing
end

function enqueue_nccl_send_recv!(::DistributedFillHalo{<:SouthAndNorth}, bcs, nccl_comm, bufs; stream_kw...)
    _nccl_send_recv_dual!(bufs.south, bcs[1], bufs.north, bcs[2], nccl_comm; stream_kw...)
    return nothing
end

for (side, side_sym) in ((West, :west), (East, :east), (South, :south), (North, :north))
    @eval function enqueue_nccl_send_recv!(::DistributedFillHalo{<:$side}, bcs, nccl_comm, bufs; stream_kw...)
        _nccl_send_recv_pair!(bufs.$side_sym, bcs[1], nccl_comm; stream_kw...)
        return nothing
    end
end

enqueue_nccl_send_recv!(::DistributedFillHalo{<:BottomAndTop}, args...; kw...) = nothing
enqueue_nccl_send_recv!(::DistributedFillHalo{<:Bottom}, args...; kw...) = nothing
enqueue_nccl_send_recv!(::DistributedFillHalo{<:Top}, args...; kw...) = nothing
