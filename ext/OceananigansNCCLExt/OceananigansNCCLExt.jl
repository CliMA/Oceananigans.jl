module OceananigansNCCLExt

using CUDA: CUDA
using NCCL: NCCL
using Oceananigans.DistributedComputations: DistributedComputations as DC, NCCLLibrary

# The communication logic lives in `DistributedComputations/collective_communication.jl`;
# this extension implements its library interface with NCCL and CUDA.

DC.library_loaded(::NCCLLibrary) = true

DC.collective_unique_id(::NCCLLibrary) = NCCL.UniqueID().internal

DC.collective_communicator(::NCCLLibrary, nranks, rank, unique_id) =
    NCCL.Communicator(nranks, rank; unique_id=NCCL.UniqueID(unique_id))

DC.destroy_collective_communicator(::NCCLLibrary, communicator) = NCCL.destroy(communicator)

DC.synchronize_collective_device(::NCCLLibrary) = CUDA.synchronize()

DC.communication_stream(::NCCLLibrary) = CUDA.CuStream(; flags=CUDA.STREAM_NON_BLOCKING)

DC.current_stream(::NCCLLibrary) = CUDA.stream()

function DC.record_stream_event(::NCCLLibrary, stream)
    event = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
    CUDA.record(event, stream)
    return event
end

DC.wait_for_stream_event!(::NCCLLibrary, event, stream) = CUDA.wait(event, stream)

DC.collective_group_start(::NCCLLibrary) = NCCL.groupStart()
DC.collective_group_end(::NCCLLibrary) = NCCL.groupEnd()

DC.collective_send!(::NCCLLibrary, communicator, pointer, count, T, peer, stream) =
    NCCL.LibNCCL.ncclSend(pointer, count, NCCL.ncclDataType_t(T), peer, communicator.handle, stream)

DC.collective_recv!(::NCCLLibrary, communicator, pointer, count, T, peer, stream) =
    NCCL.LibNCCL.ncclRecv(pointer, count, NCCL.ncclDataType_t(T), peer, communicator.handle, stream)

end # module
