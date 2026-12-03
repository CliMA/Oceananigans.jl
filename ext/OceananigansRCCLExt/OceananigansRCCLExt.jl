module OceananigansRCCLExt

using AMDGPU: AMDGPU
using RCCL: RCCL
using Oceananigans.Architectures: GPU
using Oceananigans.DistributedComputations: DistributedComputations as DC, RCCLLibrary

# The communication logic lives in `DistributedComputations/collective_communication.jl`;
# this extension implements its library interface with RCCL and AMDGPU.

DC.RCCLDistributed(; kwargs...) = DC.RCCLDistributed(GPU(AMDGPU.ROCBackend()); kwargs...)

DC.library_loaded(::RCCLLibrary) = true

DC.collective_unique_id(::RCCLLibrary) = RCCL.UniqueID().internal

DC.collective_communicator(::RCCLLibrary, nranks, rank, unique_id) =
    RCCL.Communicator(nranks, rank; unique_id=RCCL.UniqueID(unique_id))

DC.destroy_collective_communicator(::RCCLLibrary, communicator) = RCCL.destroy(communicator)

DC.synchronize_collective_device(::RCCLLibrary) = AMDGPU.synchronize()

# AMDGPU launches kernels on a task-local stream rather than the null stream,
# so a stream with default flags already runs concurrently with them.
DC.communication_stream(::RCCLLibrary) = AMDGPU.HIPStream()

DC.current_stream(::RCCLLibrary) = AMDGPU.stream()

# `HIPEvent(stream)` records the event on `stream`.
DC.record_stream_event(::RCCLLibrary, stream) = AMDGPU.HIP.HIPEvent(stream)

DC.wait_for_stream_event!(::RCCLLibrary, event, stream) = AMDGPU.HIP.hipStreamWaitEvent(stream.stream, event.handle, 0)

DC.collective_group_start(::RCCLLibrary) = RCCL.groupStart()
DC.collective_group_end(::RCCLLibrary) = RCCL.groupEnd()

DC.collective_send!(::RCCLLibrary, communicator, pointer, count, T, peer, stream) =
    RCCL.LibRCCL.ncclSend(pointer, count, RCCL.ncclDataType_t(T), peer, communicator.handle, stream.stream)

DC.collective_recv!(::RCCLLibrary, communicator, pointer, count, T, peer, stream) =
    RCCL.LibRCCL.ncclRecv(pointer, count, RCCL.ncclDataType_t(T), peer, communicator.handle, stream.stream)

end # module
