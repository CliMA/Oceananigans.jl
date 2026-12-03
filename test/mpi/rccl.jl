using MPI
MPI.Init(threadlevel=:multiple)

using Random
Random.seed!(1234)

include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using AMDGPU

# `TEST_ARCHITECTURE=GPU` selects CUDA, so these tests run on AMD GPUs whenever AMDGPU is functional.
if !AMDGPU.functional()
    @info "RCCL extension tests require an AMD GPU — skipping."
else
    using RCCL
    using Oceananigans.DistributedComputations: RCCLDistributed

    collective_library_name = "RCCL"
    collective_distributed(; partition) = RCCLDistributed(GPU(AMDGPU.ROCBackend()); partition)
    synchronize_test_device() = AMDGPU.synchronize()

    include(joinpath(@__DIR__, "collective_communication.jl"))
end
