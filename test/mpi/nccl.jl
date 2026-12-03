using MPI
MPI.Init(threadlevel=:multiple)

using Random
Random.seed!(1234)

include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

if child_arch isa CPU
    @info "NCCL extension tests require GPU — skipping on CPU."
else
    using CUDA
    using NCCL
    using Oceananigans.DistributedComputations: NCCLDistributed

    collective_library_name = "NCCL"
    collective_distributed(; partition) = NCCLDistributed(GPU(); partition)
    synchronize_test_device() = CUDA.synchronize()

    include(joinpath(@__DIR__, "collective_communication.jl"))
end
