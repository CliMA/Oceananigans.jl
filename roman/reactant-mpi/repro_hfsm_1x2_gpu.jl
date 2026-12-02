# Only the HFSM Partition(1, 2) case from quick_reactant_mpi_gpu.jl, which aborts in XLA's PriorityFusion.
#
# usage (extra XLA flags via EXTRA_XLA_FLAGS, per-pass HLO dumps via XLA_DUMP_DIR):
#
#     XLA_REACTANT_GPU_MEM_FRACTION=0.4 XLA_REACTANT_GPU_PREALLOCATE=false TEST_ARCHITECTURE=GPU mpiexecjl -n 2 julia --project repro_hfsm_1x2_gpu.jl

using MPI
MPI.Init()
rank = MPI.Comm_rank(MPI.COMM_WORLD)
dump_flags = if haskey(ENV, "XLA_DUMP_DIR")
    "--xla_dump_to=$(joinpath(ENV["XLA_DUMP_DIR"], "rank$rank")) --xla_dump_hlo_as_text --xla_dump_hlo_pass_re=.* "
else
    ""
end
ENV["XLA_FLAGS"] = dump_flags * get(ENV, "EXTRA_XLA_FLAGS", "")

using Reactant
Reactant.initialize_nccl_comm!(MPI.COMM_WORLD)

const test_dir = "/mnt2/romanlee/codes/Oceananigans.jl/test"
include(joinpath(test_dir, "setup", "reactant_test_utils.jl"))
include(joinpath(test_dir, "setup", "reactant_correctness_utils.jl"))
include(joinpath(test_dir, "setup", "reactant_mpi_correctness_utils.jl"))

using CUDA

@testset "HFSM Partition(1, 2)" begin
    @time "HFSM 1×2 (Bounded, Bounded, Bounded)" test_mpi_hydrostatic_free_surface_model(Partition(1, 2), (Bounded, Bounded, Bounded); Nx=16, Ny=16)
end
