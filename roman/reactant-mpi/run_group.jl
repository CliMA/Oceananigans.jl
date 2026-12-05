# usage:
#
#     XLA_REACTANT_GPU_MEM_FRACTION=0.1 XLA_REACTANT_GPU_PREALLOCATE=false MPI_TEST=true TEST_ARCHITECTURE=CPU CUDA_VISIBLE_DEVICES=-1 mpiexecjl -n 4 julia --color=yes --project run_group.jl
#

mpi_test = true
group = get(ENV, "TEST_GROUP", "distributed_reactant")
include(joinpath(@__DIR__, "..", "..", "test", "setup", "run_mpi_tests.jl"))
