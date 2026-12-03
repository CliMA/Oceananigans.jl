# Representative subset of test/mpi/reactant_correctness.jl for iterating during development.
#
# usage:
#
#     XLA_REACTANT_GPU_MEM_FRACTION=0.1 XLA_REACTANT_GPU_PREALLOCATE=false MPI_TEST=true TEST_ARCHITECTURE=CPU CUDA_VISIBLE_DEVICES=-1 mpiexecjl -n 4 julia --color=yes --project quick_reactant_mpi.jl
#

# Mirrors test/setup/run_mpi_tests.jl, which runs before test/mpi/reactant_correctness.jl in CI
include(joinpath(@__DIR__, "..", "..", "test", "setup", "dependencies_for_runtests.jl"))
reset_cuda_if_necessary()

using MPI
using Reactant

# Assigns one GPU per rank and sets up NCCL; must run before reactant_test_utils.jl creates the GPU client
if get(ENV, "TEST_ARCHITECTURE", "CPU") == "GPU"
    MPI.Initialized() || MPI.Init(threadlevel=:multiple)
    Reactant.initialize_nccl_comm!(MPI.COMM_WORLD)
end

const test_dir = joinpath(@__DIR__, "..", "..", "test")
include(joinpath(test_dir, "setup", "reactant_test_utils.jl"))
include(joinpath(test_dir, "setup", "reactant_correctness_utils.jl"))
include(joinpath(test_dir, "setup", "reactant_mpi_correctness_utils.jl"))

using CUDA

@testset "Quick Reactant MPI correctness" begin
    # Corners, the same rank as west and east neighbour, and the case that exposed the receive ordering bug
    @testset "fill_halo_regions! 2×2 PPB" begin
        @time "2×2 PPB fill" test_mpi_fill_halo_regions(rectilinear_grid, Partition(2, 2), (Periodic, Periodic, Bounded))
    end

    # Distinct neighbours and Bounded edges
    @testset "fill_halo_regions! 4×1 PBB" begin
        @time "4×1 PBB fill" test_mpi_fill_halo_regions(rectilinear_grid, Partition(4), (Periodic, Bounded, Bounded))
    end

    @testset "untraced fill_halo_regions! 2×2 PPB" begin
        @time "untraced 2×2 PPB fill" test_mpi_fill_halo_regions(rectilinear_grid, Partition(2, 2), (Periodic, Periodic, Bounded); traced=false)
    end

    @testset "compute_simple_Gu! lat-lon PBB" begin
        @time "lat-lon PBB Gu" test_mpi_compute_simple_Gu(latitude_longitude_grid, (Periodic, Bounded, Bounded), HydrostaticSphericalCoriolis())
    end
end
