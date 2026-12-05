# test/mpi/reactant_correctness.jl on 2 ranks, one GPU each.
#
# usage:
#
#     XLA_REACTANT_GPU_MEM_FRACTION=0.4 XLA_REACTANT_GPU_PREALLOCATE=false TEST_ARCHITECTURE=GPU mpiexecjl -n 2 julia --color=yes --project quick_reactant_mpi_gpu.jl
#
# With 2 ranks there is no 2×2 partition, so corner exchanges and the distributed tripolar fold
# (which needs an x partition) are not covered here.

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

rank = MPI.Comm_rank(MPI.COMM_WORLD)
rank == 0 && @info "child_arch = $child_arch, Reactant devices = $(Reactant.devices())"

@testset "Reactant MPI correctness on 2 ranks" begin
    partitions = (Partition(2), Partition(1, 2))
    rectilinear_topologies = ((Periodic, Periodic, Bounded), (Periodic, Bounded, Bounded), (Bounded, Bounded, Bounded))
    latitude_longitude_topologies = ((Periodic, Bounded, Bounded), (Bounded, Bounded, Bounded))

    grids = ((rectilinear_grid, rectilinear_topologies, FPlane(f=1e-4)),
             (latitude_longitude_grid, latitude_longitude_topologies, HydrostaticSphericalCoriolis()))

    @testset "fill_halo_regions! on $make_grid with $partition, topology=$topology" for (make_grid, grid_topologies, _) in grids,
                                                                                         partition in partitions,
                                                                                         topology in grid_topologies
        @time "fill $make_grid $(partition.x)×$(partition.y) $topology" test_mpi_fill_halo_regions(make_grid, partition, topology)
    end

    # Partition(1, 2) folds locally on the north rank
    @testset "fill_halo_regions! on TripolarGrid, fold=$fold" for fold in ((CenterFolded, UPivot), (CenterFolded, TPivot), (FaceFolded, FPivot))
        @time "fill tripolar $fold" test_mpi_fill_halo_regions(tripolar_grid, Partition(1, 2), fold)
    end

    @testset "untraced fill_halo_regions!" begin
        @time "untraced fill" test_mpi_fill_halo_regions(rectilinear_grid, Partition(2), (Periodic, Periodic, Bounded); traced=false)
    end

    @testset "compute_simple_Gu! on $make_grid with $partition, topology=$topology" for (make_grid, grid_topologies, coriolis) in grids,
                                                                                        partition in partitions,
                                                                                        topology in grid_topologies
        @time "Gu $make_grid $(partition.x)×$(partition.y) $topology" test_mpi_compute_simple_Gu(make_grid, topology, coriolis; partition)
    end

    # 32×32 on Partition(2) gives 16×32 local grids (uncapped extended halos); 16×16 on Partition(1, 2) gives 16×8 (capped)
    hydrostatic_cases = ((Partition(2), (Periodic, Bounded, Bounded), 32),
                         (Partition(1, 2), (Bounded, Bounded, Bounded), 16))

    @testset "HydrostaticFreeSurfaceModel time stepping with $partition, topology=$topology" for (partition, topology, N) in hydrostatic_cases
        @time "HFSM $(partition.x)×$(partition.y) $topology" test_mpi_hydrostatic_free_surface_model(partition, topology; Nx=N, Ny=N)
    end
end
