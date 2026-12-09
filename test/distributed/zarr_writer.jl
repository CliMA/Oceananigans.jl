include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using MPI
using Zarr

#####
##### ZarrWriter under MPI: driver test that launches mpiexec and verifies
##### the resulting Zarr store via a serial reader.
#####

const ZARR_MPI_WORKER = joinpath(@__DIR__, "..", "setup", "distributed_zarr_writer_tests.jl")

function run_zarr_mpi(nranks::Int, partition::String, out_path::String; split=false)
    isdir(out_path) && rm(out_path; recursive=true, force=true)
    split_flag = split ? `--split` : ``
    log = read(`$(MPI.mpiexec()) -n $nranks $(Base.julia_cmd()) -O0 --project=$(Base.active_project()) $ZARR_MPI_WORKER --partition $partition --output $out_path $split_flag`,
               String)
    return log
end

@testset "ZarrWriter [MPI]" begin
    @info "  Testing ZarrWriter under MPI (mpiexec-driven)..."

    @testset "Partition(x=2)" begin
        path = abspath("test_dist_zarr_x.zarr")
        log = run_zarr_mpi(2, "x", path)
        @test occursin("DISTRIBUTED_ZARR_OK", log)

        g = Zarr.zopen(path)
        @test "time" in keys(g.arrays)
        @test "u" in keys(g.arrays)
        times = g["time"][:]
        @test length(times) == 3
        @test times ≈ [0.0, 1.0, 2.0]

        # Global shape: (Nx_total, Ny_total, Nz, Nt) = (8, 8, 4, 3)
        u_arr = g["u"]
        @test size(u_arr) == (8, 8, 4, 3)

        # Rank topology recorded
        @test g.attrs["rank_topology"] == [2, 1, 1]

        # FieldTimeSeries reads the full global field
        u_fts = FieldTimeSeries(path, "u")
        @test length(u_fts.times) == 3
        @test size(u_fts.grid) == (8, 8, 4)

        rm(path; recursive=true, force=true)
    end

    @testset "Partition(y=2)" begin
        path = abspath("test_dist_zarr_y.zarr")
        log = run_zarr_mpi(2, "y", path)
        @test occursin("DISTRIBUTED_ZARR_OK", log)

        g = Zarr.zopen(path)
        @test size(g["u"]) == (8, 8, 4, 3)
        @test g.attrs["rank_topology"] == [1, 2, 1]
        rm(path; recursive=true, force=true)
    end

    @testset "Partition(y=2), Bounded y: uneven Face-y slabs" begin
        # v at y faces has 9 points: 4 on the first rank and 5 on the second. The default chunk
        # length in y must follow the rank offset (4), not gcd(4, 5) = 1 (one chunk per row).
        path = abspath("test_dist_zarr_ybounded.zarr")
        log = run_zarr_mpi(2, "ybounded", path)
        @test occursin("DISTRIBUTED_ZARR_OK", log)

        g = Zarr.zopen(path)
        v_arr = g["v"]
        @test size(v_arr) == (8, 9, 4, 3)
        @test v_arr.metadata.chunks == (8, 4, 4, 1)

        # Interior faces hold v = 1 + y, written by whichever rank owns them
        yᶠ = (0:8) ./ 8
        v1 = v_arr[:, :, :, 1]
        @test all(v1[:, j, :] ≈ fill(1 + yᶠ[j], 8, 4) for j in 2:8)

        rm(path; recursive=true, force=true)
    end

    @testset "Partition(x=2, y=2)" begin
        path = abspath("test_dist_zarr_xy.zarr")
        log = run_zarr_mpi(4, "xy", path)
        @test occursin("DISTRIBUTED_ZARR_OK", log)

        g = Zarr.zopen(path)
        @test size(g["u"]) == (8, 8, 4, 3)
        @test g.attrs["rank_topology"] == [2, 2, 1]
        rm(path; recursive=true, force=true)
    end

    @testset "Partition(x=2), file splitting" begin
        # Starting a new file sets up the global grid, which needs every rank (an MPI collective).
        # This used to hang when only the root rank started the new file.
        path = abspath("test_dist_zarr_split.zarr")
        part_paths = [replace(path, r".zarr$" => "_part$(n).zarr") for n in 1:2]
        foreach(p -> rm(p; recursive=true, force=true), part_paths)
        log = run_zarr_mpi(2, "x", path; split=true)
        @test occursin("DISTRIBUTED_ZARR_OK split", log)

        g1 = Zarr.zopen(part_paths[1])
        g2 = Zarr.zopen(part_paths[2])
        @test g1["time"][:] == [0.0, 1.0]
        @test g2["time"][:] == [2.0, 3.0]
        @test size(g2["u"]) == (8, 8, 4, 2)
        @test g2.attrs["rank_topology"] == [2, 1, 1]
        foreach(p -> rm(p; recursive=true, force=true), part_paths)
    end
end
