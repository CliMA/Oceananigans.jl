include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))
include(joinpath(@__DIR__, "..", "setup", "distributed_tests_utils.jl"))

using MPI

distributed_tests_utils = joinpath(@__DIR__, "..", "setup", "distributed_tests_utils.jl")

function run_mpi_script(script, nranks)
    mktempdir() do dir
        path = joinpath(dir, "script.jl")
        write(path, script)
        run(`$(mpiexec()) -n $nranks $(Base.julia_cmd()) -O0 $path`)
    end
    return nothing
end

partitions = ((4, 1), (1, 4), (2, 2))

conformal_conic_grid_script = """
    using MPI
    MPI.Init(threadlevel=:multiple)
    using Test

    include($(repr(distributed_tests_utils)))

    using Oceananigans.Grids: Closed, Connected, TwoSided, halo_size, topology, with_halo

    kwargs = $conformal_conic_kwargs
    global_grid = ConformalConicGrid(; kwargs...)
    Nx, Ny, _ = size(global_grid)

    metrics = (:λᶜᶜᵃ, :λᶠᶜᵃ, :λᶜᶠᵃ, :λᶠᶠᵃ, :φᶜᶜᵃ, :φᶠᶜᵃ, :φᶜᶠᵃ, :φᶠᶠᵃ,
               :Δxᶜᶜᵃ, :Δxᶠᶜᵃ, :Δxᶜᶠᵃ, :Δxᶠᶠᵃ, :Δyᶜᶜᵃ, :Δyᶠᶜᵃ, :Δyᶜᶠᵃ, :Δyᶠᶠᵃ,
               :Azᶜᶜᵃ, :Azᶠᶜᵃ, :Azᶜᶠᵃ, :Azᶠᶠᵃ, :Δx⁻¹ᶜᶜᵃ, :Δy⁻¹ᶜᶜᵃ, :Az⁻¹ᶜᶜᵃ)

    for (Rx, Ry) in $partitions
        arch = Distributed(CPU(); partition = Partition(Rx, Ry))
        local_grid = ConformalConicGrid(arch; kwargs...)

        nx, ny, _ = size(local_grid)
        Hx, Hy, _ = halo_size(local_grid)
        rx, ry, _ = arch.local_index
        i₀, j₀ = (rx - 1) * nx, (ry - 1) * ny

        side(r, R) = TwoSided{r == 1 ? Closed : Connected, r == R ? Closed : Connected}
        @test topology(local_grid, 1) == side(rx, Rx)
        @test topology(local_grid, 2) == side(ry, Ry)
        @test eltype(ConformalConicGrid(arch, Float32; kwargs...)) == Float32

        # Coordinates and metrics, halos included, are those of the global grid at the same indices
        for var in metrics
            local_metric  = getproperty(local_grid, var)[1-Hx:nx+Hx, 1-Hy:ny+Hy]
            global_metric = getproperty(global_grid, var)[i₀+1-Hx:i₀+nx+Hx, j₀+1-Hy:j₀+ny+Hy]
            @test local_metric ≈ global_metric
        end

        wide_grid = with_halo((6, 6, 4), local_grid)
        @test halo_size(wide_grid) == (6, 6, 4)
        @test wide_grid.λᶜᶜᵃ[1-6:nx+6, 1-6:ny+6] ≈ global_grid.λᶜᶜᵃ[i₀-5:i₀+nx+6, j₀-5:j₀+ny+6]

        reconstructed_grid = reconstruct_global_grid(local_grid)
        @test size(reconstructed_grid) == size(global_grid)
        @test reconstructed_grid.Azᶜᶜᵃ[1:Nx, 1:Ny] ≈ global_grid.Azᶜᶜᵃ[1:Nx, 1:Ny]
    end
"""

conformal_conic_simulation_script(Rx, Ry, filename) = """
    using MPI
    MPI.Init(threadlevel=:multiple)

    include($(repr(distributed_tests_utils)))

    arch = Distributed(CPU(), partition = Partition($Rx, $Ry))
    run_distributed_conformal_conic_grid(arch, $(repr(filename)))
"""

@testset "Test distributed ConformalConicGrid" begin
    run_mpi_script(conformal_conic_grid_script, 4)
end

@testset "Test distributed ConformalConicGrid simulations" begin
    model = run_conformal_conic_simulation(ConformalConicGrid(; conformal_conic_kwargs...))

    us = interior(model.velocities.u, :, :, 1)
    vs = interior(model.velocities.v, :, :, 1)
    cs = interior(model.tracers.c, :, :, 1)
    ηs = interior(model.free_surface.displacement, :, :, 1)

    dir = mktempdir()

    for (Rx, Ry) in partitions
        filename = joinpath(dir, "distributed_conformal_conic_$(Rx)x$(Ry).jld2")
        run_mpi_script(conformal_conic_simulation_script(Rx, Ry, filename), 4)

        up = jldopen(filename)["u"]
        vp = jldopen(filename)["v"]
        cp = jldopen(filename)["c"]
        ηp = jldopen(filename)["η"]

        @test all(us .≈ up)
        @test all(vs .≈ vp)
        @test all(cs .≈ cp)
        @test all(ηs .≈ ηp)
    end

    rm(dir; recursive=true)
end
