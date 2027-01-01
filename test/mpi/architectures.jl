include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using MPI
using Oceananigans.DistributedComputations
using Oceananigans.Architectures: cpu_architecture
using Oceananigans.DistributedComputations: child_architecture, partition, reconstruct_global_grid
using Oceananigans.Grids: λnode, φnode, LatitudeLongitudeRotation, geographic_sine_latitude, with_halo
using Oceananigans.Operators: rotation_angle
using Oceananigans.Operators: Azᶜᶜᶜ, Δxᶠᶜᶜ
using CUDA

@testset "Distributed macros" begin
    rank = MPI.Comm_rank(MPI.COMM_WORLD)

    @onrank 0 begin
        @test rank == 0
    end

    @root begin
        @test rank == 0
    end

    @onrank 1 begin
        @test rank == 1
    end

    @onrank 2 begin
        @test rank == 2
    end

    @onrank 3 begin
        @test rank == 3
    end

    a = Int[]

    @distribute for i in 1:10
        push!(a, i)
    end

    @root begin
        @test a == [1, 5, 9]
    end

    @onrank 1 begin
        @test a == [2, 6, 10]
    end

    @onrank 2 begin
        @test a == [3, 7]
    end

    @onrank 3 begin
        @test a == [4, 8]
    end

    split_comm = MPI.Comm_split(MPI.COMM_WORLD, rank % 2, rank)

    a = Int[]

    @distribute split_comm for i in 1:10
        push!(a, i)
    end

    @onrank split_comm 0 @test a == [1, 3, 5, 7, 9]
    @onrank split_comm 1 @test a == [2, 4, 6, 8, 10]
end

@testset "Distributed grids have the nodes of the global grid" begin
    kw = (size = (140, 92, 2), longitude = (-76 + 2/12, -64 - 2/12), latitude = (34 + 2/12, 42 - 2/12), z = (-10, 0), halo = (3, 3, 3))

    for arch in archs
        grid = LatitudeLongitudeGrid(child_architecture(arch); kw...)
        local_grid = LatitudeLongitudeGrid(arch; kw...)
        Nx, Ny, _ = size(local_grid)

        for f in ((i, j, g) -> λnode(i, j, 1, g, Face(), Center(), Center()),
                  (i, j, g) -> φnode(i, j, 1, g, Center(), Center(), Center()),
                  (i, j, g) -> Azᶜᶜᶜ(i, j, 1, g),
                  (i, j, g) -> Δxᶠᶜᶜ(i, j, 1, g))

            global_values = [f(i, j, grid) for i in 1:grid.Nx, j in 1:grid.Ny, k in 1:1]
            local_values = [f(i, j, local_grid) for i in 1:Nx, j in 1:Ny, k in 1:1]
            @test local_values == partition(global_values, cpu_architecture(arch), size(local_values))
        end

        # The interior node views slice past the halo entries the arrays hold, which for the latitude of a
        # distributed grid is one more than the grid's halo.
        local_λ = [λ for λ in λnodes(local_grid, Center()), j in 1:Ny, k in 1:1]
        local_φ = [φ for i in 1:Nx, φ in φnodes(local_grid, Center()), k in 1:1]
        @test local_λ == partition([λ for λ in λnodes(grid, Center()), j in 1:grid.Ny, k in 1:1], cpu_architecture(arch), size(local_λ))
        @test local_φ == partition([φ for i in 1:grid.Nx, φ in φnodes(grid, Center()), k in 1:1], cpu_architecture(arch), size(local_φ))
    end
end

@testset "Distributed rotated grids have the nodes of the global grid" begin
    rotation = LatitudeLongitudeRotation((70, 55))
    kw = (size = (48, 24, 2), longitude = (0, 360), latitude = (-75, 75), z = (-10, 0), halo = (3, 3, 3), rotation)
    C, F = Center(), Face()

    for arch in archs
        grid = LatitudeLongitudeGrid(child_architecture(arch); kw...)
        local_grid = LatitudeLongitudeGrid(arch; kw...)
        Nx, Ny, _ = size(local_grid)
        @test local_grid.orientation == grid.orientation

        for f in ((i, j, g) -> λnode(i, j, 1, g, F, C, C),
                  (i, j, g) -> φnode(i, j, 1, g, C, F, C),
                  (i, j, g) -> geographic_sine_latitude(i, j, g, F, F),
                  (i, j, g) -> rotation_angle(i, j, g, C, C),
                  (i, j, g) -> Azᶜᶜᶜ(i, j, 1, g),
                  (i, j, g) -> Δxᶠᶜᶜ(i, j, 1, g))

            global_values = [f(i, j, grid) for i in 1:grid.Nx, j in 1:grid.Ny, k in 1:1]
            local_values = [f(i, j, local_grid) for i in 1:Nx, j in 1:Ny, k in 1:1]
            @test local_values ≈ partition(global_values, cpu_architecture(arch), size(local_values))
        end

        global_grid = reconstruct_global_grid(local_grid)
        @test global_grid.orientation == grid.orientation
        @test with_halo((4, 4, 4), local_grid).orientation == grid.orientation
    end
end

@testset "Reconstructed distributed grids equal the global grid" begin
    topologies = ((Periodic, Periodic, Bounded),
                  (Periodic, Bounded, Bounded),
                  (Bounded, Periodic, Bounded),
                  (Bounded, Bounded, Bounded))

    for arch in archs, topology in topologies
        child_arch = child_architecture(arch)

        kw = (size = (100, 100, 2), extent = (1, 2, 3), topology = topology)
        local_grid = RectilinearGrid(arch; kw...)
        global_grid = RectilinearGrid(child_arch; kw...)
        @test reconstruct_global_grid(local_grid) == global_grid

        # LatitudeLongitudeGrid cannot be Periodic in latitude
        if topology[2] == Bounded
            kw = (size = (100, 100, 2), longitude = (-20, 20), latitude = (-10, 10), z = (-1000, 0), topology = topology)
            local_grid = LatitudeLongitudeGrid(arch; kw...)
            global_grid = LatitudeLongitudeGrid(child_arch; kw...)
            @test reconstruct_global_grid(local_grid) == global_grid
        end
    end
end

#=
@testset "Distributed architectures" begin
    for arch in test_architectures()
        child_arch = child_architecture(arch)

        communicator = MPI.COMM_WORLD

        if child_arch isa Oceananigans.Architectures.GPU
            # Check that no device is the same!
            local_comm = MPI.Comm_split_type(communicator, MPI.COMM_TYPE_SHARED, arch.local_rank)
            node_rank  = MPI.Comm_rank(local_comm)
            device_number = CUDA.device().handle
            # We are testing on the same node, therefore we can
            # assume the GPU number changes with the rank
            @test node_rank == device_number
        end
    end
end
=#
