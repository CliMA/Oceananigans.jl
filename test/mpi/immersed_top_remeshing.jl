include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using MPI
MPI.Initialized() || MPI.Init(threadlevel=:multiple)

using Oceananigans.DistributedComputations: cpu_architecture, partition, reconstruct_global_grid
using Oceananigans.ImmersedBoundaries: GridFittedVerticalBoundaries, PartialCellVerticalBoundaries, top_height_field
using Oceananigans.Models: remesh_immersed_top!

remeshing_domain_length = 32kilometers
capped_top(x, y) = x < remeshing_domain_length / 2 ? -2 : 0

# Only columns on the first rank remesh, yet every rank must return `true`
first_rank_free_surface(x, y, z) = x < remeshing_domain_length / 8 ? 1.9 : 0

function remeshing_model(grid)
    model = HydrostaticFreeSurfaceModel(grid; free_surface = SplitExplicitFreeSurface(grid; substeps=8),
                                        timestepper = :SplitRungeKutta3, vertical_coordinate = ZStarCoordinate(),
                                        tracers = (:b, :c), buoyancy = BuoyancyTracer(), top_pressure = 0)
    set!(model, c=(x, y, z) -> 2 + z, b=(x, y, z) -> 1e-4 * z, η=first_rank_free_surface)
    return model
end

remeshing_grid(underlying_grid, Boundary) = ImmersedBoundaryGrid(underlying_grid, Boundary(; bottom_height=-5, top_height=capped_top))

local_interior(arch, field) = Array(interior(on_architecture(cpu_architecture(arch), field)))
global_interior(arch, field, local_size) = partition(Array(interior(on_architecture(CPU(), field))), cpu_architecture(arch), local_size)

@testset "Distributed immersed top remeshing" begin
    arch = Distributed(child_arch; synchronized_communication=false, partition=Partition(4))

    for Boundary in (GridFittedVerticalBoundaries, PartialCellVerticalBoundaries)
        z = MutableVerticalDiscretization(collect(-5:0))
        underlying_grid = RectilinearGrid(arch; size=(32, 2, 5), x=(0, remeshing_domain_length), y=(0, 2kilometers), z,
                                          topology=(Bounded, Periodic, Bounded))

        distributed_model = remeshing_model(remeshing_grid(underlying_grid, Boundary))
        serial_model = remeshing_model(remeshing_grid(reconstruct_global_grid(underlying_grid), Boundary))

        @testset "$Boundary remesh on every rank [$(typeof(child_arch))]" begin
            @test remesh_immersed_top!(distributed_model)
            @test remesh_immersed_top!(serial_model)
        end

        for _ in 1:3
            time_step!(distributed_model, 1minute)
            time_step!(serial_model, 1minute)
        end

        distributed_fields = (top = top_height_field(distributed_model.grid), η = distributed_model.free_surface.displacement,
                              u = distributed_model.velocities.u, c = distributed_model.tracers.c)
        serial_fields = (top = top_height_field(serial_model.grid), η = serial_model.free_surface.displacement,
                         u = serial_model.velocities.u, c = serial_model.tracers.c)

        @testset "$Boundary serial vs distributed remesh: $name [$(typeof(child_arch))]" for name in keys(distributed_fields)
            local_field = local_interior(arch, distributed_fields[name])
            @test local_field ≈ global_interior(arch, serial_fields[name], size(local_field))
        end
    end
end
