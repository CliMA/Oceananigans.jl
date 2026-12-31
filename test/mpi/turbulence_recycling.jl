include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Architectures: cpu_architecture
using Oceananigans.DistributedComputations: partition, reconstruct_global_grid

# Unit grid spacings, so that the extents are the numbers of cells
Nx, Ny, Nz = 32, 16, 8
recycling_index = 6

# An inflow recycled at the west boundary, stepped from a perturbed state
function recycled_inflow_model(grid; averaging)
    recycling(; kwargs...) = TurbulenceRecycling(; recycling_index, averaging, kwargs...)

    u_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(1; scheme = recycling(target_transport = Ny * Nz)),
                                    east = NormalFlowBoundaryCondition(1; scheme = PerturbationAdvection()))
    v_bcs = FieldBoundaryConditions(west = ValueBoundaryCondition(0; scheme = recycling()))
    w_bcs = FieldBoundaryConditions(west = ValueBoundaryCondition(0; scheme = recycling()))
    c_bcs = FieldBoundaryConditions(west = ValueBoundaryCondition(1; scheme = recycling()))

    model = NonhydrostaticModel(grid; tracers = :c, boundary_conditions = (u = u_bcs, v = v_bcs, w = w_bcs, c = c_bcs))

    set!(model, u = (x, y, z) -> 1 + sin(2π * y / Ny) * sin(π * z / Nz) / 10,
                v = (x, y, z) -> sin(2π * x / Nx) * sin(π * y / Ny) * sin(π * z / Nz) / 10,
                w = (x, y, z) -> sin(2π * x / Nx) * sin(2π * y / Ny) * sin(π * z / Nz) / 10,
                c = (x, y, z) -> sin(2π * x / Nx) + cos(2π * y / Ny) + z / Nz)

    for _ in 1:5
        time_step!(model, 1 / 20)
    end

    return model
end

# Ranks along x and y. A mean along y needs the y direction on one rank
configurations = (((4, 1), 2), ((4, 1), nothing), ((1, 4), nothing), ((2, 2), nothing))

@testset "Distributed turbulence recycling against serial [ranks = $ranks, averaging = $averaging]" for (ranks, averaging) in configurations
    arch = Distributed(child_arch; partition = Partition(ranks...))
    cpu_arch = cpu_architecture(arch)
    grid = RectilinearGrid(arch; size = (Nx, Ny, Nz), extent = (Nx, Ny, Nz), topology = (Open, Bounded, Bounded))

    distributed = recycled_inflow_model(grid; averaging)
    serial = recycled_inflow_model(reconstruct_global_grid(grid); averaging)

    for name in (:u, :v, :w, :c)
        distributed_field = interior(on_architecture(cpu_arch, fields(distributed)[name]))
        serial_field = partition(interior(on_architecture(CPU(), fields(serial)[name])), cpu_arch, size(distributed_field))
        @test distributed_field ≈ serial_field
    end
end
