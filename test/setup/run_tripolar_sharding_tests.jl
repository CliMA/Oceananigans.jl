# Virtual CPU devices, one process. The device count must be set before Reactant starts.
ENV["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

using Reactant, CUDA, Oceananigans, Test
using KernelAbstractions: @kernel, @index
using Oceananigans.Architectures: ReactantState, architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: MutableVerticalDiscretization, topology
using Oceananigans.TimeSteppers: time_step!, first_time_step!
using Oceananigans.Utils: launch!
using Reactant: @trace

Reactant.set_default_backend("cpu")

const compile_options = Base.get_extension(Oceananigans, :OceananigansReactantExt).reactant_compile_options()

distinct_shards(array) = length(unique(array.sharding.device_to_array_slices))

# Land around the two poles of the grid and in the southernmost rows, and a ridge that crosses the fold
near(λ, φ, λ₀, φ₀) = sind(φ) * sind(φ₀) + cosd(φ) * cosd(φ₀) * cosd(λ - λ₀) > cosd(8)
bottom_height(λ, φ) = φ < -72 || near(λ, φ, 70, 55) || near(λ, φ, 250, 55) ? 100 : -1000 + 500 * exp(-(φ - 85)^2 / 50)

function tripolar_model(arch, z)
    grid = TripolarGrid(arch; size = (40, 40, 4), halo = (4, 4, 4), z)
    grid = ImmersedBoundaryGrid(grid, GridFittedBottom(bottom_height))
    return HydrostaticFreeSurfaceModel(grid;
                                       free_surface = SplitExplicitFreeSurface(grid; substeps = 10),
                                       tracers = (:b, :c), buoyancy = BuoyancyTracer(),
                                       momentum_advection = VectorInvariant(), tracer_advection = Centered(),
                                       coriolis = HydrostaticSphericalCoriolis())
end

prognostic_fields(model) = (; model.velocities.u, model.velocities.v, model.tracers.b, model.tracers.c,
                              η = model.free_surface.displacement,
                              U = model.free_surface.barotropic_velocities.U,
                              V = model.free_surface.barotropic_velocities.V)

relative_error(a, b) = maximum(abs, a .- b) / maximum(abs, b)

# Setting the free surface stretches a mutable vertical coordinate, whose arrays are then part of the state
copy_scaling!(target, source) = nothing

function copy_scaling!(target::MutableVerticalDiscretization, source)
    for name in fieldnames(MutableVerticalDiscretization)[7:end]
        copyto!(parent(getfield(target, name)), Array(parent(getfield(source, name))))
    end
    return nothing
end

function test_sharded_tripolar(partition, z)
    serial = tripolar_model(CPU(), z)
    sharded = tripolar_model(Distributed(ReactantState(); partition), z)
    @test topology(sharded.grid) == topology(serial.grid)

    set!(serial, u = (λ, φ, z) -> sind(2λ) * cosd(φ) / 10, v = (λ, φ, z) -> cosd(λ) * cosd(φ) / 10,
         b = (λ, φ, z) -> 1e-5 * z + 1e-3 * sind(φ)^2, c = (λ, φ, z) -> sind(λ) * cosd(φ), η = (λ, φ, z) -> cosd(λ) * cosd(φ) / 10)
    initial = map(field -> Array(parent(field)), prognostic_fields(serial))
    foreach((a, b) -> copyto!(parent(b), a), initial, prognostic_fields(sharded))
    copy_scaling!(sharded.grid.z, serial.grid.z)

    Δt = 300
    compiled_first_time_step! = @compile compile_options = compile_options first_time_step!(sharded, Δt)
    compiled_step! = @compile compile_options = compile_options time_step!(sharded, Δt)
    first_time_step!(serial, Δt)
    compiled_first_time_step!(sharded, Δt)
    for _ in 1:3
        time_step!(serial, Δt)
        compiled_step!(sharded, Δt)
    end

    Ny = size(serial.grid, 2)
    for (name, a, b, a₀) in zip(keys(initial), prognostic_fields(serial), prognostic_fields(sharded), initial)
        @test distinct_shards(parent(b)) == 4
        serial_values, sharded_values = interior(a), Array(interior(b))
        @test all(isfinite, serial_values)
        @test maximum(abs, Array(parent(a)) .- a₀) > 1e-6 * maximum(abs, a₀)   # far more than the tolerance below
        error = relative_error(sharded_values, serial_values)
        fold_error = relative_error(sharded_values[:, Ny-1:end, :], serial_values[:, Ny-1:end, :])
        @info "Relative error of the sharded model" name error fold_error
        @test error < 1e-10
        @test fold_error < 1e-9
    end

    hlo = string(first(Reactant.XLA.get_hlo_modules(compiled_step!.exec)))
    @test !occursin(r" all-gather(-start)?\(", hlo)

    return nothing
end

# Reductions with a condition count cells in integer fields
function test_integer_fold(partition)
    serial, sharded = map((CPU(), Distributed(ReactantState(); partition))) do arch
        grid = TripolarGrid(arch; size = (40, 40, 4), halo = (4, 4, 4), z = (-1000, 0))
        field = CenterField(grid, Int)
        copyto!(parent(field), collect(reshape(1:length(parent(field)), size(parent(field)))))
        fill_halo_regions!(field)
        Array(parent(field))
    end
    interior_and_north = (5:44, 5:48, 5:8)
    @test eltype(sharded) == Int
    @test sharded[interior_and_north...] == serial[interior_and_north...]
    return nothing
end

@testset "North fold of a sharded integer field" begin
    test_integer_fold(Partition(2, 2))
end

# An operation is stored in a field without boundary conditions before it is reduced
@testset "Reductions of an operation on a sharded TripolarGrid" begin
    serial, sharded = map((CPU(), Distributed(ReactantState(); partition = Partition(2, 2)))) do arch
        grid = TripolarGrid(arch; size = (40, 40, 4), halo = (4, 4, 4), z = (-1000, 0))
        field = CenterField(grid)
        copyto!(parent(field), collect(reshape(1.0:length(parent(field)), size(parent(field)))))
        operation = 2 * field
        [maximum(identity, operation), minimum(identity, operation), sum(identity, operation)]
    end
    @test sharded ≈ serial
end

# The first and the last tile of a periodic direction exchange their halos by collective permutes, however many tiles
# lie between them
function test_periodic_halos(partition, topology)
    serial, sharded = map((CPU(), Distributed(ReactantState(); partition))) do arch
        grid = RectilinearGrid(arch; size = (56, 56, 4), halo = (4, 4, 4), extent = (1, 1, 1), topology)
        CenterField(grid)
    end
    values = [i + 100j + 10000k for i in 1:64, j in 1:64, k in 1:12]
    copyto!(parent(serial), values)
    copyto!(parent(sharded), Float64.(values))
    fill_halo_regions!(serial)
    @test parent(serial) != values

    compiled_fill! = @compile compile_options = compile_options fill_halo_regions!(sharded)
    hlo = string(first(Reactant.XLA.get_hlo_modules(compiled_fill!.exec)))
    @test occursin(r" collective-permute(-start)?\(", hlo)
    @test !occursin(r" (all-gather|all-to-all|all-reduce)(-start)?\(", hlo)

    compiled_fill!(sharded)
    @test distinct_shards(parent(sharded)) == 4
    @test Array(parent(sharded)) == parent(serial)
    return nothing
end

@testset "Periodic halos of a grid split by $partition" for (partition, topology) in ((Partition(2, 2), (Periodic, Periodic, Bounded)),
                                                                                    (Partition(4, 1), (Periodic, Bounded, Bounded)),
                                                                                    (Partition(1, 4), (Periodic, Periodic, Bounded)))
    test_periodic_halos(partition, topology)
end

# The substeps of a sea ice model fill halos inside a traced loop. Every array that the compiler moves out of the loop
# must keep its sharding, or XLA does not compile the loop.
@kernel function _accelerate!(u, v, h)
    i, j, k = @index(Global, NTuple)
    @inbounds u[i, j, k] -= (h[i, j, k] - h[i-1, j, k]) / 10
    @inbounds v[i, j, k] -= (h[i, j, k] - h[i, j-1, k]) / 10
end

@kernel function _converge!(h, u, v)
    i, j, k = @index(Global, NTuple)
    @inbounds h[i, j, k] -= (u[i+1, j, k] - u[i, j, k] + v[i, j+1, k] - v[i, j, k]) / 10
end

function substep!(h, u, v)
    arch = architecture(h.grid)
    fill_halo_regions!(h)
    launch!(arch, h.grid, :xyz, _accelerate!, u, v, h)
    fill_halo_regions!((u, v))
    launch!(arch, h.grid, :xyz, _converge!, h, u, v)
    return nothing
end

function traced_substeps!(h, u, v)
    @trace track_numbers=false for _ in 1:20
        substep!(h, u, v)
    end
    return nothing
end

function test_halos_in_a_traced_loop(partition)
    serial, sharded = map((CPU(), Distributed(ReactantState(); partition))) do arch
        grid = TripolarGrid(arch; size = (40, 40, 4), halo = (4, 4, 4), z = (-1000, 0))
        (CenterField(grid), XFaceField(grid), YFaceField(grid))
    end
    set!(serial[1], (λ, φ, z) -> cosd(λ) * cosd(φ))
    set!(serial[2], (λ, φ, z) -> sind(2λ) * cosd(φ))
    foreach((a, b) -> copyto!(parent(b), parent(a)), serial, sharded)

    compiled_substeps! = @compile compile_options = compile_options traced_substeps!(sharded...)
    @test occursin(r" while\(", string(first(Reactant.XLA.get_hlo_modules(compiled_substeps!.exec))))

    foreach(_ -> substep!(serial...), 1:20)
    compiled_substeps!(sharded...)
    for (a, b) in zip(serial, sharded)
        @test distinct_shards(parent(b)) == 4
        @test relative_error(Array(interior(b)), interior(a)) < 1e-12
    end
    return nothing
end

@testset "Halos of a sharded TripolarGrid in a traced loop" begin
    test_halos_in_a_traced_loop(Partition(2, 2))
end

@testset "Time steps on a sharded TripolarGrid" begin
    static_z = (-1000, 0)
    mutable_z = MutableVerticalDiscretization(collect(range(-1000, 0, length = 5)))
    # TODO: add Partition(4, 1), which needs a Reactant that lowers every `enzymexla.rotate`
    for (partition, z) in ((Partition(2, 2), mutable_z), (Partition(1, 4), static_z))
        @info "Testing the sharded TripolarGrid" partition
        @testset "$partition" begin
            test_sharded_tripolar(partition, z)
        end
    end
end
