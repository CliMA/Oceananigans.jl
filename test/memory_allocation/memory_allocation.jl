include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans
using Oceananigans.TurbulenceClosures: CATKEVerticalDiffusivity
using Oceananigans.DistributedComputations: @handshake, ranks
using Oceananigans.Grids: Closed, Connected
using Oceananigans.Models.NonhydrostaticModels: buffer_parameters
using Oceananigans.Models.ShallowWaterModels: ShallowWaterScalarDiffusivity
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: FrozenSlowForcing, ProgressiveSlowForcing
using Oceananigans.Fields: flattened_unique_values
using Oceananigans.OutputReaders: extract_field_time_series, FieldTimeSeries
using Oceananigans.Utils: pretty_filesize, work_layout, interior_work_layout, KernelParameters
using Oceananigans.Architectures: convert_to_device
using Oceananigans.Fields: instantiated_location
using KernelAbstractions: KernelAbstractions

function allocation_grid(arch, FT=Float64; immersed_mode, size, extent=(1, 1, 1), halo=(7, 7, 7), topology=(Periodic, Periodic, Bounded))
    grid = RectilinearGrid(arch, FT; size, extent, halo, topology)
    immersed_mode == :flat && return grid
    return ImmersedBoundaryGrid(grid, GridFittedBottom((x, y) -> -0.5 ); active_cells_map = immersed_mode == :active_immersed)
end

hydrostatic_allocation_model(grid) = HydrostaticFreeSurfaceModel(grid;
                                                                 timestepper        = :QuasiAdamsBashforth2,
                                                                 momentum_advection = WENOVectorInvariant(),
                                                                 tracer_advection   = WENO(),
                                                                 buoyancy           = SeawaterBuoyancy(),
                                                                 coriolis           = FPlane(f=1e-4),
                                                                 closure            = CATKEVerticalDiffusivity(),
                                                                 free_surface       = SplitExplicitFreeSurface(grid; substeps=8),
                                                                 tracers            = (:T, :S))

hydrostatic_split_rk3_allocation_model(grid, slow_forcing) = HydrostaticFreeSurfaceModel(grid;
                                                                           momentum_advection = WENOVectorInvariant(),
                                                                           tracer_advection   = WENO(),
                                                                           buoyancy           = SeawaterBuoyancy(),
                                                                           coriolis           = FPlane(f=1e-4),
                                                                           closure            = CATKEVerticalDiffusivity(),
                                                                           free_surface       = SplitExplicitFreeSurface(grid; substeps=8, slow_forcing),
                                                                           tracers            = (:T, :S),
                                                                           timestepper        = :SplitRungeKutta3)

nonhydrostatic_allocation_model(grid) = NonhydrostaticModel(grid;
                                                            advection = WENO(),
                                                            coriolis = FPlane(f=1e-4),
                                                            buoyancy = BuoyancyTracer(),
                                                            tracers = :b)

const Models = (hydrostatic    = (build = hydrostatic_allocation_model,    Δt = 1.0),
                nonhydrostatic = (build = nonhydrostatic_allocation_model, Δt = 1e-3))

function time_step_allocations(model, Δt; samples=10)
    time_step!(model, Δt)
    time_step!(model, Δt)
    time_step!(model, Δt)
    time_step!(model, Δt)
    time_step!(model, Δt)

    Δt = convert(eltype(model.grid), Δt)
    return minimum(@allocated(time_step!(model, Δt)) for _ in 1:samples)
end

const serial_memory_cpu = Dict(
    (:hydrostatic,    :flat)            => 64,
    (:hydrostatic,    :immersed)        => 64,
    (:hydrostatic,    :active_immersed) => 64,
    (:nonhydrostatic, :flat)            => 128,
    (:nonhydrostatic, :immersed)        => 128,
    (:nonhydrostatic, :active_immersed) => 128,
)

const serial_memory_gpu = Dict(
    (:hydrostatic,    :flat)            => 7.6e5,
    (:hydrostatic,    :immersed)        => 8.2e5,
    (:hydrostatic,    :active_immersed) => 8.3e5,
    (:nonhydrostatic, :flat)            => 6.9e5,
    (:nonhydrostatic, :immersed)        => 7.9e5,
    (:nonhydrostatic, :active_immersed) => 8.0e5,
)

# Distributed allocations depend on the partition, so baselines are keyed by `ranks(arch)`.
const distributed_memory_cpu = Dict(
    (4, 1, 1) => Dict(
        (:hydrostatic,    :flat)            => 3.1e4,
        (:hydrostatic,    :immersed)        => 3.4e4,
        (:hydrostatic,    :active_immersed) => 3.5e4,
        (:nonhydrostatic, :flat)            => 7.3e4,
        (:nonhydrostatic, :immersed)        => 8.0e4,
        (:nonhydrostatic, :active_immersed) => 9.3e4,
    ),
    (1, 4, 1) => Dict(
        (:hydrostatic,    :flat)            => 3.1e4,
        (:hydrostatic,    :immersed)        => 3.4e4,
        (:hydrostatic,    :active_immersed) => 3.5e4,
        (:nonhydrostatic, :flat)            => 7.3e4,
        (:nonhydrostatic, :immersed)        => 8.0e4,
        (:nonhydrostatic, :active_immersed) => 9.3e4,
    ),
    (2, 2, 1) => Dict(
        (:hydrostatic,    :flat)            => 1.1e5,
        (:hydrostatic,    :immersed)        => 1.1e5,
        (:hydrostatic,    :active_immersed) => 1.2e5,
        (:nonhydrostatic, :flat)            => 2.4e5,
        (:nonhydrostatic, :immersed)        => 2.5e5,
        (:nonhydrostatic, :active_immersed) => 2.7e5,
    ),
)

const distributed_memory_gpu = Dict(
    (4, 1, 1) => Dict(
        (:hydrostatic,    :flat)            => 1.5e6,
        (:hydrostatic,    :immersed)        => 1.7e6,
        (:hydrostatic,    :active_immersed) => 1.8e6,
        (:nonhydrostatic, :flat)            => 1.6e6,
        (:nonhydrostatic, :immersed)        => 1.8e6,
        (:nonhydrostatic, :active_immersed) => 1.9e6,
    ),
    (1, 4, 1) => Dict(
        (:hydrostatic,    :flat)            => 1.5e6,
        (:hydrostatic,    :immersed)        => 1.7e6,
        (:hydrostatic,    :active_immersed) => 1.8e6,
        (:nonhydrostatic, :flat)            => 1.6e6,
        (:nonhydrostatic, :immersed)        => 1.8e6,
        (:nonhydrostatic, :active_immersed) => 1.9e6,
    ),
    (2, 2, 1) => Dict(
        (:hydrostatic,    :flat)            => 3.5e6,
        (:hydrostatic,    :immersed)        => 3.7e6,
        (:hydrostatic,    :active_immersed) => 4.1e6,
        (:nonhydrostatic, :flat)            => 4.6e6,
        (:nonhydrostatic, :immersed)        => 5.1e6,
        (:nonhydrostatic, :active_immersed) => 5.5e6,
    ),
)

# For distributed this includes only (4, 1), (1, 4) and (2, 2)
archs = nonhydrostatic_regression_test_architectures()

@testset "buffer_parameters includes only communicating sides" begin
    params = ntuple(n -> ((n, n, n), (0, 0, 0)), 4)
    right_connected_grid = RectilinearGrid(CPU(), size=(8, 8, 8), extent=(1, 1, 1), topology=((Closed, Connected), Periodic, Bounded))
    connected_grid = RectilinearGrid(CPU(), size=(8, 8, 8), extent=(1, 1, 1), topology=(Periodic, Connected, Bounded))
    @test buffer_parameters(params, right_connected_grid, CPU()) === (KernelParameters((2, 2, 2), (0, 0, 0)),)
    @test buffer_parameters(params, connected_grid, CPU()) === (KernelParameters((3, 3, 3), (0, 0, 0)), KernelParameters((4, 4, 4), (0, 0, 0)))
end

@testset "buffer_parameters is type-stable and allocation-free" begin
    grid = RectilinearGrid(CPU(), size=(8, 8, 8), extent=(1, 1, 1))  # Periodic, Periodic, Bounded
    arch = CPU()
    params = ntuple(_ -> ((1, 1, 1), (0, 0, 0)), 4)

    @test buffer_parameters(params, grid, arch) === ()
    @test @inferred(buffer_parameters(params, grid, arch)) === ()

    buffer_parameters(params, grid, arch)  # warm up
    @test @allocated(buffer_parameters(params, grid, arch)) == 0
end

@testset "flattened_unique_values: correctness, inference, allocations" begin
    grid = RectilinearGrid(CPU(), size=(4, 4, 4), extent=(1, 1, 1))
    u = XFaceField(grid)
    c = CenterField(grid)

    nt = (velocities = (u = u, v = c), tracers = (T = c, extra = u))
    result = flattened_unique_values(nt)

    @test result isa Tuple
    @test length(result) == 2
    @test any(f -> f === u, result)
    @test any(f -> f === c, result)

    @test @inferred(flattened_unique_values(())) === ()
    @test @inferred(flattened_unique_values((u = u, v = c))) === (u, c)

    # De-duplication by identity: a repeated entry is dropped. The result length depends on runtime
    # identity when entries share a type, so this case is intentionally not `@inferred` (see the
    # type-stable, no-dedup `extract_field_time_series` used by `update_model_field_time_series!`).
    @test flattened_unique_values((u = u, v = c, w = u)) === (u, c)
    @test flattened_unique_values((u = u, v = c, w = u, d = deepcopy(u))) == (u, c, u)
end

@testset "extract_field_time_series: tuple convention, inference" begin
    grid = RectilinearGrid(CPU(), size=(4, 4, 4), extent=(1, 1, 1))

    plain = (a = 1, b = (2.0, "x"), c = grid)
    @test extract_field_time_series(plain) === ()
    @test @inferred(extract_field_time_series(plain)) === ()
    @test extract_field_time_series(3.0) === ()
    @test extract_field_time_series(nothing) === ()

    times = 0:0.5:2
    fts = FieldTimeSeries{Center, Center, Center}(grid, times)
    @test extract_field_time_series(fts) === (fts,)

    nested = (u = 1, deep = (grid = grid, series = fts, tag = "t"))
    got = extract_field_time_series(nested)
    @test got == (fts,)

    # A closure that captures a type holds the type object as a field
    typed_source = let FT = Float32
        (x, y, z, t) -> FT(1) / FT(2)
    end
    @test @inferred(extract_field_time_series(Float32)) === ()
    @test @inferred(extract_field_time_series(typed_source)) === ()

    typed_and_series = let FT = Float32, series = fts
        (x, y, z, t) -> FT(1) * series[1][1, 1, 1]
    end
    @test @inferred(extract_field_time_series(typed_and_series)) === (fts,)
end

# Only used to query how KernelAbstractions converts the arguments of CPU kernels
@kernel function _converted_arguments_kernel!(c)
    i, j, k = @index(Global, NTuple)
end

@testset "CPU kernel arguments: kernels do not specialize on field metadata" begin
    grid = allocation_grid(CPU(); immersed_mode=:active_immersed, size=(8, 8, 4))
    top_value = FieldBoundaryConditions(grid, (Center(), Center(), Center()); top=ValueBoundaryCondition(1))
    c₁ = CenterField(grid)
    c₂ = CenterField(grid; boundary_conditions=top_value)
    η  = Field{Center, Center, Nothing}(grid)
    loc = instantiated_location(c₁)
    clock = Clock(grid)

    args₁ = (grid, c₁, η, loc, clock, Val(true), 1.0)
    args₂ = (grid, c₂, η, loc, clock, Val(true), 1.0)

    # Like on GPUs, KernelAbstractions converts the arguments of CPU kernels when launching them
    @test convert_to_device(CPU(), args₁) === args₁

    kernel = _converted_arguments_kernel!(device(CPU()), 1, 1)
    converted_arguments(args) = map(arg -> KernelAbstractions.argconvert(kernel, arg), args)
    converted₁ = converted_arguments(args₁)
    converted₂ = converted_arguments(args₂)

    # Kernels are compiled for the converted argument types: fields that differ only in their
    # boundary conditions must be converted to the same types, so they share compiled kernels.
    @test typeof(converted₁) === typeof(converted₂)
    @test typeof(converted₁[2]) === typeof(KernelAbstractions.argconvert(kernel, c₁.data))  # fields are stripped down to their data
    @test converted₁[4] === loc

    # The arguments are converted at every launch, which must not allocate
    argument_allocations(kernel, args) = @allocated map(arg -> KernelAbstractions.argconvert(kernel, arg), args)
    argument_allocations(kernel, args₁)  # warm up
    @test argument_allocations(kernel, args₁) == 0

    # The location instances `mask_immersed_field!` launches with must be inferred as such
    # (types passed as values are widened to `DataType`, making the launch type-unstable).
    @test @inferred(instantiated_location(c₁)) === (Center(), Center(), Center())
end

@testset "Memory allocation regression tests" begin
    for arch in archs
        @testset "Testing time-stepping memory allocations [$(summary(arch))]..." begin
            for immersed in (:flat, :immersed, :active_immersed)
                grid  = allocation_grid(arch; immersed_mode=immersed, size=(48, 48, 8))

                dev = Oceananigans.Architectures.device(arch)
                @test (@inferred work_layout(dev, grid, Val(:xyz), ())) isa Tuple
                @test (@inferred interior_work_layout(dev, grid, Val(:xyz), (Center(), Center(), Center()))) isa Tuple

                for (name, (build, Δt)) in pairs(Models)
                    model = build(grid)
                    allocations = time_step_allocations(model, Δt)
                    baseline = if arch isa Distributed{<:GPU}
                        distributed_memory_gpu[ranks(arch)]
                    elseif arch isa Distributed{<:CPU}
                        distributed_memory_cpu[ranks(arch)]
                    elseif arch isa GPU
                        serial_memory_gpu
                    else
                        serial_memory_cpu
                    end
                    bound = ceil(Int, 1.1 * baseline[(name, immersed)])
                    @handshake @info "  $name | $(summary(arch)) | $immersed : $(pretty_filesize(allocations)) (≤ $(pretty_filesize(bound)))"
                    @test allocations ≤ bound
                end
            end
        end
    end
end

# The `SplitRungeKutta3` timestepper takes 3 substeps per time step, so we allow 3× the single-step hydrostatic bound.
if !mpi_test
    @testset "SplitRungeKutta3 hydrostatic memory allocations" begin
        for arch in archs
            baseline = arch isa GPU ? serial_memory_gpu : serial_memory_cpu
            for immersed in (:flat, :immersed, :active_immersed), slow_forcing in (FrozenSlowForcing(), ProgressiveSlowForcing())
                grid  = allocation_grid(arch; immersed_mode=immersed, size=(48, 48, 8))
                model = hydrostatic_split_rk3_allocation_model(grid, slow_forcing)
                allocations = time_step_allocations(model, 1.0)
                bound = ceil(Int, 1.1 * 3 * baseline[(:hydrostatic, immersed)])
                @info "  hydrostatic_split_rk3 | $(nameof(typeof(slow_forcing))) | $(summary(arch)) | $immersed : $(pretty_filesize(allocations)) (≤ $(pretty_filesize(bound)))"
                @test allocations ≤ bound
            end
        end
    end
end

function shallow_water_time_step_allocations(N, timestepper; kwargs...)
    grid = RectilinearGrid(CPU(); size=(N, N), extent=(1, 1), topology=(Periodic, Periodic, Flat))
    closure = ShallowWaterScalarDiffusivity(ν=1e-3)
    model = ShallowWaterModel(grid; gravitational_acceleration=1, closure, tracers=:c, timestepper, kwargs...)
    set!(model, h=1)
    return time_step_allocations(model, 1e-3)
end

shallow_water_formulations = (
    conservative     = (; formulation=ConservativeFormulation()),
    vector_invariant = (; formulation=VectorInvariantFormulation(), momentum_advection=VectorInvariant()),
)

if !mpi_test && child_arch isa CPU
    for (name, kwargs) in pairs(shallow_water_formulations), timestepper in (:RungeKutta3, :QuasiAdamsBashforth2)
        @testset "ShallowWaterModel allocations do not grow with the grid [$name, $timestepper]" begin
            @test shallow_water_time_step_allocations(16, timestepper; kwargs...) ==
                  shallow_water_time_step_allocations(32, timestepper; kwargs...)
        end
    end
end
