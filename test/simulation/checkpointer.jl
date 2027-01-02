include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Glob
using NCDatasets

using Oceananigans: prognostic_state, restore_prognostic_state!, prognostic_fields
using Oceananigans.Biogeochemistry: AbstractBiogeochemistry
using Oceananigans.TurbulenceClosures.Smagorinskys: Smagorinsky,
    DirectionallyAveragedDynamicSmagorinsky, LagrangianAveragedDynamicSmagorinsky
using Oceananigans.Models.ShallowWaterModels: ShallowWaterScalarDiffusivity
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: ForwardBackwardScheme
using Oceananigans.Grids: MutableVerticalDiscretization
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: GradientLimitedMixingLength, FixedSurfaceTKEEquation
using Oceananigans.OutputWriters: AveragedSpecifiedTimes, next_actuation_time

import Oceananigans.Biogeochemistry: update_biogeochemical_state!

pickup_log = (:info, r"^Picking up simulation from checkpoint file .+\.jld2; last modified \(UTC\): ")
checkpointing_log = (:info, r"^Checkpointing done: time=.+, size=.+$")
default_checkpoint_log(filepath) = (:warn, "No checkpointer (or multiple checkpointers) found, using default filepath: $filepath")

shallow_water_log = (:warn, r"^The ShallowWaterModel is currently unvalidated")
ri_based_log = (:warn, r"^RiBasedVerticalDiffusivity is an experimental turbulence closure")
pressure_solver_log = (:warn, r"^The FFT-based pressure_solver for NonhydrostaticModels on ImmersedBoundaryGrid")

"""
    test_prognostic_state_equality(test_state, true_state; atol=0)

Recursively test that two nested prognostic states, as returned by `prognostic_state`,
are equal. Their leaves are host arrays or scalars.
"""
test_prognostic_state_equality(test_state, true_state; atol=0) = @test test_state == true_state


function test_prognostic_state_equality(test_state::Union{Tuple, NamedTuple},
                                        true_state::Union{Tuple, NamedTuple}; atol=0)
    @test keys(test_state) == keys(true_state)
    for (test_value, true_value) in zip(test_state, true_state)
        test_prognostic_state_equality(test_value, true_value; atol)
    end
    return nothing
end

function test_prognostic_state_equality(test_state::AbstractArray, true_state::AbstractArray; atol=0)
    @test size(test_state) == size(true_state)
    # Closure fields can be NaN inside immersed regions, so matching NaNs count as equal.
    @test all(isapprox.(test_state, true_state; atol) .| (isnan.(test_state) .& isnan.(true_state)))
    return nothing
end

function test_prognostic_state_equality(test_state::Number, true_state::Number; atol=0)
    @test isapprox(test_state, true_state; atol)
    return nothing
end

"""
    test_closure_fields_equality(test_model, true_model; atol=0)

Test that the checkpointed state of `test_model.closure_fields` matches that of `true_model.closure_fields`.
"""
function test_closure_fields_equality(test_model, true_model; atol=0)
    test_prognostic_state_equality(prognostic_state(test_model.closure_fields),
                                   prognostic_state(true_model.closure_fields); atol)
    return nothing
end

function test_model_equality(test_model, true_model; atol=0)
    # Test prognostic field equality
    test_model_fields = prognostic_fields(test_model)
    true_model_fields = prognostic_fields(true_model)
    field_names = keys(test_model_fields)

    for name in field_names
        @test all(isapprox.(test_model_fields[name].data, true_model_fields[name].data; atol))

        if name ∈ keys(test_model.timestepper.Gⁿ)
            @test all(isapprox.(test_model.timestepper.Gⁿ[name].data, true_model.timestepper.Gⁿ[name].data; atol))

            if hasfield(typeof(test_model.timestepper), :G⁻)
                @test all(isapprox.(test_model.timestepper.G⁻[name].data, true_model.timestepper.G⁻[name].data; atol))
            end

            if hasfield(typeof(test_model.timestepper), :Ψ⁻)
                @test all(isapprox.(test_model.timestepper.Ψ⁻[name].data, true_model.timestepper.Ψ⁻[name].data; atol))
            end
        end
    end

    # Test particle equality
    if hasproperty(test_model, :particles) && !isnothing(test_model.particles)
        for name in propertynames(test_model.particles.properties)
            test_prop = getproperty(test_model.particles.properties, name)
            true_prop = getproperty(true_model.particles.properties, name)
            @test all(isapprox.(Array(test_prop), Array(true_prop); atol))
        end
    end

    # Test free surface equality
    if hasproperty(test_model, :free_surface) && test_model.free_surface isa SplitExplicitFreeSurface
        fs_test = test_model.free_surface
        fs_true = true_model.free_surface
        @test all(isapprox.(interior(fs_test.barotropic_velocities.U), interior(fs_true.barotropic_velocities.U); atol))
        @test all(isapprox.(interior(fs_test.barotropic_velocities.V), interior(fs_true.barotropic_velocities.V); atol))
        @test all(isapprox.(interior(fs_test.filtered_state.η̅),        interior(fs_true.filtered_state.η̅); atol))
        @test all(isapprox.(interior(fs_test.filtered_state.U̅),        interior(fs_true.filtered_state.U̅); atol))
        @test all(isapprox.(interior(fs_test.filtered_state.V̅),        interior(fs_true.filtered_state.V̅); atol))
    end

    # Test auxiliary fields equality
    if hasproperty(test_model, :auxiliary_fields) && length(test_model.auxiliary_fields) > 0
        for name in keys(test_model.auxiliary_fields)
            @test all(isapprox.(interior(test_model.auxiliary_fields[name]), interior(true_model.auxiliary_fields[name]); atol))
        end
    end

    # Test closure fields equality
    if hasproperty(test_model, :closure_fields)
        test_closure_fields_equality(test_model, true_model; atol)
    end

    return nothing
end

function test_minimal_restore(arch, FT, model_type)
    N = 16
    L = 50

    grid = RectilinearGrid(arch, FT,
                           size = (N, N, N),
                           topology = (Periodic, Bounded, Bounded),
                           extent = (L, L, L))

    if model_type == :nonhydrostatic
        model = NonhydrostaticModel(grid)
    elseif model_type == :hydrostatic
        model = HydrostaticFreeSurfaceModel(grid; buoyancy=SeawaterBuoyancy(), tracers=(:T, :S))
    end

    simulation = Simulation(model; Δt=1.0, stop_time=3.0, verbose=false)

    prefix = "mwe_checkpointer_$(model_type)_$(typeof(arch))_$(FT)"

    checkpointer = Checkpointer(model;
                                schedule = TimeInterval(1.0),
                                prefix = prefix,
                                cleanup = false,
                                verbose = true)

    simulation.output_writers[:checkpointer] = checkpointer

    @test_logs ntuple(_ -> checkpointing_log, 4)... run!(simulation)

    @test isfile("$(prefix)_iteration0.jld2")
    @test isfile("$(prefix)_iteration1.jld2")
    @test isfile("$(prefix)_iteration2.jld2")
    @test isfile("$(prefix)_iteration3.jld2")

    grid = nothing
    model = nothing
    simulation = nothing
    checkpointer = nothing

    for pickup_method in (:boolean, :iteration, :filepath)
        @testset "Minimal restore [$model_type, $pickup_method] [$(typeof(arch))]" begin

            new_grid = RectilinearGrid(arch, FT,
                                       size = (N, N, N),
                                       topology = (Periodic, Bounded, Bounded),
                                       extent = (L, L, L))

            if model_type == :nonhydrostatic
                new_model = NonhydrostaticModel(new_grid)
            elseif model_type == :hydrostatic
                new_model = HydrostaticFreeSurfaceModel(new_grid; buoyancy=SeawaterBuoyancy(), tracers=(:T, :S))
            end

            new_stop_time = 4.0
            new_checkpoint_interval = 0.5
            new_simulation = Simulation(new_model; Δt=1.0, stop_time=new_stop_time, verbose=false)

            new_checkpointer = Checkpointer(new_model;
                                            schedule = TimeInterval(new_checkpoint_interval),
                                            prefix = prefix,
                                            cleanup = false,
                                            verbose = true)

            new_simulation.output_writers[:checkpointer] = new_checkpointer

            if pickup_method == :boolean
                @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
            elseif pickup_method == :iteration
                @test_logs pickup_log set!(new_simulation; iteration=3)
            elseif pickup_method == :filepath
                @test_logs pickup_log set!(new_simulation; checkpoint="$(prefix)_iteration3.jld2")
            end

            @test iteration(new_simulation) == 3
            @test time(new_simulation) == 3.0

            @test new_simulation.stop_time == new_stop_time
            @test new_checkpointer.schedule.interval == new_checkpoint_interval
        end
    end

    rm.(glob("$(prefix)_iteration*.jld2"))

    return nothing
end

function test_checkpointer_cleanup(arch; asynchronous=false)
    grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 1, 1))
    model = NonhydrostaticModel(grid; buoyancy=SeawaterBuoyancy(), tracers=(:T, :S))
    simulation = Simulation(model; Δt=0.2, stop_iteration=10, verbose=false)

    prefix = "checkpointer_cleanup_$(typeof(arch))_$(asynchronous)"
    simulation.output_writers[:checkpointer] = Checkpointer(model;
                                                            schedule = IterationInterval(3),
                                                            prefix = prefix,
                                                            cleanup = true,
                                                            asynchronous)

    @test_nowarn run!(simulation)

    [@test !isfile("$(prefix)_iteration$i.jld2") for i in 1:10 if i != 9]
    @test isfile("$(prefix)_iteration9.jld2")
    @test isempty(glob("$(prefix)_iteration*.partial"))

    rm("$(prefix)_iteration9.jld2", force=true)

    return nothing
end

# The model keeps stepping while the checkpoint is written, so this checks the file holds the state at the write
function test_asynchronous_checkpoint_restart(arch)
    grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
    bubble(x, y, z) = exp(-10 * ((x - 1/2)^2 + (y - 1/2)^2 + (z + 1/2)^2))

    model = NonhydrostaticModel(grid; buoyancy=SeawaterBuoyancy(), tracers=(:T, :S))
    set!(model, T=bubble, S=bubble, u=0.1)
    simulation = Simulation(model; Δt=0.01, stop_iteration=10, verbose=false)

    prefix = "asynchronous_checkpoint_$(typeof(arch))"
    simulation.output_writers[:checkpointer] = Checkpointer(model;
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix,
                                                            asynchronous = true)

    @test_nowarn run!(simulation)
    @test isfile("$(prefix)_iteration5.jld2")
    @test isempty(glob("$(prefix)_iteration*.partial"))

    restored_model = NonhydrostaticModel(grid; buoyancy=SeawaterBuoyancy(), tracers=(:T, :S))
    restored_simulation = Simulation(restored_model; Δt=0.01, stop_iteration=10, verbose=false)
    @test_logs pickup_log set!(restored_simulation; checkpoint="$(prefix)_iteration5.jld2")
    @test iteration(restored_simulation) == 5

    run!(restored_simulation)

    for name in keys(prognostic_fields(model))
        @test Array(interior(prognostic_fields(model)[name])) ≈ Array(interior(prognostic_fields(restored_model)[name]))
    end

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_thermal_bubble_checkpointing(arch, timestepper, model_type::Symbol)
    Nx, Ny, Nz = 16, 16, 16
    Lx, Ly, Lz = 100, 100, 100
    Δt = 6

    bubble(x, y, z) = 0.01 * exp(-100 * ((x - Lx/2)^2 + (y - Ly/2)^2 + (z - Lz/2)^2) / (Lx^2 + Ly^2 + Lz^2))

    function make_model()
        grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
        if model_type == :nonhydrostatic
            return NonhydrostaticModel(grid; timestepper,
                                       closure = ScalarDiffusivity(ν=4e-2, κ=4e-2),
                                       buoyancy = SeawaterBuoyancy(),
                                       tracers = (:T, :S))
        elseif model_type == :hydrostatic
            return HydrostaticFreeSurfaceModel(grid; timestepper,
                                               closure = ScalarDiffusivity(ν=4e-2, κ=4e-2),
                                               buoyancy = SeawaterBuoyancy(),
                                               tracers = (:T, :S))
        end
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, T=bubble, S=bubble)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint, then another 5 iterations
    model = make_model()
    set!(model, T=bubble, S=bubble)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "thermal_bubble_checkpointing_$(model_type)_$(typeof(arch))"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_minimal_restore_shallow_water(arch, FT)
    N = 16
    L = 50

    grid = RectilinearGrid(arch, FT,
                           size = (N, N),
                           topology = (Periodic, Periodic, Flat),
                           extent = (L, L))

    model = @test_logs shallow_water_log ShallowWaterModel(grid; gravitational_acceleration=1)
    set!(model, h=1)
    simulation = Simulation(model; Δt=1.0, stop_time=3.0, verbose=false)

    prefix = "mwe_checkpointer_shallow_water_$(typeof(arch))_$(FT)"

    checkpointer = Checkpointer(model;
                                schedule = TimeInterval(1.0),
                                prefix = prefix,
                                cleanup = false,
                                verbose = true)

    simulation.output_writers[:checkpointer] = checkpointer

    @test_logs ntuple(_ -> checkpointing_log, 4)... run!(simulation)

    @test isfile("$(prefix)_iteration0.jld2")
    @test isfile("$(prefix)_iteration1.jld2")
    @test isfile("$(prefix)_iteration2.jld2")
    @test isfile("$(prefix)_iteration3.jld2")

    grid = nothing
    model = nothing
    simulation = nothing
    checkpointer = nothing

    for pickup_method in (:boolean, :iteration, :filepath)
        @testset "Minimal restore shallow water [$(typeof(arch)), $(pickup_method)]" begin

            new_grid = RectilinearGrid(arch, FT,
                                       size = (N, N),
                                       topology = (Periodic, Periodic, Flat),
                                       extent = (L, L))

            new_model = @test_logs shallow_water_log ShallowWaterModel(new_grid; gravitational_acceleration=1)
            new_stop_time = 4.0
            new_checkpoint_interval = 0.5
            new_simulation = Simulation(new_model; Δt=1.0, stop_time=new_stop_time, verbose=false)

            new_checkpointer = Checkpointer(new_model;
                                            schedule = TimeInterval(new_checkpoint_interval),
                                            prefix = prefix,
                                            cleanup = false,
                                            verbose = true)

            new_simulation.output_writers[:checkpointer] = new_checkpointer

            if pickup_method == :boolean
                @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
            elseif pickup_method == :iteration
                @test_logs pickup_log set!(new_simulation; iteration=3)
            elseif pickup_method == :filepath
                @test_logs pickup_log set!(new_simulation; checkpoint="$(prefix)_iteration3.jld2")
            end

            @test iteration(new_simulation) == 3
            @test time(new_simulation) == 3.0

            @test new_simulation.stop_time == new_stop_time
            @test new_checkpointer.schedule.interval == new_checkpoint_interval
        end
    end

    rm.(glob("$(prefix)_iteration*.jld2"))

    return nothing
end

function test_height_perturbation_checkpointing_shallow_water(arch, timestepper)
    Nx, Ny = 16, 16
    Lx, Ly = 100, 100
    Δt = 6

    perturbation(x, y) = 1 + 0.01 * exp(-100 * ((x - Lx/2)^2 + (y - Ly/2)^2) / (Lx^2 + Ly^2))

    function make_model()
        grid = RectilinearGrid(arch, size=(Nx, Ny), extent=(Lx, Ly), topology=(Periodic, Periodic, Flat))
        return @test_logs shallow_water_log ShallowWaterModel(grid; timestepper,
                                 gravitational_acceleration = 1,
                                 closure = ShallowWaterScalarDiffusivity(ν=4e-2, ξ=0))
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, h=perturbation)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, h=perturbation)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "height_perturbation_checkpointing_shallow_water_$(typeof(arch))"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpointing_split_explicit_free_surface(arch, timestepper, free_surface_timestepper)
    Nx, Ny, Nz = 16, 16, 16
    Lx, Ly, Lz = 1000, 1000, 100
    Δt = 0.1

    bubble(x, y, z) = 0.01 * exp(-100 * ((x - Lx/2)^2 + (y - Ly/2)^2 + (z - Lz/2)^2) / (Lx^2 + Ly^2 + Lz^2))

    function make_model()
        grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
        free_surface = SplitExplicitFreeSurface(grid; substeps=30, timestepper=free_surface_timestepper)
        return HydrostaticFreeSurfaceModel(grid; timestepper, free_surface,
                                           buoyancy = SeawaterBuoyancy(),
                                           tracers = (:T, :S))
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, T=bubble, S=bubble)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, T=bubble, S=bubble)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    fs_ts_name = nameof(typeof(free_surface_timestepper))
    prefix = "split_explicit_checkpointing_$(typeof(arch))_$(timestepper)_$(fs_ts_name)"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpointing_zstar_coordinate(arch, timestepper)
    Nx, Ny, Nz = 8, 8, 8
    Lx, Ly, Lz = 1000, 1000, 100
    Δt = 0.1

    # Perturbations that drive free surface motion (exercises z-star dynamics)
    T_init(x, y, z) = 20 + 0.01 * z + 0.1 * exp(-((x - Lx/2)^2 + (y - Ly/2)^2) / (Lx/4)^2)
    u_init(x, y, z) = 0.1 * sin(2π * x / Lx)

    function make_model()
        grid = RectilinearGrid(arch, size=(Nx, Ny, Nz),
                               x = (0, Lx), y = (0, Ly),
                               z = MutableVerticalDiscretization((-Lz, 0)))
        free_surface = SplitExplicitFreeSurface(grid; substeps=30)
        return HydrostaticFreeSurfaceModel(grid; timestepper, free_surface,
                                           buoyancy = SeawaterBuoyancy(),
                                           tracers = (:T, :S))
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, T=T_init, S=35, u=u_init)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, T=T_init, S=35, u=u_init)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "zstar_checkpointing_$(typeof(arch))_$(timestepper)"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    # Verify z-star is being exercised (non-zero free surface)
    @test maximum(abs, parent(ref_model.grid.z.ηⁿ)) > 0

    # Check grid's mutable vertical discretization fields
    ref_z = ref_model.grid.z
    new_z = new_model.grid.z
    @test all(parent(ref_z.ηⁿ) .≈ parent(new_z.ηⁿ))
    @test all(parent(ref_z.σᶜᶜⁿ) .≈ parent(new_z.σᶜᶜⁿ))
    @test all(parent(ref_z.σᶜᶜ⁻) .≈ parent(new_z.σᶜᶜ⁻))

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpointing_free_surface(arch, free_surface, timestepper)
    Nx, Ny, Nz = 16, 16, 16
    Lx, Ly, Lz = 1000, 1000, 1000
    Δt = 0.1

    bubble(x, y, z) = 0.01 * exp(-100 * ((x - Lx/2)^2 + (y - Ly/2)^2 + (z - Lz/2)^2) / (Lx^2 + Ly^2 + Lz^2))

    function make_model()
        grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz),
                               topology=(Bounded, Bounded, Bounded))
        return HydrostaticFreeSurfaceModel(grid; free_surface, timestepper,
                                           buoyancy = SeawaterBuoyancy(),
                                           tracers = (:T, :S))
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, T=bubble, S=bubble)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, T=bubble, S=bubble)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "$(nameof(typeof(free_surface)))_checkpointing_$(typeof(arch))_$(timestepper)"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpointing_lagrangian_particles(arch, timestepper)
    Nx, Ny, Nz = 8, 8, 8
    Lx, Ly, Lz = 1, 1, 1
    Δt = 0.01
    P = 10  # number of particles

    function make_model()
        grid = RectilinearGrid(arch,
                               size = (Nx, Ny, Nz),
                               extent = (Lx, Ly, Lz),
                               topology = (Periodic, Periodic, Bounded))
        xs = on_architecture(arch, 0.5 * ones(P))
        ys = on_architecture(arch, 0.5 * ones(P))
        zs = on_architecture(arch, -0.5 * ones(P))
        particles = LagrangianParticles(x=xs, y=ys, z=zs)
        return NonhydrostaticModel(grid; timestepper, particles,
                                   closure = ScalarDiffusivity(ν=1e-4, κ=1e-4))
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, u=1, v=0.5, w=0)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, u=1, v=0.5, w=0)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "lagrangian_particles_checkpointing_$(typeof(arch))_$(timestepper)"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpointing_immersed_boundary_grid(arch, boundary_type)
    Nx, Ny, Nz = 16, 16, 8
    Lx, Ly, Lz = 100, 100, 50
    Δt = 0.1

    bottom(x, y) = -40 + 10 * sin(2π * x / Lx)
    bubble(x, y, z) = 0.01 * exp(-100 * ((x - Lx/2)^2 + (y - Ly/2)^2 + (z + Lz/2)^2) / (Lx^2 + Ly^2 + Lz^2))

    function make_model()
        underlying_grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
        if boundary_type == :GridFittedBottom
            grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom))
        elseif boundary_type == :PartialCellBottom
            grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(bottom))
        end
        return @test_logs pressure_solver_log NonhydrostaticModel(grid;
                                                                  closure = ScalarDiffusivity(ν=4e-2, κ=4e-2),
                                                                  buoyancy = SeawaterBuoyancy(),
                                                                  tracers = (:T, :S))
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, T=bubble, S=bubble)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, T=bubble, S=bubble)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "immersed_boundary_checkpointing_$(typeof(arch))_$(boundary_type)"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpointing_latitude_longitude_grid(arch)
    # Use parameters that ensure numerical stability
    Nx, Ny, Nz = 8, 8, 4
    Δt = 300  # 5 minute timestep

    T_init(λ, φ, z) = 20 + 5 * (z + 1000) / 1000

    function make_model()
        grid = LatitudeLongitudeGrid(arch, size=(Nx, Ny, Nz),
                                     longitude=(0, 60),
                                     latitude=(-30, 30),
                                     z=(-1000, 0))
        free_surface = SplitExplicitFreeSurface(grid; substeps=30)
        return HydrostaticFreeSurfaceModel(grid; free_surface,
                                           coriolis = HydrostaticSphericalCoriolis(),
                                           buoyancy = SeawaterBuoyancy(),
                                           tracers = (:T, :S))
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, T=T_init, S=35)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, T=T_init, S=35)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "lat_lon_grid_checkpointing_$(typeof(arch))"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpointing_float32(arch)
    N = 8
    L = 1
    Δt = 0.1

    function make_model()
        grid = RectilinearGrid(arch, Float32, size=(N, N, N), extent=(L, L, L))
        return NonhydrostaticModel(grid)
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, u=1, v=0.5)
    ref_simulation = Simulation(ref_model; Δt=Float32(Δt), stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, u=1, v=0.5)
    simulation = Simulation(model; Δt=Float32(Δt), stop_iteration=5, verbose=false)

    prefix = "float32_checkpointing_$(typeof(arch))"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Float32(Δt), stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpointing_auxiliary_fields(arch)
    N = 8
    L = 1
    Δt = 0.1

    custom_field_init(x, y, z) = x + y + z

    function make_model()
        grid = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
        auxiliary_fields = (custom_field = CenterField(grid),)
        return NonhydrostaticModel(grid; auxiliary_fields)
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model.auxiliary_fields.custom_field, custom_field_init)
    set!(ref_model, u=1, v=0.5)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model.auxiliary_fields.custom_field, custom_field_init)
    set!(model, u=1, v=0.5)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "auxiliary_fields_checkpointing_$(typeof(arch))"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function stateless_auxiliary_fields_simulation(arch, Model, dir)
    grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
    clock = Clock(grid)
    c = CenterField(grid)

    auxiliary_fields = (operation = 2c,
                        function_field = FunctionField{Center, Center, Center}((x, y, z, t) -> t, grid; clock))

    model = Model(grid; clock, auxiliary_fields)
    simulation = Simulation(model; Δt=0.1, stop_iteration=5, verbose=false)
    simulation.output_writers[:checkpointer] = Checkpointer(model; schedule=IterationInterval(5), dir)
    return simulation
end

function test_checkpointing_stateless_auxiliary_fields(arch, Model)
    dir = mktempdir()

    simulation = stateless_auxiliary_fields_simulation(arch, Model, dir)
    @test_nowarn run!(simulation)

    # Operations and FunctionFields are computed on the fly, so they add nothing to checkpoints
    @test prognostic_state(simulation.model.auxiliary_fields) == (operation = nothing, function_field = nothing)

    restored_simulation = stateless_auxiliary_fields_simulation(arch, Model, dir)
    @test_logs pickup_log set!(restored_simulation; checkpoint=:latest)
    @test iteration(restored_simulation) == 5

    rm(dir; recursive=true)

    return nothing
end

# A stand-in for a sediment model: `sediment` evolves with the model but is not a tracer,
# so the biogeochemistry checkpoints it by extending `prognostic_state`
struct SedimentBiogeochemistry{S} <: AbstractBiogeochemistry
    sediment :: S
end

function update_biogeochemical_state!(bgc::SedimentBiogeochemistry, model)
    interior(bgc.sediment) .+= 1
    return nothing
end

Oceananigans.prognostic_state(bgc::SedimentBiogeochemistry) = (; sediment = prognostic_state(bgc.sediment))

function Oceananigans.restore_prognostic_state!(bgc::SedimentBiogeochemistry, from)
    restore_prognostic_state!(bgc.sediment, from.sediment)
    return bgc
end

Oceananigans.restore_prognostic_state!(::SedimentBiogeochemistry, ::Nothing) = nothing

# Most biogeochemical models keep all of their state in `model.tracers`
struct StatelessBiogeochemistry <: AbstractBiogeochemistry end

function sediment_simulation(arch, Model, dir)
    grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
    biogeochemistry = SedimentBiogeochemistry(Field{Center, Center, Nothing}(grid))
    model = Model(grid; biogeochemistry)
    simulation = Simulation(model; Δt=0.1, stop_iteration=5, verbose=false)
    simulation.output_writers[:checkpointer] = Checkpointer(model; schedule=IterationInterval(5), dir)
    return simulation
end

function test_checkpointing_biogeochemistry(arch, Model)
    dir = mktempdir()

    simulation = sediment_simulation(arch, Model, dir)
    @test_nowarn run!(simulation)
    sediment = Array(interior(simulation.model.biogeochemistry.sediment))

    restored_simulation = sediment_simulation(arch, Model, dir)
    fresh_sediment = Array(interior(restored_simulation.model.biogeochemistry.sediment))
    @test fresh_sediment != sediment

    @test_logs pickup_log set!(restored_simulation; checkpoint=:latest)
    restored_sediment = Array(interior(restored_simulation.model.biogeochemistry.sediment))
    @test restored_sediment == sediment

    # Biogeochemistry without state of its own adds nothing to checkpoints
    grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
    stateless_model = Model(grid; biogeochemistry=StatelessBiogeochemistry())
    @test isnothing(prognostic_state(stateless_model).biogeochemistry)

    rm(dir; recursive=true)

    return nothing
end

function test_checkpointing_closure_fields(arch, FT)
    N = 8
    L = 1
    Δt = 0.01

    u₀(x, y, z) = sin(2π*x)
    v₀(x, y, z) = cos(2π*y)
    T₀(x, y, z) = 20
    S₀(x, y, z) = 35

    function make_model()
        grid = RectilinearGrid(arch, FT, size=(N, N, N), extent=(L, L, L))
        return NonhydrostaticModel(grid;
                                   closure = SmagorinskyLilly(FT),
                                   buoyancy = SeawaterBuoyancy(FT),
                                   tracers = (:T, :S))
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, u=u₀, v=v₀, T=T₀, S=S₀)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, u=u₀, v=v₀, T=T₀, S=S₀)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "closure_fields_checkpointing_$(typeof(arch))_$(FT)"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)

    # Compare with the model that wrote the checkpoint, before time-stepping recomputes the closure fields
    test_closure_fields_equality(new_model, model)

    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpointing_smagorinsky_closure(arch, FT, timestepper, closure, closure_name)
    Nx, Ny, Nz = 8, 8, 8
    Lx, Ly, Lz = 1, 1, 1
    Δt = 0.1

    u_init(x, y, z) = sin(2π * z / Lz)

    function make_model()
        grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
        return NonhydrostaticModel(grid; timestepper, closure,
                                   buoyancy = SeawaterBuoyancy(FT),
                                   tracers = (:T, :S))
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, u=u_init)
    set!(ref_model, T=20, S=35)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, u=u_init)
    set!(model, T=20, S=35)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "$(closure_name)_checkpointing_$(typeof(arch))_$(FT)_$(timestepper)"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)

    # Compare with the model that wrote the checkpoint, before time-stepping recomputes the closure fields
    test_closure_fields_equality(new_model, model)

    @test_nowarn run!(new_simulation)

    # Verify closure-specific fields
    new_cf = new_model.closure_fields
    ref_cf = ref_model.closure_fields

    if closure isa DirectionallyAveragedDynamicSmagorinsky
        @test all(Array(interior(new_cf.𝒥ᴸᴹ)) .≈ Array(interior(ref_cf.𝒥ᴸᴹ)))
        @test all(Array(interior(new_cf.𝒥ᴹᴹ)) .≈ Array(interior(ref_cf.𝒥ᴹᴹ)))
    elseif closure isa LagrangianAveragedDynamicSmagorinsky
        @test new_cf.previous_compute_time[] ≈ ref_cf.previous_compute_time[]
        @test all(Array(interior(new_cf.𝒥ᴸᴹ)) .≈ Array(interior(ref_cf.𝒥ᴸᴹ)))
        @test all(Array(interior(new_cf.𝒥ᴹᴹ)) .≈ Array(interior(ref_cf.𝒥ᴹᴹ)))
        @test all(Array(interior(new_cf.𝒥ᴸᴹ⁻)) .≈ Array(interior(ref_cf.𝒥ᴸᴹ⁻)))
        @test all(Array(interior(new_cf.𝒥ᴹᴹ⁻)) .≈ Array(interior(ref_cf.𝒥ᴹᴹ⁻)))
    end

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model; atol=1e-20)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpointing_ri_based_closure(arch, FT, timestepper)
    Nx, Ny, Nz = 8, 8, 16
    Lx, Ly, Lz = 100, 100, 100
    Δt = 60

    T_init(x, y, z) = 20 + 0.01 * z
    u_init(x, y, z) = 0.1 * z / Lz

    function make_model()
        grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
        return @test_logs ri_based_log HydrostaticFreeSurfaceModel(grid; timestepper,
                                                                   closure = RiBasedVerticalDiffusivity(FT, Cᵃᵛ=0.6),
                                           buoyancy = SeawaterBuoyancy(FT),
                                           tracers = (:T, :S))
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, T=T_init, S=35, u=u_init)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, T=T_init, S=35, u=u_init)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "ri_based_checkpointing_$(typeof(arch))_$(FT)_$(timestepper)"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)

    # Compare with the model that wrote the checkpoint, before time-stepping recomputes the closure fields
    test_closure_fields_equality(new_model, model)

    @test_nowarn run!(new_simulation)

    # Verify closure field state matches reference at iteration 10
    @test all(Array(interior(new_model.closure_fields.κc)) .≈ Array(interior(ref_model.closure_fields.κc)))
    @test all(Array(interior(new_model.closure_fields.κu)) .≈ Array(interior(ref_model.closure_fields.κu)))

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpointing_catke_closure(arch, FT, timestepper, closure=CATKEVerticalDiffusivity(FT))
    Nx, Ny, Nz = 8, 8, 8
    Lx, Ly, Lz = 100, 100, 100
    Δt = 0.1

    T_init(x, y, z) = 20 + 0.01 * z
    u_init(x, y, z) = 0.01 * sin(2π * x / Lx + 3π * y / Ly)

    function make_model()
        grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
        return HydrostaticFreeSurfaceModel(grid; timestepper,
                                           closure,
                                           buoyancy = SeawaterBuoyancy(FT),
                                           tracers = (:T, :S))
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, T=T_init, S=35, u=u_init)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, T=T_init, S=35, u=u_init)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    closure_prefix = closure isa CATKEVerticalDiffusivity ? "catke" :
                     closure isa NTuple{1} && closure[1] isa CATKEVerticalDiffusivity ? "catke" :
                     (closure isa Tuple && any(x -> x isa CATKEVerticalDiffusivity, closure)) ? "catke_etal" :
                     "some_closure"

    prefix = closure_prefix * "_checkpointing_$(typeof(arch))_$(FT)_$(timestepper)"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)

    # Compare with the model that wrote the checkpoint, before time-stepping recomputes the closure fields
    test_closure_fields_equality(new_model, model)

    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    # We need a small atol because while all prognostic fields are exactly equal, the e
    # field can have tiny differences due to floating-point ordering with RK3 I think.
    atol = timestepper == :SplitRungeKutta3 ? 1e-20 : 0
    test_model_equality(new_model, ref_model; atol)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpointing_tke_dissipation_closure(arch, FT, timestepper)
    Nx, Ny, Nz = 8, 8, 8
    Lx, Ly, Lz = 100, 100, 100
    Δt = 60

    T_init(x, y, z) = 20 + 0.01 * z
    u_init(x, y, z) = 0.01 * sin(2π * x / Lx + 3π * y / Ly)

    function make_model()
        grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
        return HydrostaticFreeSurfaceModel(grid; timestepper,
                                           closure = TKEDissipationVerticalDiffusivity(FT),
                                           buoyancy = SeawaterBuoyancy(FT),
                                           tracers = (:T, :S))
    end

    if timestepper == :SplitRungeKutta3
        # See: https://github.com/CliMA/Oceananigans.jl/issues/5127
        @test_broken make_model() isa HydrostaticFreeSurfaceModel
        return nothing
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, T=T_init, S=35, u=u_init)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)

    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, T=T_init, S=35, u=u_init)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "tke_dissipation_checkpointing_$(typeof(arch))_$(FT)_$(timestepper)"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)

    # Compare with the model that wrote the checkpoint, before time-stepping recomputes the closure fields
    test_closure_fields_equality(new_model, model)

    @test_nowarn run!(new_simulation)

    # Verify previous_velocities state matches reference at iteration 10
    ref_pv = ref_model.closure_fields.previous_velocities
    new_pv = new_model.closure_fields.previous_velocities
    @test all(Array(interior(new_pv.u)) .≈ Array(interior(ref_pv.u)))
    @test all(Array(interior(new_pv.v)) .≈ Array(interior(ref_pv.v)))

    # Compare final states at iteration 10
    # We need a small atol because while all prognostic fields are exactly equal, the e and ϵ
    # fields can have tiny differences due to floating-point ordering with RK3 I think.
    atol = timestepper == :SplitRungeKutta3 ? 1e-16 : 0
    test_model_equality(new_model, ref_model; atol)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

@inline field_free_surface_forcing(i, j, k, grid, clock, fields, Fη) = @inbounds Fη[i, j, 1]

function test_zstar_restart_with_externally_updated_free_surface_forcing(arch, timestepper)
    Nx, Ny, Nz = 8, 8, 4
    Lx, Ly, Lz = 1000, 1000, 100
    Δt = 1

    # Mimics a coupled model that updates the free-surface forcing after each ocean step
    function update_forcing!(Fη, model)
        n = model.clock.iteration
        F₀ = 1e-4
        set!(Fη, (x, y) -> F₀ * cos(n / 2) * sin(2π * x / Lx) * cos(2π * y / Ly))
        return nothing
    end

    function make_simulation(stop_iteration)
        grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), x=(0, Lx), y=(0, Ly),
                               z=MutableVerticalDiscretization((-Lz, 0)))

        Fη = Field{Center, Center, Nothing}(grid)
        forcing = (; η = Forcing(field_free_surface_forcing; discrete_form=true, parameters=Fη))
        free_surface = SplitExplicitFreeSurface(grid; substeps=10)

        model = HydrostaticFreeSurfaceModel(grid; timestepper, free_surface, forcing,
                                            buoyancy = SeawaterBuoyancy(),
                                            tracers = (:T, :S))

        set!(model, T=(x, y, z) -> 20 + 0.01z, S=35)

        simulation = Simulation(model; Δt, stop_iteration, verbose=false)
        simulation.callbacks[:forcing] = Callback(sim -> update_forcing!(Fη, sim.model))

        return simulation, Fη
    end

    ref_simulation, _ = make_simulation(10)
    run!(ref_simulation)

    prefix = "zstar_forced_restart_$(typeof(arch))_$(timestepper)"
    simulation, _ = make_simulation(5)
    simulation.output_writers[:checkpointer] = Checkpointer(simulation.model; schedule=IterationInterval(5), prefix)
    run!(simulation)

    new_simulation, new_Fη = make_simulation(10)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_simulation.model; schedule=IterationInterval(5), prefix)
    set!(new_simulation; checkpoint=:latest)

    # The coupled model restores its own state, including the forcing computed after the last step
    update_forcing!(new_Fη, new_simulation.model)
    run!(new_simulation)

    ref_model = ref_simulation.model
    new_model = new_simulation.model

    @test iteration(new_simulation) == iteration(ref_simulation) == 10
    @test maximum(abs, interior(ref_model.free_surface.displacement)) > 0

    test_model_equality(new_model, ref_model)
    @test Array(parent(new_model.grid.z.∂t_σ)) == Array(parent(ref_model.grid.z.∂t_σ))
    @test Array(parent(new_model.grid.z.ηⁿ)) == Array(parent(ref_model.grid.z.ηⁿ))

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpoint_continuation_matches_direct(arch, timestepper)
    Nx, Ny, Nz = 8, 8, 8
    Lx, Ly, Lz = 1, 1, 1
    Δt = 0.01

    # Run A: Direct run for 10 iterations
    grid_A = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
    model_A = NonhydrostaticModel(grid_A; timestepper,
                                  closure = ScalarDiffusivity(ν=1e-4, κ=1e-4),
                                  buoyancy = SeawaterBuoyancy(),
                                  tracers = (:T, :S))

    bubble(x, y, z) = 0.01 * exp(-100 * ((x - Lx/2)^2 + (y - Ly/2)^2 + (z - Lz/2)^2) / (Lx^2 + Ly^2 + Lz^2))
    set!(model_A, T=bubble, S=bubble, u=0.1)

    simulation_A = Simulation(model_A; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(simulation_A)

    # Run B: Run 5 iterations, checkpoint, restore, run 5 more
    grid_B = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
    model_B = NonhydrostaticModel(grid_B; timestepper,
                                  closure = ScalarDiffusivity(ν=1e-4, κ=1e-4),
                                  buoyancy = SeawaterBuoyancy(),
                                  tracers = (:T, :S))

    set!(model_B, T=bubble, S=bubble, u=0.1)

    simulation_B = Simulation(model_B; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "continuation_test_$(typeof(arch))_$(timestepper)"
    simulation_B.output_writers[:checkpointer] = Checkpointer(model_B,
                                                              schedule = IterationInterval(5),
                                                              prefix = prefix)

    @test_nowarn run!(simulation_B)

    # Create fresh model and restore from checkpoint
    grid_B_new = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
    model_B_new = NonhydrostaticModel(grid_B_new; timestepper,
                                      closure = ScalarDiffusivity(ν=1e-4, κ=1e-4),
                                      buoyancy = SeawaterBuoyancy(),
                                      tracers = (:T, :S))

    simulation_B_new = Simulation(model_B_new; Δt=Δt, stop_iteration=10, verbose=false)

    simulation_B_new.output_writers[:checkpointer] = Checkpointer(model_B_new,
                                                                  schedule = IterationInterval(5),
                                                                  prefix = prefix)

    @test_logs pickup_log set!(simulation_B_new; checkpoint=:latest)

    # Continue running for 5 more iterations (to iteration 10)
    @test_nowarn run!(simulation_B_new)

    # Verify both models have the same final state
    @test iteration(simulation_A) == iteration(simulation_B_new) == 10

    fields_A = prognostic_fields(model_A)
    fields_B = prognostic_fields(model_B_new)

    for name in keys(fields_A)
        @test all(fields_A[name].data .≈ fields_B[name].data)
    end

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_stateful_schedule_checkpointing(arch, schedule_type)
    N = 8
    L = 1
    Δt = 0.1

    grid = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
    model = NonhydrostaticModel(grid)
    set!(model, u=1, v=0.5)

    if schedule_type == :SpecifiedTimes
        schedule = SpecifiedTimes(0.5, 1.0, 1.5, 2.0)
    elseif schedule_type == :ConsecutiveIterations
        schedule = ConsecutiveIterations(TimeInterval(0.5))
    elseif schedule_type == :TimeInterval
        schedule = TimeInterval(0.5)
    elseif schedule_type == :WallTimeInterval
        schedule = WallTimeInterval(0.5)  # 0.5 seconds
    end

    simulation = Simulation(model; Δt=Δt, stop_iteration=15, verbose=false)

    prefix = "schedule_checkpointing_$(typeof(arch))_$(schedule_type)"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(10),
                                                            prefix = prefix)

    # We will test the schedule via a callback that does nothing.
    simulation.callbacks[:test_schedule] = Callback(_ -> nothing, schedule)

    @test_nowarn run!(simulation)

    original_schedule = simulation.callbacks[:test_schedule].schedule

    new_grid = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
    new_model = NonhydrostaticModel(new_grid)

    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=15, verbose=false)

    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(10),
                                                                prefix = prefix)

    # Add callback with fresh schedule
    if schedule_type == :SpecifiedTimes
        new_schedule = SpecifiedTimes(0.5, 1.0, 1.5, 2.0)
    elseif schedule_type == :ConsecutiveIterations
        new_schedule = ConsecutiveIterations(TimeInterval(0.5))
    elseif schedule_type == :TimeInterval
        new_schedule = TimeInterval(0.5)
    elseif schedule_type == :WallTimeInterval
        new_schedule = WallTimeInterval(0.5)
    end

    new_simulation.callbacks[:test_schedule] = Callback(_ -> nothing, new_schedule)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)

    # Run the restored simulation to completion
    @test_nowarn run!(new_simulation)

    # Both should be at iteration 15
    original_schedule = simulation.callbacks[:test_schedule].schedule
    restored_schedule = new_simulation.callbacks[:test_schedule].schedule

    if schedule_type == :SpecifiedTimes
        @test restored_schedule.previous_actuation == original_schedule.previous_actuation
    elseif schedule_type == :ConsecutiveIterations
        @test restored_schedule.previous_parent_actuation_iteration == original_schedule.previous_parent_actuation_iteration
        @test restored_schedule.parent.actuations == original_schedule.parent.actuations
    elseif schedule_type == :TimeInterval
        @test restored_schedule.first_actuation_time == original_schedule.first_actuation_time
        @test restored_schedule.actuations == original_schedule.actuations
    elseif schedule_type == :WallTimeInterval
        @test restored_schedule.interval == original_schedule.interval
    end

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_changed_specified_times_pickup(arch)
    dir = mktempdir()

    function recording_simulation(times, stop_time)
        grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
        simulation = Simulation(NonhydrostaticModel(grid); Δt=0.25, stop_time, verbose=false)
        simulation.output_writers[:checkpointer] = Checkpointer(simulation.model; schedule=TimeInterval(2), dir, prefix="checkpoint")
        actuation_times = Float64[]
        simulation.callbacks[:record] = Callback(sim -> push!(actuation_times, time(sim)), SpecifiedTimes(times...))
        return simulation, actuation_times
    end

    simulation, _ = recording_simulation([1, 3, 4], 2)
    run!(simulation)

    # Drop the time that was already reached before the checkpoint
    restored, actuation_times = recording_simulation([3, 4], 4)
    @test_logs pickup_log set!(restored; checkpoint=:latest)
    run!(restored)

    @test actuation_times == [3, 4]

    rm(dir; recursive=true)
    return nothing
end

function adaptive_simulation(arch, dir)
    grid = RectilinearGrid(arch, size=(8, 8), x=(0, 1), z=(0, 1), topology=(Periodic, Flat, Bounded))
    model = NonhydrostaticModel(grid; advection=WENO(order=3))
    set!(model, u=(x, z) -> sin(2π * x) * z)
    simulation = Simulation(model; Δt=0.01, stop_time=1, verbose=false)
    conjure_time_step_wizard!(simulation, IterationInterval(1); cfl=0.5)
    simulation.output_writers[:checkpointer] = Checkpointer(model; schedule=TimeInterval(0.5), dir, prefix="checkpoint")
    return simulation
end

function test_adaptive_time_step_pickup(arch)
    dir = mktempdir()

    simulation = adaptive_simulation(arch, dir)
    time_steps = Dict{Int, Float64}()
    add_callback!(simulation, sim -> time_steps[iteration(sim)] = sim.Δt)
    run!(simulation)

    checkpoint_iteration = minimum(n for n in keys(time_steps) if n > 0 && isfile(joinpath(dir, "checkpoint_iteration$n.jld2")))
    @test checkpoint_iteration < iteration(simulation)

    restored_simulation = adaptive_simulation(arch, dir)
    @test_logs pickup_log set!(restored_simulation; iteration=checkpoint_iteration)
    @test restored_simulation.Δt == time_steps[checkpoint_iteration]
    @test restored_simulation.Δt > restored_simulation.model.clock.last_Δt # the step to the checkpoint was shortened

    run!(restored_simulation)
    @test iteration(restored_simulation) == iteration(simulation)
    @test restored_simulation.Δt == simulation.Δt
    test_model_equality(restored_simulation.model, simulation.model)

    rm(dir; recursive=true)
    return nothing
end

function test_changed_fixed_time_step_pickup(arch)
    dir = mktempdir()

    function fixed_time_step_simulation(Δt, stop_iteration)
        grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
        simulation = Simulation(NonhydrostaticModel(grid); Δt, stop_iteration, verbose=false)
        simulation.output_writers[:checkpointer] = Checkpointer(simulation.model; schedule=IterationInterval(2), dir, prefix="checkpoint")
        return simulation
    end

    run!(fixed_time_step_simulation(0.5, 2))

    restored_simulation = fixed_time_step_simulation(0.25, 4)
    @test_logs pickup_log run!(restored_simulation; pickup=2)
    @test time(restored_simulation) == 2 * 0.5 + 2 * 0.25

    rm(dir; recursive=true)
    return nothing
end

mutable struct ActuationCounter <: Function
    actuations :: Int
end

(counter::ActuationCounter)(sim) = counter.actuations += 1

Oceananigans.prognostic_state(counter::ActuationCounter) = (; actuations = counter.actuations)

function Oceananigans.restore_prognostic_state!(counter::ActuationCounter, state)
    counter.actuations = state.actuations
    return counter
end

Oceananigans.restore_prognostic_state!(::ActuationCounter, ::Nothing) = nothing

function test_stateful_callback_checkpointing(arch)
    grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
    simulation = Simulation(NonhydrostaticModel(grid); Δt=0.1, stop_iteration=10, verbose=false)

    prefix = "stateful_callback_checkpointing_$(typeof(arch))"
    simulation.output_writers[:checkpointer] = Checkpointer(simulation.model, schedule=IterationInterval(10), prefix=prefix)
    simulation.callbacks[:counter] = Callback(ActuationCounter(0), IterationInterval(1))

    run!(simulation)
    checkpointed_actuations = simulation.callbacks[:counter].func.actuations
    @test checkpointed_actuations > 0

    new_simulation = Simulation(NonhydrostaticModel(RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))); Δt=0.1, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_simulation.model, schedule=IterationInterval(10), prefix=prefix)
    new_simulation.callbacks[:counter] = Callback(ActuationCounter(0), IterationInterval(1))

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
    @test new_simulation.callbacks[:counter].func.actuations == checkpointed_actuations

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_windowed_time_average_checkpointing(arch, WriterType)
    Nx, Ny, Nz = 8, 8, 8
    Lx, Ly, Lz = 1, 1, 1
    Δt = 0.1

    grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
    model = NonhydrostaticModel(grid)

    # Set up initial conditions that will produce non-trivial averages
    u_init(x, y, z) = sin(2π * x / Lx)
    set!(model, u=u_init)

    simulation = Simulation(model; Δt=Δt, stop_iteration=8, verbose=false)

    # Writer-specific settings
    if WriterType == JLD2Writer
        prefix = "wta_checkpointing_jld2_$(typeof(arch))"
        ext = ".jld2"
        output_key = :u
    else  # NetCDFWriter
        prefix = "wta_checkpointing_netcdf_$(typeof(arch))"
        ext = ".nc"
        output_key = "u"
    end

    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(8),
                                                            prefix = prefix)

    simulation.output_writers[:averaged] = WriterType(model, model.velocities,
                                                      schedule = AveragedTimeInterval(1.0, window=0.5),
                                                      filename = "$(prefix)_averaged$(ext)",
                                                      overwrite_files = true)

    @test_nowarn run!(simulation)

    # Store reference state at iteration 8
    writer = simulation.output_writers[:averaged]
    wta_u = writer.outputs[output_key]

    original_result = copy(Array(wta_u.result))
    original_window_start_time = wta_u.window_start_time
    original_window_start_iteration = wta_u.window_start_iteration
    original_previous_collection_time = wta_u.previous_collection_time
    original_collecting = wta_u.schedule.collecting
    original_actuations = wta_u.schedule.actuations

    # Create new simulation and restore from checkpoint at iteration 8
    new_grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
    new_model = NonhydrostaticModel(new_grid)

    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=15, verbose=false)

    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(8),
                                                                prefix = prefix)

    new_simulation.output_writers[:averaged] = WriterType(new_model, new_model.velocities,
                                                          schedule = AveragedTimeInterval(1.0, window=0.5),
                                                          filename = "$(prefix)_averaged_restored$(ext)",
                                                          overwrite_files = true)

    # Restore from checkpoint at iteration 8
    @test_logs pickup_log set!(new_simulation; iteration=8)

    # Verify WindowedTimeAverage state was restored
    new_writer = new_simulation.output_writers[:averaged]
    new_wta_u = new_writer.outputs[output_key]

    @test new_wta_u.window_start_time == original_window_start_time
    @test new_wta_u.window_start_iteration == original_window_start_iteration
    @test new_wta_u.previous_collection_time == original_previous_collection_time
    @test new_wta_u.schedule.collecting == original_collecting
    @test new_wta_u.schedule.actuations == original_actuations

    # Most importantly: verify the accumulated result data was restored
    @test all(Array(new_wta_u.result) .≈ original_result)

    rm.(glob("$(prefix)*$(ext)"), force=true)
    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

# This test verifies that checkpointing in the middle of a time-averaging window
# produces the exact same result as a continuous (uninterrupted) run.
#
# With AveragedTimeInterval(1.0, window=0.5) or AveragedSpecifiedTimes([1.0, 2.0], window=0.5) and Δt=0.1:
# - Output is written at time 1.0
# - Each output is the time-average over the preceding 0.5 time window
# - The first averaging window spans time 0.5 → 1.0 (iterations 5-10)
#
# Timeline:  0.0 -------- 0.5 ======== 0.7 ======== 1.0
#                          ↑            ↑            ↑
#                     window starts  CHECKPOINT   window ends
#                     collecting=true              (output written)
#
# Test strategy:
# 1. Run A (continuous): Runs from iteration 0 → 10 without interruption
# 2. Run B (checkpointed):
#    - Runs from iteration 0 → 7, checkpoints at iteration 7 (time 0.7)
#    - At this point, the WTA is actively collecting (collecting=true)
#    - The result field contains a partial average (accumulated from time 0.5 to 0.7)
# 3. Run B_new (restored): Creates a fresh simulation, restores from checkpoint,
#    continues to iteration 10
#
# At iteration 10, the test verifies:
# - Both runs have the same averaging and output schedule state
# - The final time-averaged results are identical (wta_A.result ≈ wta_B.result)
#
# If the WindowedTimeAverage state isn't properly checkpointed/restored, the restored
# simulation would lose the partial accumulated average and produce incorrect output.
function test_windowed_time_average_continuation_correctness(arch, WriterType, schedule)
    Nx, Ny, Nz = 8, 8, 8
    Lx, Ly, Lz = 1, 1, 1
    Δt = 0.1

    if WriterType == JLD2Writer
        prefix_A = "wta_continuous_jld2_$(typeof(arch))"
        prefix_B = "wta_checkpoint_jld2_$(typeof(arch))"
        ext = ".jld2"
        output_key = :u
    elseif WriterType == NetCDFWriter
        prefix_A = "wta_continuous_netcdf_$(typeof(arch))"
        prefix_B = "wta_checkpoint_netcdf_$(typeof(arch))"
        ext = ".nc"
        output_key = "u"
    end

    # Run A: Continuous run from 0 to iteration 10
    grid_A = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
    model_A = NonhydrostaticModel(grid_A)
    u_init(x, y, z) = sin(2π * x / Lx) * cos(2π * y / Ly)
    set!(model_A, u=u_init, v=0.1)

    simulation_A = Simulation(model_A; Δt=Δt, stop_iteration=10, verbose=false)

    simulation_A.output_writers[:averaged] = WriterType(model_A, model_A.velocities;
                                                       schedule,
                                                       filename = "$(prefix_A)$(ext)",
                                                       overwrite_files = true)

    @test_nowarn run!(simulation_A)

    # Run B: From 0 to iteration 7, checkpoint in middle of first window
    grid_B = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
    model_B = NonhydrostaticModel(grid_B)
    set!(model_B, u=u_init, v=0.1)

    simulation_B = Simulation(model_B; Δt=Δt, stop_iteration=7, verbose=false)

    simulation_B.output_writers[:checkpointer] = Checkpointer(model_B,
                                                              schedule = IterationInterval(7),
                                                              prefix = prefix_B)
    simulation_B.output_writers[:averaged] = WriterType(model_B, model_B.velocities;
                                                        schedule,
                                                        filename = "$(prefix_B)$(ext)",
                                                        overwrite_files = true)

    @test_nowarn run!(simulation_B)

    # Verify checkpoint was taken during active collection
    wta_B_at_checkpoint = simulation_B.output_writers[:averaged].outputs[output_key]
    @test wta_B_at_checkpoint.schedule.collecting == true

    # Run B_new: Restore from iteration 7, continue to iteration 10
    grid_B_new = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
    model_B_new = NonhydrostaticModel(grid_B_new)

    simulation_B_new = Simulation(model_B_new; Δt=Δt, stop_iteration=10, verbose=false)

    simulation_B_new.output_writers[:checkpointer] = Checkpointer(model_B_new,
                                                                  schedule = IterationInterval(7),
                                                                  prefix = prefix_B)
    simulation_B_new.output_writers[:averaged] = WriterType(model_B_new, model_B_new.velocities;
                                                            schedule,
                                                            filename = "$(prefix_B)_restored$(ext)",
                                                            overwrite_files = true)

    @test_logs pickup_log set!(simulation_B_new; checkpoint=:latest)
    @test_nowarn run!(simulation_B_new)

    # Compare at iteration 10 (time 1.0) - first window just completed
    wta_A = simulation_A.output_writers[:averaged].outputs[output_key]
    wta_B = simulation_B_new.output_writers[:averaged].outputs[output_key]

    @test next_actuation_time(wta_A.schedule) == next_actuation_time(wta_B.schedule)
    @test simulation_A.output_writers[:averaged].schedule.actuations == simulation_B_new.output_writers[:averaged].schedule.actuations

    # The accumulated averages should be identical
    @test all(Array(wta_A.result) .≈ Array(wta_B.result))

    rm.(glob("$(prefix_A)*$(ext)"), force=true)
    rm.(glob("$(prefix_B)*$(ext)"), force=true)
    rm.(glob("$(prefix_B)_iteration*.jld2"), force=true)

    return nothing
end

# Checkpoint mid-window with specified times [1, 2], pick up with [1, 2, 3]:
# the restored writer must write only the completed average at t = 2.
function test_extended_averaged_specified_times_pickup(arch, WriterType)
    dir = mktempdir()
    ext = WriterType == JLD2Writer ? ".jld2" : ".nc"
    output_key = WriterType == JLD2Writer ? :u : "u"
    u_init(x, y, z) = sin(2π * x) * cos(2π * y)

    function averaged_simulation(times, stop_iteration, filename)
        grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
        model = NonhydrostaticModel(grid)
        set!(model, u=u_init, v=0.1)
        simulation = Simulation(model; Δt=0.1, stop_iteration, verbose=false)
        simulation.output_writers[:checkpointer] = Checkpointer(model; schedule=IterationInterval(17), dir, prefix="checkpoint")
        simulation.output_writers[:averaged] = WriterType(model, model.velocities; dir, filename,
                                                          schedule = AveragedSpecifiedTimes(times, window=0.5),
                                                          overwrite_files = true)
        return simulation
    end

    continuous = averaged_simulation([1.0, 2.0, 3.0], 22, "continuous$ext")
    run!(continuous)

    interrupted = averaged_simulation([1.0, 2.0], 17, "interrupted$ext")
    run!(interrupted)

    restored = averaged_simulation([1.0, 2.0, 3.0], 22, "restored$ext")
    @test_logs pickup_log set!(restored; checkpoint=:latest)
    @test_nowarn run!(restored)

    @test part_file_times(joinpath(dir, "continuous$ext")) ≈ [0, 1, 2]
    @test part_file_times(joinpath(dir, "restored$ext")) ≈ [2]

    wta_continuous = continuous.output_writers[:averaged].outputs[output_key]
    wta_restored = restored.output_writers[:averaged].outputs[output_key]
    @test Array(wta_continuous.result) ≈ Array(wta_restored.result)

    rm(dir; recursive=true)
    return nothing
end

function test_changed_averaged_time_interval(arch)
    prefix = "changed_averaged_time_interval_$(typeof(arch))"
    partial_file = "$(prefix)_partial.jld2"
    restored_file = "$(prefix)_restored.jld2"
    clock_time(model) = [model.clock.time]
    expected_average = 1.05days

    grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 1, 1))
    partial_model = NonhydrostaticModel(grid)
    partial_simulation = Simulation(partial_model; Δt=0.1days, stop_time=0.5days, verbose=false)
    partial_simulation.output_writers[:checkpointer] =
        Checkpointer(partial_model, schedule=IterationInterval(5), prefix=prefix)
    partial_simulation.output_writers[:averaged] =
        JLD2Writer(partial_model, (; clock_time),
                   schedule = AveragedTimeInterval(1day),
                   filename = partial_file,
                   overwrite_files = true)

    @test_nowarn run!(partial_simulation)

    partial_average = only(values(partial_simulation.output_writers[:averaged].outputs))
    @test partial_average.schedule.collecting
    @test partial_average.previous_collection_time - partial_average.window_start_time == 0.5days
    @test only(Array(partial_average.result)) ≈ 0.3days

    restored_model = NonhydrostaticModel(grid)
    restored_simulation = Simulation(restored_model; Δt=0.1days, stop_time=2days, verbose=false)
    restored_simulation.output_writers[:checkpointer] =
        Checkpointer(restored_model, schedule=IterationInterval(5), prefix=prefix)
    restored_simulation.output_writers[:averaged] =
        JLD2Writer(restored_model, (; clock_time),
                   schedule = AveragedTimeInterval(2days),
                   filename = restored_file,
                   overwrite_files = true)

    @test_logs pickup_log set!(restored_simulation; checkpoint="$(prefix)_iteration5.jld2")
    restored_cache = only(values(restored_simulation.output_writers[:averaged].outputs))
    @test restored_cache.previous_collection_time - restored_cache.window_start_time == 0.5days
    @test only(Array(restored_cache.result)) ≈ 0.3days

    @test_nowarn run!(restored_simulation)

    restored_average = only(values(restored_simulation.output_writers[:averaged].outputs))
    @test restored_average.window_start_time == 0
    @test restored_average.previous_collection_time == 2days
    @test only(Array(restored_average.result)) ≈ expected_average

    jldopen(restored_file, "r") do file
        iterations = sort(parse.(Int, keys(file["timeseries/t"])))
        final_iteration = last(iterations)
        final_time = file["timeseries/t/$final_iteration"]
        final_average = only(file["timeseries/clock_time/$final_iteration"])

        @test final_time == 2days
        @test final_average ≈ expected_average
    end

    rm.(glob("$(prefix)*.jld2"), force=true)

    return nothing
end

function test_inconsistent_averaged_time_interval_checkpoint(arch)
    prefix = "inconsistent_averaged_time_interval_$(typeof(arch))"
    partial_file = "$(prefix)_partial.jld2"
    restored_file = "$(prefix)_restored.jld2"
    clock_time(model) = [model.clock.time]

    grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 1, 1))
    partial_model = NonhydrostaticModel(grid)
    partial_simulation = Simulation(partial_model; Δt=0.1days, stop_time=3days, verbose=false)
    partial_simulation.output_writers[:checkpointer] =
        Checkpointer(partial_model, schedule=IterationInterval(30), prefix=prefix)
    partial_simulation.output_writers[:averaged] =
        JLD2Writer(partial_model, (; clock_time),
                   schedule = AveragedTimeInterval(1day),
                   filename = partial_file,
                   overwrite_files = true)

    @test_nowarn run!(partial_simulation)

    # Reproduce a checkpoint written by the old restore code: the interval was
    # changed to five days but the actuation count still belongs to one-day output.
    poisoned_writer = partial_simulation.output_writers[:averaged]
    poisoned_writer.schedule.interval = 5days
    for average in values(poisoned_writer.outputs)
        average.schedule.interval = 5days
        average.schedule.window = 5days
    end
    @test poisoned_writer.schedule.actuations == 3
    @test_nowarn checkpoint(partial_simulation)

    restored_model = NonhydrostaticModel(grid)
    restored_simulation = Simulation(restored_model; Δt=0.1days, stop_time=8days, verbose=false)
    restored_simulation.output_writers[:checkpointer] =
        Checkpointer(restored_model, schedule=IterationInterval(30), prefix=prefix)
    restored_simulation.output_writers[:averaged] =
        JLD2Writer(restored_model, (; clock_time),
                   schedule = AveragedTimeInterval(5days),
                   filename = restored_file,
                   overwrite_files = true)

    @test_logs pickup_log set!(restored_simulation; checkpoint="$(prefix)_iteration30.jld2")

    restored_writer = restored_simulation.output_writers[:averaged]
    restored_average = only(values(restored_writer.outputs))
    @test restored_writer.schedule.first_actuation_time == 3days
    @test restored_writer.schedule.actuations == 0
    @test restored_average.schedule.first_actuation_time == 3days
    @test restored_average.schedule.actuations == 0
    @test !restored_average.schedule.collecting
    @test restored_average.previous_collection_time == 3days

    @test_nowarn run!(restored_simulation)

    jldopen(restored_file, "r") do file
        iterations = sort(parse.(Int, keys(file["timeseries/t"])))
        final_iteration = last(iterations)
        @test file["timeseries/t/$final_iteration"] == 8days
    end

    rm.(glob("$(prefix)*.jld2"), force=true)
    return nothing
end

function test_checkpoint_empty_tracers(arch)
    N = 8
    L = 1
    Δt = 0.1

    function make_model()
        grid = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
        return NonhydrostaticModel(grid; tracers=())
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, u=1, v=0.5)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, checkpoint
    model = make_model()
    set!(model, u=1, v=0.5)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "empty_tracers_checkpointing_$(typeof(arch))"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(5),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=:latest)
    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpoint_missing_file_warning(arch)
    N = 8
    L = 1
    Δt = 0.1

    grid = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
    model = NonhydrostaticModel(grid)

    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    # Use a unique prefix that doesn't have any checkpoint files
    prefix = "nonexistent_checkpoint_$(typeof(arch))_$(rand(1:100000))"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(5),
                                                            prefix = prefix)

    # Should warn but not error when no checkpoint files exist
    @test_logs (:warn,) set!(simulation; checkpoint=:latest)

    # Simulation should still be at iteration 0
    @test iteration(simulation) == 0

    return nothing
end

function test_pickup_with_directory_in_prefix(arch)
    grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 1, 1))
    directory = mktempdir()
    prefix = joinpath(directory, "directory_in_prefix")

    function checkpointed_simulation(stop_iteration)
        simulation = Simulation(NonhydrostaticModel(grid); Δt=1, stop_iteration, verbose=false)
        simulation.output_writers[:checkpointer] = Checkpointer(simulation.model; schedule=IterationInterval(2), prefix)
        return simulation
    end

    run!(checkpointed_simulation(4))
    @test isfile(joinpath(directory, "directory_in_prefix_iteration4.jld2"))

    simulation = checkpointed_simulation(6)
    @test_logs pickup_log set!(simulation; checkpoint=:latest)
    @test iteration(simulation) == 4

    rm(directory; recursive=true)

    return nothing
end

function test_pickup_mode_selection_and_default(arch)
    N = 4
    L = 1
    Δt = 1.0

    function make_simulation(; stop_iteration=3)
        grid = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
        model = NonhydrostaticModel(grid)
        return Simulation(model; Δt=Δt, stop_iteration=stop_iteration, verbose=false)
    end

    prefix = "pickup_mode_selection_$(typeof(arch))_$(rand(UInt))"

    try
        simulation = make_simulation(stop_iteration=3)
        simulation.output_writers[:checkpointer] = Checkpointer(simulation.model,
                                                                schedule = IterationInterval(1),
                                                                prefix = prefix,
                                                                cleanup = false)
        @test_nowarn run!(simulation)

        first_filepath = "$(prefix)_iteration1.jld2"
        @test isfile(first_filepath)

        # Make iteration 1 the most recently modified checkpoint.
        sleep(1.1)
        touch(first_filepath)

        # Explicit iteration-based pickup.
        iter_sim = make_simulation(stop_iteration=3)
        iter_sim.output_writers[:checkpointer] = Checkpointer(iter_sim.model,
                                                              schedule = IterationInterval(1),
                                                              prefix = prefix,
                                                              cleanup = false)
        @test_logs (:info, r"iteration2\.jld2") set!(iter_sim; iteration=2)
        @test iteration(iter_sim) == 2

        # Explicit recent-timestamp pickup.
        recent_sim = make_simulation(stop_iteration=3)
        recent_sim.output_writers[:checkpointer] = Checkpointer(recent_sim.model,
                                                                schedule = IterationInterval(1),
                                                                prefix = prefix,
                                                                cleanup = false)
        @test_logs (:info, r"iteration1\.jld2") set!(recent_sim; checkpoint=:recent_time_stamp)
        @test iteration(recent_sim) == 1

        # Explicit highest-iteration pickup.
        highest_sim = make_simulation(stop_iteration=3)
        highest_sim.output_writers[:checkpointer] = Checkpointer(highest_sim.model,
                                                                 schedule = IterationInterval(1),
                                                                 prefix = prefix,
                                                                 cleanup = false)
        @test_logs (:info, r"iteration3\.jld2") set!(highest_sim; checkpoint=:highest_iteration)
        @test iteration(highest_sim) == 3

        # pickup=true should default to :recent_time_stamp.
        default_sim = make_simulation(stop_iteration=1)
        default_sim.output_writers[:checkpointer] = Checkpointer(default_sim.model,
                                                                 schedule = IterationInterval(1),
                                                                 prefix = prefix,
                                                                 cleanup = false)
        @test_logs pickup_log run!(default_sim; pickup=true)
        @test iteration(default_sim) == 2
    finally
        rm.(glob("$(prefix)_iteration*.jld2"), force=true)
    end

    return nothing
end

function test_manual_checkpoint_with_checkpointer(arch)
    N = 8
    L = 1
    Δt = 0.1

    function make_model()
        grid = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
        return NonhydrostaticModel(grid)
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, u=1, v=0.5)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, manual checkpoint
    model = make_model()
    set!(model, u=1, v=0.5)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    prefix = "manual_checkpoint_with_checkpointer_$(typeof(arch))"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(10),  # Won't trigger during this test
                                                            prefix = prefix)

    @test_nowarn run!(simulation)
    @test_nowarn checkpoint(simulation)

    expected_filepath = "$(prefix)_iteration5.jld2"
    @test isfile(expected_filepath)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)
    new_simulation.output_writers[:checkpointer] = Checkpointer(new_model,
                                                                schedule = IterationInterval(10),
                                                                prefix = prefix)

    @test_logs pickup_log set!(new_simulation; checkpoint=expected_filepath)
    @test iteration(new_simulation) == 5

    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_manual_checkpoint_without_checkpointer(arch)
    N = 8
    L = 1
    Δt = 0.1

    function make_model()
        grid = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
        return NonhydrostaticModel(grid)
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, u=1, v=0.5)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, manual checkpoint (no Checkpointer configured)
    model = make_model()
    set!(model, u=1, v=0.5)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    @test_nowarn run!(simulation)

    # Manually checkpoint - should use default path
    @test_nowarn checkpoint(simulation)

    # Verify file was created with default naming
    expected_filepath = "checkpoint_iteration5.jld2"
    @test isfile(expected_filepath)

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)

    @test_logs pickup_log set!(new_simulation; checkpoint=expected_filepath)
    @test iteration(new_simulation) == 5

    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm(expected_filepath, force=true)

    return nothing
end

function test_manual_checkpoint_with_filepath(arch)
    N = 8
    L = 1
    Δt = 0.1

    function make_model()
        grid = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
        return NonhydrostaticModel(grid)
    end

    # Reference run: 10 iterations continuously
    ref_model = make_model()
    set!(ref_model, u=1, v=0.5)
    ref_simulation = Simulation(ref_model; Δt=Δt, stop_iteration=10, verbose=false)
    @test_nowarn run!(ref_simulation)

    # Checkpointed run: 5 iterations, manual checkpoint with custom filepath
    model = make_model()
    set!(model, u=1, v=0.5)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    # Add a Checkpointer with a different prefix
    prefix = "should_not_use_this_$(typeof(arch))"
    simulation.output_writers[:checkpointer] = Checkpointer(model,
                                                            schedule = IterationInterval(10),
                                                            prefix = prefix)

    @test_nowarn run!(simulation)

    # Manually checkpoint with explicit filepath
    custom_filepath = "custom_checkpoint_$(typeof(arch)).jld2"
    @test_nowarn checkpoint(simulation, filepath=custom_filepath)

    @test isfile(custom_filepath)
    @test !isfile("$(prefix)_iteration5.jld2")

    # Restore and continue for 5 more iterations
    new_model = make_model()
    new_simulation = Simulation(new_model; Δt=Δt, stop_iteration=10, verbose=false)

    @test_logs pickup_log set!(new_simulation; checkpoint=custom_filepath)
    @test iteration(new_simulation) == 5

    @test_nowarn run!(new_simulation)

    # Compare final states at iteration 10
    test_model_equality(new_model, ref_model)

    rm(custom_filepath, force=true)
    rm.(glob("$(prefix)_iteration*.jld2"), force=true)

    return nothing
end

function test_checkpoint_at_end(arch)
    N = 8
    L = 1
    Δt = 0.1
    expected_filepath = "checkpoint_iteration5.jld2"
    nan_expected_filepath = "checkpoint_iteration1.jld2"

    rm.(glob("checkpoint_iteration*.jld2"), force=true)

    # Test with checkpoint_at_end=false (default) - should NOT create checkpoint
    grid = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
    model = NonhydrostaticModel(grid)
    simulation = Simulation(model; Δt=Δt, stop_iteration=5, verbose=false)

    @test_nowarn run!(simulation)

    @test !isfile(expected_filepath)

    # Test with checkpoint_at_end=true - should create checkpoint
    grid2 = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
    model2 = NonhydrostaticModel(grid2)
    set!(model2, u=1, v=0.5)
    simulation2 = Simulation(model2; Δt=Δt, stop_iteration=5, verbose=false)

    @test_logs default_checkpoint_log(expected_filepath) run!(simulation2, checkpoint_at_end=true)  # Should create checkpoint

    @test isfile(expected_filepath)
    rm(expected_filepath, force=true)

    # Test with checkpoint_at_end=true and NaN-triggered stop - should NOT create checkpoint
    grid3 = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
    model3 = NonhydrostaticModel(grid3)
    simulation3 = Simulation(model3; Δt=Δt, stop_iteration=5, verbose=false)
    model3.velocities.u[1, 1, 1] = NaN

    @test_logs match_mode=:any (:info, r"NaN found in field") (:info, r"Skipping end-of-run checkpoint") begin
        run!(simulation3, checkpoint_at_end=true)
    end
    @test !isfile(nan_expected_filepath)
    rm.(glob("checkpoint_iteration*.jld2"), force=true)

    # Test with checkpoint_at_end=true and non-NaNChecker :nan_checker callback.
    # This exercises nan_detected(::Any) and reset_nan_checker!(::Any).
    grid4 = RectilinearGrid(arch, size=(N, N, N), extent=(L, L, L))
    model4 = NonhydrostaticModel(grid4)
    simulation4 = Simulation(model4; Δt=Δt, stop_iteration=5, verbose=false)
    simulation4.callbacks[:nan_checker] = Callback(_ -> nothing, IterationInterval(1))

    @test_logs default_checkpoint_log(expected_filepath) run!(simulation4, checkpoint_at_end=true)
    @test isfile(expected_filepath)
    rm.(glob("checkpoint_iteration*.jld2"), force=true)

    return nothing
end

"""
Test checkpointing for simulations with NormalFlowBoundaryCondition using the specified scheme.
Uses a make_simulation() function to create identical simulations for testing.
Verifies that:
1. Every element of model.boundary_transport is correctly saved and restored
2. The restored simulation can continue running from the checkpoint
3. Simulation state (iteration, time) is properly restored

# Arguments
- `arch`: Architecture (CPU, GPU, etc.)
- `timestepper`: Time stepping scheme (:QuasiAdamsBashforth2, :RungeKutta3, etc.)
- `scheme`: NormalFlowBoundaryCondition scheme (e.g., PerturbationAdvection(...))
"""
function test_open_boundary_condition_scheme_checkpointing(arch, timestepper, scheme)
    Nx, Ny, Nz = 4, 4, 4
    Δt = 0.5

    function make_simulation(stop_iteration)
        grid = RectilinearGrid(arch, topology=(Open, Bounded, Bounded), size=(Nx, Ny, Nz), extent=(10, 10, 10))
        obc = NormalFlowBoundaryCondition(0.1, scheme=scheme)
        u_bcs = FieldBoundaryConditions(west=obc, east=obc)
        reservoir = ValueBoundaryCondition(1, scheme=Oceananigans.BoundaryConditions.TracerReservoir(inflow_length_scale=1))
        c_bcs = FieldBoundaryConditions(west=reservoir, east=reservoir)
        model = NonhydrostaticModel(grid; timestepper, boundary_conditions=(u=u_bcs, c=c_bcs), tracers=:c)
        set!(model, c=1)
        return Simulation(model; Δt=Δt, stop_iteration=stop_iteration, verbose=false)
    end

    # Run simulation and checkpoint
    simulation = make_simulation(3)

    scheme_name = replace(string(typeof(scheme)), "." => "_")
    prefix = "obc_$(scheme_name)_checkpoint_$(timestepper)_$(typeof(arch))"
    simulation.output_writers[:checkpointer] = Checkpointer(simulation.model, schedule=IterationInterval(3), prefix=prefix)
    @test_nowarn run!(simulation)

    # Store original boundary transport
    original_bt = simulation.model.boundary_transport

    # Restore entire simulation from checkpoint and verify boundary_transport matches exactly
    restored_simulation = make_simulation(6)
    restored_simulation.output_writers[:checkpointer] = Checkpointer(restored_simulation.model,
                                                                     schedule=IterationInterval(3),
                                                                     prefix=prefix)
    @test_logs pickup_log set!(restored_simulation; checkpoint=:latest)

    restored_bt = restored_simulation.model.boundary_transport

    # Test that structure is identical
    @test propertynames(original_bt) == propertynames(restored_bt)

    # Test that every element matches exactly
    for field_name in propertynames(original_bt)
        original_field = getproperty(original_bt, field_name)
        restored_field = getproperty(restored_bt, field_name)
        @test original_field == restored_field
    end

    @test prognostic_state(restored_simulation.model.velocities.u.boundary_conditions) ==
          prognostic_state(simulation.model.velocities.u.boundary_conditions)
    @test prognostic_state(restored_simulation.model.tracers.c.boundary_conditions) ==
          prognostic_state(simulation.model.tracers.c.boundary_conditions)

    # Test that the restored simulation can continue running
    @test_nowarn run!(restored_simulation)

    # Verify simulation state after continuation
    @test restored_simulation.model.clock.iteration == 6
    @test restored_simulation.model.clock.time ≈ 6 * Δt

    # Clean up
    rm.(glob("$(prefix)_iteration*.jld2"), force=true)
    return nothing
end

function part_file_times(filepath)
    if endswith(filepath, ".jld2")
        return jldopen(filepath, "r") do file
            iterations = sort(parse.(Int, keys(file["timeseries/t"])))
            [file["timeseries/t/$iteration"] for iteration in iterations]
        end
    else
        return NCDataset(filepath, "r") do ds
            collect(ds["time"])
        end
    end
end

function test_checkpointing_with_file_splitting(arch, WriterType)
    dir = mktempdir()
    ext = WriterType == JLD2Writer ? ".jld2" : ".nc"

    grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
    model = NonhydrostaticModel(grid, tracers=:c)
    simulation = Simulation(model; Δt=1, stop_time=10, verbose=false)

    simulation.output_writers[:fields] = WriterType(model, model.tracers;
                                                    filename = "split_ckpt",
                                                    dir = dir,
                                                    schedule = IterationInterval(1),
                                                    file_splitting = TimeInterval(3),
                                                    overwrite_files = true)

    simulation.output_writers[:checkpointer] = Checkpointer(model;
                                                              schedule = IterationInterval(5),
                                                              dir = dir,
                                                              prefix = "checkpoint",
                                                              overwrite_files = true,
                                                              cleanup = true)
    run!(simulation)

    w = simulation.output_writers[:fields]
    @test w.part == 4
    @test occursin("_part4$ext", w.filepath)

    # Pickup from checkpoint and continue
    grid2 = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
    model2 = NonhydrostaticModel(grid2, tracers=:c)
    sim2 = Simulation(model2; Δt=1, stop_time=20, verbose=false)

    sim2.output_writers[:fields] = WriterType(model2, model2.tracers;
                                              filename = "split_ckpt",
                                              dir = dir,
                                              schedule = IterationInterval(1),
                                              file_splitting = TimeInterval(3),
                                              overwrite_files = false)

    sim2.output_writers[:checkpointer] = Checkpointer(model2;
                                                        schedule = IterationInterval(5),
                                                        dir = dir,
                                                        prefix = "checkpoint",
                                                        overwrite_files = true,
                                                        cleanup = true)

    if WriterType == JLD2Writer
        # Appending to the existing part must not re-write its metadata
        @test_logs min_level=Logging.Warn run!(sim2, pickup=true)
    else
        run!(sim2, pickup=true)
    end

    w2 = sim2.output_writers[:fields]

    # Writer should have continued from part 4 and split correctly
    @test occursin("_part", w2.filepath)
    @test w2.part > 4

    # Verify all output files have contiguous data
    output_files = filter(f -> startswith(f, "split_ckpt_part") && endswith(f, ext), readdir(dir))
    sort!(output_files, by = f -> parse(Int, match(r"_part(\d+)\.", f)[1]))
    @test length(output_files) > 4

    all_times = Float64[]
    for f in output_files
        append!(all_times, part_file_times(joinpath(dir, f)))
    end

    # Should have times 0 through 20 without gaps (some overlap at 10 is ok)
    unique_times = sort(unique(all_times))
    @test 0 ∈ unique_times
    @test 20 ∈ unique_times

    # The writers create their files when the run starts, by which point pickup has
    # re-pointed them at the latest part, so no empty base file is left behind.
    @test !isfile(joinpath(dir, "split_ckpt$ext"))

    if WriterType == JLD2Writer
        # Test reading back with FieldTimeSeries (InMemory)
        fts = FieldTimeSeries(joinpath(dir, "split_ckpt.jld2"), "c", architecture=arch)
        @test length(fts.times) >= 21
    end

    rm(dir, recursive=true, force=true)
    return nothing
end

function test_checkpointing_with_moved_parts(arch)
    dir = mktempdir()
    archive_dir = mktempdir()

    grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
    model = NonhydrostaticModel(grid, tracers=:c)
    simulation = Simulation(model; Δt=1, stop_time=10, verbose=false)

    simulation.output_writers[:fields] = JLD2Writer(model, model.tracers;
                                                     filename = "moved_test",
                                                     dir = dir,
                                                     schedule = IterationInterval(1),
                                                     file_splitting = TimeInterval(3),
                                                     overwrite_files = true)

    simulation.output_writers[:checkpointer] = Checkpointer(model;
                                                              schedule = IterationInterval(10),
                                                              dir = dir,
                                                              prefix = "checkpoint",
                                                              overwrite_files = true,
                                                              cleanup = true)
    run!(simulation)

    # Move old parts away, keep only the latest
    for f in filter(f -> occursin(r"_part[123]\.", f), readdir(dir))
        mv(joinpath(dir, f), joinpath(archive_dir, f))
    end

    # Only part4 + checkpoint should remain
    @test isfile(joinpath(dir, "moved_test_part4.jld2"))
    @test !isfile(joinpath(dir, "moved_test_part1.jld2"))

    # Pickup and continue
    grid2 = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
    model2 = NonhydrostaticModel(grid2, tracers=:c)
    sim2 = Simulation(model2; Δt=1, stop_time=15, verbose=false)

    sim2.output_writers[:fields] = JLD2Writer(model2, model2.tracers;
                                               filename = "moved_test",
                                               dir = dir,
                                               schedule = IterationInterval(1),
                                               file_splitting = TimeInterval(3),
                                               overwrite_files = false)

    sim2.output_writers[:checkpointer] = Checkpointer(model2;
                                                        schedule = IterationInterval(10),
                                                        dir = dir,
                                                        prefix = "checkpoint",
                                                        overwrite_files = true,
                                                        cleanup = true)

    # Should not error or warn — writer appends to existing part4
    @test_logs min_level=Logging.Warn run!(sim2, pickup=true)

    w2 = sim2.output_writers[:fields]
    @test w2.part > 4

    rm(dir, recursive=true, force=true)
    rm(archive_dir, recursive=true, force=true)
    return nothing
end

for arch in archs
    for model_type in (:nonhydrostatic, :hydrostatic)
        test_minimal_restore(arch, Float64, model_type)
    end

    for asynchronous in (false, true)
        @testset "Checkpointer cleanup [$(typeof(arch)), asynchronous=$asynchronous]" begin
            test_checkpointer_cleanup(arch; asynchronous)
        end
    end

    @testset "Asynchronous checkpoint restart [$(typeof(arch))]" begin
        test_asynchronous_checkpoint_restart(arch)
    end

    for model_type in (:nonhydrostatic, :hydrostatic)
        timesteppers = model_type == :hydrostatic ?
            (:QuasiAdamsBashforth2, :SplitRungeKutta3) :
            (:QuasiAdamsBashforth2, :RungeKutta3)

        for timestepper in timesteppers
            @testset "Thermal bubble checkpointing [$model_type, $timestepper] [$(typeof(arch))]" begin
                test_thermal_bubble_checkpointing(arch, timestepper, model_type)
            end
        end
    end

    test_minimal_restore_shallow_water(arch, Float64)

    for timestepper in (:QuasiAdamsBashforth2, :RungeKutta3)
        @testset "Height perturbation checkpointing shallow water [$(typeof(arch)), $(timestepper)]" begin
            test_height_perturbation_checkpointing_shallow_water(arch, timestepper)
        end
    end

    for timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3)
        free_surface_timestepper = ForwardBackwardScheme()
        fs_ts_name = nameof(typeof(free_surface_timestepper))
        @testset "SplitExplicitFreeSurface checkpointing [$(typeof(arch)), $timestepper, $fs_ts_name]" begin
            test_checkpointing_split_explicit_free_surface(arch, timestepper, free_surface_timestepper)
        end
    end

    for timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3)
        @testset "ZStarCoordinate checkpointing [$(typeof(arch)), $timestepper]" begin
            test_checkpointing_zstar_coordinate(arch, timestepper)
        end
    end

    for timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3)
        @testset "ZStarCoordinate restart with externally updated forcing [$(typeof(arch)), $timestepper]" begin
            test_zstar_restart_with_externally_updated_free_surface_forcing(arch, timestepper)
        end
    end

    @testset "ImplicitFreeSurface checkpointing [$(typeof(arch)), PreconditionedConjugateGradient]" begin
        free_surface = ImplicitFreeSurface(solver_method=:PreconditionedConjugateGradient)
        test_checkpointing_free_surface(arch, free_surface, :QuasiAdamsBashforth2)
    end

    for timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3)
        @testset "ExplicitFreeSurface checkpointing [$(typeof(arch)), $timestepper]" begin
            test_checkpointing_free_surface(arch, ExplicitFreeSurface(), timestepper)
        end
    end

    for timestepper in (:QuasiAdamsBashforth2, :RungeKutta3)
        @testset "Lagrangian particles checkpointing [$(typeof(arch)), $timestepper]" begin
            test_checkpointing_lagrangian_particles(arch, timestepper)
        end
    end

    for boundary_type in (:GridFittedBottom, :PartialCellBottom)
        @testset "ImmersedBoundaryGrid checkpointing [$(typeof(arch)), $boundary_type]" begin
            test_checkpointing_immersed_boundary_grid(arch, boundary_type)
        end
    end

    @testset "LatitudeLongitudeGrid checkpointing [$(typeof(arch))]" begin
        test_checkpointing_latitude_longitude_grid(arch)
    end

    @testset "Float32 checkpointing [$(typeof(arch))]" begin
        test_checkpointing_float32(arch)
    end

    @testset "Auxiliary fields checkpointing [$(typeof(arch))]" begin
        test_checkpointing_auxiliary_fields(arch)
    end

    for Model in (NonhydrostaticModel, HydrostaticFreeSurfaceModel)
        @testset "Stateless auxiliary fields checkpointing [$(nameof(Model))] [$(typeof(arch))]" begin
            test_checkpointing_stateless_auxiliary_fields(arch, Model)
        end
    end

    for Model in (NonhydrostaticModel, HydrostaticFreeSurfaceModel)
        @testset "Biogeochemistry checkpointing [$(nameof(Model))] [$(typeof(arch))]" begin
            test_checkpointing_biogeochemistry(arch, Model)
        end
    end

    for FT in (Float64, Float32)
        @testset "Closure fields checkpointing [$(typeof(arch)), $FT]" begin
            test_checkpointing_closure_fields(arch, FT)
        end

        smagorinsky_closures = [
            (Smagorinsky(FT, coefficient=0.16), "Smagorinsky"),
            (SmagorinskyLilly(FT), "SmagorinskyLilly"),
            (DynamicSmagorinsky(FT, averaging=(1, 2)), "DirectionallyAveragedDynamicSmagorinsky"),
            (DynamicSmagorinsky(FT), "LagrangianAveragedDynamicSmagorinsky"),
        ]

        for timestepper in (:QuasiAdamsBashforth2, :RungeKutta3)
            for (closure, name) in smagorinsky_closures
                @testset "$name closure checkpointing [$(typeof(arch)), $FT, $timestepper]" begin
                    test_checkpointing_smagorinsky_closure(arch, FT, timestepper, closure, name)
                end
            end
        end

        for timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3)
            @testset "RiBasedVerticalDiffusivity closure checkpointing [$(typeof(arch)), $FT, $timestepper]" begin
                test_checkpointing_ri_based_closure(arch, FT, timestepper)
            end

            if timestepper == :SplitRungeKutta3 # currently, CATKE and TKE-ε tests fail with :QuasiAdamsBashforth2
                @testset "CATKE closure checkpointing [$(typeof(arch)), $FT, $timestepper]" begin
                    test_checkpointing_catke_closure(arch, FT, timestepper, CATKEVerticalDiffusivity(FT))
                    test_checkpointing_catke_closure(arch, FT, timestepper, (CATKEVerticalDiffusivity(FT),))
                end

                @testset "CATKE with GradientLimitedMixingLength checkpointing [$(typeof(arch)), $FT, $timestepper]" begin
                    closure = CATKEVerticalDiffusivity(FT; mixing_length = GradientLimitedMixingLength(),
                                                       turbulent_kinetic_energy_equation = FixedSurfaceTKEEquation())
                    test_checkpointing_catke_closure(arch, FT, timestepper, closure)
                end

                @testset "CATKE+another closure checkpointing [$(typeof(arch)), $FT, $timestepper]" begin
                    test_checkpointing_catke_closure(arch, FT, timestepper, (CATKEVerticalDiffusivity(FT), VerticalScalarDiffusivity(FT, κ=1e-5)))
                end

                # TKEDissipationVerticalDiffusivity does not work with Float32 yet: on GPU, building the model corrupts the CUDA context
                if FT == Float64
                    @testset "TKEDissipationVerticalDiffusivity closure checkpointing [$(typeof(arch)), $FT, $timestepper]" begin
                        test_checkpointing_tke_dissipation_closure(arch, FT, timestepper)
                    end
                end
            end
        end
    end

    for timestepper in (:QuasiAdamsBashforth2, :RungeKutta3)
        @testset "Checkpoint continuation [$(typeof(arch)), $timestepper]" begin
            test_checkpoint_continuation_matches_direct(arch, timestepper)
        end
    end

    for schedule_type in (:SpecifiedTimes, :ConsecutiveIterations, :TimeInterval, :WallTimeInterval)
        @testset "Stateful schedule checkpointing [$schedule_type] [$(typeof(arch))]" begin
            test_stateful_schedule_checkpointing(arch, schedule_type)
        end
    end

    @testset "SpecifiedTimes changed between runs [$(typeof(arch))]" begin
        test_changed_specified_times_pickup(arch)
    end

    @testset "Adaptive time step pickup [$(typeof(arch))]" begin
        test_adaptive_time_step_pickup(arch)
    end

    @testset "Fixed time step changed between runs [$(typeof(arch))]" begin
        test_changed_fixed_time_step_pickup(arch)
    end

    @testset "Stateful callback checkpointing [$(typeof(arch))]" begin
        test_stateful_callback_checkpointing(arch)
    end

    for WriterType in (JLD2Writer, NetCDFWriter)
        @testset "WindowedTimeAverage checkpointing [$WriterType] [$(typeof(arch))]" begin
            test_windowed_time_average_checkpointing(arch, WriterType)
        end
    end

    for WriterType in (JLD2Writer, NetCDFWriter),
        schedule in (AveragedTimeInterval(1.0, window=0.5), AveragedSpecifiedTimes([1.0, 2.0], window=0.5))

        @testset "WindowedTimeAverage continuation correctness [$WriterType, $(nameof(typeof(schedule)))] [$(typeof(arch))]" begin
            test_windowed_time_average_continuation_correctness(arch, WriterType, schedule)
        end
    end

    for WriterType in (JLD2Writer, NetCDFWriter)
        @testset "AveragedSpecifiedTimes extended between runs [$WriterType] [$(typeof(arch))]" begin
            test_extended_averaged_specified_times_pickup(arch, WriterType)
        end
    end

    @testset "Changed AveragedTimeInterval checkpointing [$(typeof(arch))]" begin
        test_changed_averaged_time_interval(arch)
    end

    @testset "Inconsistent AveragedTimeInterval checkpointing [$(typeof(arch))]" begin
        test_inconsistent_averaged_time_interval_checkpoint(arch)
    end

    schemes = [
        PerturbationAdvection(inflow_timescale=2, outflow_timescale=1),
        NormalRadiation(),
        Oceananigans.BoundaryConditions.ObliqueRadiation(),
    ]

    for timestepper in (:QuasiAdamsBashforth2, :RungeKutta3), scheme in schemes
        scheme_name = replace(string(typeof(scheme)), "." => "_")
        @testset "NormalFlowBoundaryCondition with $scheme_name checkpointing [$(typeof(arch)), $timestepper]" begin
            test_open_boundary_condition_scheme_checkpointing(arch, timestepper, scheme)
        end
    end

    @testset "Edge cases [$(typeof(arch))]" begin
        test_checkpoint_empty_tracers(arch)
        test_checkpoint_missing_file_warning(arch)
        test_pickup_with_directory_in_prefix(arch)
        test_pickup_mode_selection_and_default(arch)
    end

    @testset "Manual checkpointing [$(typeof(arch))]" begin
        test_manual_checkpoint_with_checkpointer(arch)
        test_manual_checkpoint_without_checkpointer(arch)
        test_manual_checkpoint_with_filepath(arch)
        test_checkpoint_at_end(arch)
    end

    for WriterType in (JLD2Writer, NetCDFWriter)
        @testset "Checkpointing with file splitting [$WriterType, $(typeof(arch))]" begin
            test_checkpointing_with_file_splitting(arch, WriterType)
        end
    end

    @testset "Checkpointing with moved-away part files [$(typeof(arch))]" begin
        test_checkpointing_with_moved_parts(arch)
    end
end
