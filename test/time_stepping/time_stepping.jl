include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Adapt: Adapt
using Dates: Millisecond
using TimesDates: TimeDate
using Oceananigans: TracerTendencyCallsite, UpdateStateCallsite
using Oceananigans.Grids: topological_tuple_length
using Oceananigans.TimeSteppers: Clock, AbstractLagrangianParticles
using Oceananigans.Utils: kernel_time_step
using Oceananigans.Advection: EnergyConserving, EnstrophyConserving
using Oceananigans.TurbulenceClosures: CATKEVerticalDiffusivity
using Oceananigans.TurbulenceClosures.Smagorinskys: LagrangianAveraging, DynamicSmagorinsky, Smagorinsky
using Oceananigans.Models.HydrostaticFreeSurfaceModels: ImplicitFreeSurface

import Oceananigans.TimeSteppers: step_lagrangian_particles!, update_lagrangian_particle_state!

function time_stepping_works_with_flat_dimensions(arch, topology)
    size = Tuple(1 for i = 1:topological_tuple_length(topology...))
    extent = Tuple(1 for i = 1:topological_tuple_length(topology...))
    grid = RectilinearGrid(arch; size, extent, topology)
    model = NonhydrostaticModel(grid)
    time_step!(model, 1)
    return true # Test that no errors/crashes happen when time stepping.
end

# `LagrangianParticles` dynamics receive the same Δt that kernels do
mutable struct ΔtTypeRecorder
    Δt_type :: Any
end

(recorder::ΔtTypeRecorder)(particles, model, Δt) = (recorder.Δt_type = typeof(Δt); nothing)

η_cosine_forcing(i, j, k, grid, clock, model_fields) = cos(2π * clock.time / 20)

# z-star reads the same forcing for the grid motion, so a constant tracer stays constant only if the solve and the grid agree
function η_forcing_constancy_drift(arch, timestepper)
    grid  = RectilinearGrid(arch; size=(4, 4, 4), x=(0, 1000), y=(0, 1000), z=MutableVerticalDiscretization((-100, 0)),
                            topology=(Periodic, Periodic, Bounded))
    model = HydrostaticFreeSurfaceModel(grid; timestepper, buoyancy=nothing, tracers=:c, vertical_coordinate=ZStarCoordinate(),
                                        free_surface=SplitExplicitFreeSurface(grid; substeps=20),
                                        forcing=(; η=Forcing(η_cosine_forcing; discrete_form=true)))
    set!(model, c=1)
    for _ in 1:40
        time_step!(model, 0.5)
    end
    return maximum(abs, Array(interior(model.tracers.c)) .- 1)
end

# η(T) = (20 / 2π) sin(2π T / 20) for a uniform forcing: no pressure gradient, so only the time quadrature matters
function η_forcing_error(arch, timestepper, Δt; stop_time = 5)
    grid  = RectilinearGrid(arch; size=(4, 4, 1), x=(0, 1000), y=(0, 1000), z=(-100, 0), topology=(Periodic, Periodic, Bounded))
    model = HydrostaticFreeSurfaceModel(grid; timestepper, buoyancy=nothing, tracers=(),
                                        free_surface=SplitExplicitFreeSurface(grid; substeps=20),
                                        forcing=(; η=Forcing(η_cosine_forcing; discrete_form=true)))
    for _ in 1:round(Int, stop_time / Δt)
        time_step!(model, Δt)
    end
    η = first(Array(interior(model.free_surface.displacement)))
    return abs(η - 20 / 2π * sin(2π * stop_time / 20))
end

# Particles that advance their own state by `clock.last_stage_Δt` in `update_lagrangian_particle_state!`
mutable struct ElapsedTimeParticles <: AbstractLagrangianParticles
    elapsed_time :: Float64
end

step_lagrangian_particles!(::ElapsedTimeParticles, model, Δt) = nothing

function update_lagrangian_particle_state!(particles::ElapsedTimeParticles, model)
    particles.elapsed_time += model.clock.last_stage_Δt
    return nothing
end

# ∂c/∂t = -c + t with c(0) = 0 has the exact solution c(t) = t - 1 + exp(-t).
# The right-hand side is affine in (t, c), so an N-stage SplitRungeKutta scheme is
# N-th order accurate on it provided every stage evaluates the forcing at its stage
# time tⁿ + Δt/βᵐ. If the stages see tⁿ instead, the scheme degrades to first order.
function time_dependent_forcing_error(arch, FT, timestepper, Δt; stop_time=2)
    grid = RectilinearGrid(arch, FT; size=(1, 1, 1), x=(0, 1), y=(0, 1), z=(0, 1))

    forcing = Forcing((i, j, k, grid, clock, fields) -> -fields.c[i, j, k] + clock.time, discrete_form=true)

    model = HydrostaticFreeSurfaceModel(grid; timestepper, tracers=:c, forcing=(; c=forcing),
                                        velocities=PrescribedVelocityFields())

    for _ in 1:round(Int, stop_time / Δt)
        time_step!(model, Δt)
    end

    t = model.clock.time
    c_model = first(Array(interior(model.tracers.c)))
    c_solution = (t - 1 + exp(-t))

    return abs(c_model - c_solution)
end

function euler_time_stepping_doesnt_propagate_NaNs(arch)
    grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 2, 3))
    model = HydrostaticFreeSurfaceModel(grid; timestepper=:QuasiAdamsBashforth2, buoyancy=BuoyancyTracer(), tracers=:b)

    @allowscalar model.timestepper.G⁻.u[1, 1, 1] = NaN
    time_step!(model, 1, euler=true)
    u111 = @allowscalar model.velocities.u[1, 1, 1]

    return !isnan(u111)
end

function time_stepping_works_with_coriolis(arch, FT, Coriolis)
    grid = RectilinearGrid(arch, FT, size=(1, 1, 1), extent=(1, 2, 3))
    coriolis = Coriolis(FT, latitude=45)
    model = NonhydrostaticModel(grid; coriolis)
    time_step!(model, 1)
    return true # Test that no errors/crashes happen when time stepping.
end

function time_step_nonhydrostatic_model_works(grid; coriolis = nothing)
    model = NonhydrostaticModel(grid; coriolis)
    simulation = Simulation(model; Δt=1.0, stop_iteration=1, verbose=false)
    run!(simulation)
    return model.clock.iteration == 1
end

function time_step_nonhydrostatic_model_with_implicit_free_surface_works(arch, FT)
    grid = RectilinearGrid(arch, FT; topology=(Bounded, Bounded, Bounded),
                           size=(8, 8, 4), x=(-1, 1), y=(-1, 1), z=(-1, 0))

    model = NonhydrostaticModel(grid;
                                free_surface=ImplicitFreeSurface(),
                                closure=ScalarDiffusivity(ν=4e-2, κ=4e-2),
                                buoyancy=SeawaterBuoyancy(),
                                tracers=(:T, :S))

    time_step!(model, 0.1)
    return true
end

function time_stepping_works_with_closure(arch, FT, Closure; Model=NonhydrostaticModel, buoyancy=BuoyancyForce(SeawaterBuoyancy(FT)))
    # Use halos of size 3 to be conservative
    grid = RectilinearGrid(arch, FT; size=(3, 3, 3), halo=(3, 3, 3), extent=(1, 2, 3))
    closure = Closure === IsopycnalSkewSymmetricDiffusivity ? Closure(FT, κ_skew=1, κ_symmetric=1) : Closure(FT)
    model = Model(grid; closure, tracers=(:T, :S), buoyancy)

    time_step!(model, 1)

    return true  # Test that no errors/crashes happen when time stepping.
end

function time_stepping_works_with_advection_scheme(arch, advection)
    # Use halo=(3, 3, 3) to accomodate WENO-5 advection scheme
    grid = RectilinearGrid(arch, size=(3, 3, 3), halo=(3, 3, 3), extent=(1, 2, 3))
    model = NonhydrostaticModel(grid; advection)
    time_step!(model, 1)
    return true  # Test that no errors/crashes happen when time stepping.
end

function time_stepping_works_with_stokes_drift(arch, stokes_drift)
    # Use halo=(3, 3, 3) to accomodate WENO-5 advection scheme
    grid = RectilinearGrid(arch, size=(3, 3, 3), halo=(3, 3, 3), extent=(1, 2, 3))
    model = NonhydrostaticModel(grid;
                                 stokes_drift,
                                 advection=nothing)
    time_step!(model, 1)
    return true  # Test that no errors/crashes happen when time stepping.
end

function time_stepping_works_with_nothing_closure(arch, FT)
    grid = RectilinearGrid(arch, FT; size=(1, 1, 1), extent=(1, 2, 3))
    model = NonhydrostaticModel(grid; closure=nothing)
    time_step!(model, 1)
    return true  # Test that no errors/crashes happen when time stepping.
end

function time_stepping_works_with_nonlinear_eos(arch, FT, EOS)
    grid = RectilinearGrid(arch, FT; size=(1, 1, 1), extent=(1, 2, 3))

    eos = EOS()
    b = SeawaterBuoyancy(equation_of_state=eos)
    model = NonhydrostaticModel(grid; buoyancy=b, tracers=(:T, :S))
    time_step!(model, 1)

    return true  # Test that no errors/crashes happen when time stepping.
end

@inline add_ones(args...) = 1

function run_first_AB2_time_step_tests(arch, FT)

    # Weird grid size to catch https://github.com/CliMA/Oceananigans.jl/issues/780
    grid = RectilinearGrid(arch, FT, size=(13, 17, 19), extent=(1, 2, 3))

    model = NonhydrostaticModel(grid;
                                timestepper = :QuasiAdamsBashforth2,
                                forcing = (; T=add_ones),
                                buoyancy = SeawaterBuoyancy(),
                                tracers = (:T, :S))

    # Test that T = 1 after 1 time step and that AB2 actually reduced to forward Euler.
    Δt = 1
    time_step!(model, Δt, euler=true)
    @test all(interior(model.velocities.u) .≈ 0)
    @test all(interior(model.velocities.v) .≈ 0)
    @test all(interior(model.velocities.w) .≈ 0)
    @test all(interior(model.tracers.T)    .≈ 1)
    @test all(interior(model.tracers.S)    .≈ 0)

    return nothing
end

"""
    This tests to make sure that the velocity field remains incompressible (or divergence-free) as the model is time
    stepped. It just initializes a cube shaped hot bubble perturbation in the center of the 3D domain to induce a
    velocity field.
"""
function incompressible_in_time(grid, Nt, timestepper)
    model = NonhydrostaticModel(grid; timestepper=timestepper,
                                buoyancy=SeawaterBuoyancy(), tracers=(:T, :S))
    grid = model.grid
    u, v, w = model.velocities

    div_U = CenterField(grid)

    # Just add a temperature perturbation in the middle half of the domain so we get some velocity field.
    Nx, Ny, Nz = size(grid)
    bubble = (Nx÷4:3Nx÷4, Ny÷4:3Ny÷4, Nz÷4:3Nz÷4)
    @allowscalar interior(model.tracers.T)[bubble...] .+= 0.01

    update_state!(model)
    for n in 1:Nt
        time_step!(model, 0.05)
    end

    arch = architecture(grid)
    launch!(arch, grid, :xyz, divergence!, grid, u.data, v.data, w.data, div_U.data)

    max_abs_div = @allowscalar maximum(abs, interior(div_U))

    # We are comparing with 0 so we use absolute tolerances. They are a bit larger than eps(Float64) and eps(Float32)
    # because we are summing over the absolute value of many machine epsilons. A better atol value may be
    # Nx*Ny*Nz*eps(eltype(grid)) but it's much higher than the observed max_abs_div, so out of a general abundance of caution
    # we manually insert a smaller tolerance than we might need for this test.
    @test isapprox(max_abs_div, 0, atol=5e-8)

    return nothing
end

"""
    tracer_conserved_in_channel(arch, FT, Nt)

Create a super-coarse eddying channel model with walls in the y and test that
temperature is conserved after `Nt` time steps.
"""
function tracer_conserved_in_channel(arch, FT, Nt)
    Nx, Ny, Nz = 16, 32, 16
    Lx, Ly, Lz = 160e3, 320e3, 1024

    α = (Lz/Nz)/(Lx/Nx) # Grid cell aspect ratio.
    νh, κh = 20.0, 20.0
    νz, κz = α*νh, α*κh

    topology = (Periodic, Bounded, Bounded)
    grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(Lx, Ly, Lz))
    model = NonhydrostaticModel(grid;
                                closure = (HorizontalScalarDiffusivity(ν=νh, κ=κh),
                                           VerticalScalarDiffusivity(ν=νz, κ=κz)),
                                buoyancy=SeawaterBuoyancy(), tracers=(:T, :S))

    Ty = 1e-4  # Meridional temperature gradient [K/m].
    Tz = 5e-3  # Vertical temperature gradient [K/m].

    # Initial temperature field [°C].
    T₀(x, y, z) = 10 + Ty*y + Tz*z + 0.0001*rand()
    set!(model, T=T₀)

    Tavg0 = @allowscalar mean(interior(model.tracers.T))

    update_state!(model)
    for n in 1:Nt
        time_step!(model, 600)
    end

    Tavg = @allowscalar mean(interior(model.tracers.T))
    @test isapprox(Tavg, Tavg0, atol=Nx*Ny*Nz*eps(FT))

    return nothing
end

function time_stepping_with_background_fields(arch)

    grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 1, 1))

    background_u(x, y, z, t) = π
    background_v(x, y, z, t) = sin(x) * cos(y) * exp(t)

    background_w_func(x, y, z, t, p) = p.α * x + p.β * exp(z / p.λ)
    background_w = BackgroundField(background_w_func, parameters=(α=1.2, β=0.2, λ=43))

    background_T(x, y, z, t) = background_u(x, y, z, t)

    background_S_func(x, y, z, t, α) = α * y
    background_S = BackgroundField(background_S_func, parameters=1.2)

    background_R = BackgroundField(1)

    background_fields = (u = background_u,
                         v = background_v,
                         w = background_w,
                         T = background_T,
                         S = background_S,
                         R = background_R)

    model = NonhydrostaticModel(grid; background_fields,
                                buoyancy = SeawaterBuoyancy(),
                                tracers=(:T, :S, :R))

    time_step!(model, 1)

    return location(model.background_fields.velocities.u) === (Face, Center, Center) &&
           location(model.background_fields.velocities.v) === (Center, Face, Center) &&
           location(model.background_fields.velocities.w) === (Center, Center, Face) &&
           location(model.background_fields.tracers.T) === (Center, Center, Center) &&
           location(model.background_fields.tracers.S) === (Center, Center, Center) &&
           location(model.background_fields.tracers.R) === (Nothing, Nothing, Nothing)
end

Planes = (FPlane, ConstantCartesianCoriolis, BetaPlane, NonTraditionalBetaPlane)

BuoyancyModifiedAnisotropicMinimumDissipation(FT=Float64) =
    @test_logs (:warn, "AnisotropicMinimumDissipation with buoyancy modification is unvalidated.") AnisotropicMinimumDissipation(FT, Cb=1.0)

ConstantSmagorinsky(FT=Float64) = Smagorinsky(FT, coefficient=0.16)
DirectionallyAveragedDynamicSmagorinsky(FT=Float64) =
    Smagorinsky(FT, coefficient=DynamicCoefficient(averaging=(1, 2)))
LagrangianAveragedDynamicSmagorinsky(FT=Float64) =
    Smagorinsky(FT, coefficient=DynamicCoefficient(averaging=LagrangianAveraging()))

Closures = (ScalarDiffusivity,
            ScalarBiharmonicDiffusivity,
            TwoDimensionalLeith,
            IsopycnalSkewSymmetricDiffusivity,
            ConstantSmagorinsky,
            SmagorinskyLilly,
            DirectionallyAveragedDynamicSmagorinsky,
            LagrangianAveragedDynamicSmagorinsky,
            AnisotropicMinimumDissipation,
            BuoyancyModifiedAnisotropicMinimumDissipation,
            CATKEVerticalDiffusivity)

advection_schemes = (nothing,
                     UpwindBiased(order=1),
                     Centered(order=2),
                     UpwindBiased(order=3),
                     Centered(order=4),
                     UpwindBiased(order=5),
                     WENO())

@inline ∂t_uˢ_uniform(z, t, h) = exp(z / h) * cos(t)
@inline ∂t_vˢ_uniform(z, t, h) = exp(z / h) * cos(t)
@inline ∂z_uˢ_uniform(z, t, h) = exp(z / h) / h * sin(t)
@inline ∂z_vˢ_uniform(z, t, h) = exp(z / h) / h * sin(t)

parameterized_uniform_stokes_drift = UniformStokesDrift(∂t_uˢ = ∂t_uˢ_uniform,
                                                        ∂t_vˢ = ∂t_vˢ_uniform,
                                                        ∂z_uˢ = ∂z_uˢ_uniform,
                                                        ∂z_vˢ = ∂z_vˢ_uniform,
                                                        parameters = 20)

@inline ∂t_uˢ(x, y, z, t, h) = exp(z / h) * cos(t)
@inline ∂t_vˢ(x, y, z, t, h) = exp(z / h) * cos(t)
@inline ∂t_wˢ(x, y, z, t, h) = 0
@inline ∂x_vˢ(x, y, z, t, h) = 0
@inline ∂x_wˢ(x, y, z, t, h) = 0
@inline ∂y_uˢ(x, y, z, t, h) = 0
@inline ∂y_wˢ(x, y, z, t, h) = 0
@inline ∂z_uˢ(x, y, z, t, h) = exp(z / h) / h * sin(t)
@inline ∂z_vˢ(x, y, z, t, h) = exp(z / h) / h * sin(t)

parameterized_stokes_drift = StokesDrift(∂t_uˢ = ∂t_uˢ,
                                         ∂t_vˢ = ∂t_vˢ,
                                         ∂t_wˢ = ∂t_wˢ,
                                         ∂x_vˢ = ∂x_vˢ,
                                         ∂x_wˢ = ∂x_wˢ,
                                         ∂y_uˢ = ∂y_uˢ,
                                         ∂y_wˢ = ∂y_wˢ,
                                         ∂z_uˢ = ∂z_uˢ,
                                         ∂z_vˢ = ∂z_vˢ,
                                         parameters = 20)

stokes_drifts = (UniformStokesDrift(),
                 StokesDrift(),
                 parameterized_uniform_stokes_drift,
                 parameterized_stokes_drift)

timesteppers = (:QuasiAdamsBashforth2, :RungeKutta3)

#####
##### A minimal model that is stepped by SSPRungeKutta3TimeStepper through its extension interface
#####

using Oceananigans: AbstractModel
using Oceananigans.TimeSteppers: SSPRungeKutta3TimeStepper

import Oceananigans: prognostic_fields, fields
import Oceananigans.TimeSteppers: ssp_substep!, cache_current_fields!, update_state!,
                                  update_stage_state!, finalize_time_step!

# ∂c/∂t = -λ c, with every stage and every step recorded
mutable struct DecayModel{TS, A, G, K, C, F} <: AbstractModel{TS, A}
    architecture :: A
    grid :: G
    clock :: K
    timestepper :: TS
    c :: C
    λ :: F
    stages :: Vector{Int}
    finished_iterations :: Vector{Int}
end

function DecayModel(grid; λ = 1, rounding = nothing)
    c = CenterField(grid)
    timestepper = SSPRungeKutta3TimeStepper(grid, (; c); rounding)
    clock = Clock{eltype(grid)}(time = 0)
    return DecayModel(grid.architecture, grid, clock, timestepper, c, convert(eltype(grid), λ), Int[], Int[])
end

prognostic_fields(model::DecayModel) = (; c = model.c)
fields(model::DecayModel) = prognostic_fields(model)
update_state!(model::DecayModel, callbacks = []; kw...) = nothing
cache_current_fields!(model::DecayModel) = parent(model.timestepper.Ψ⁻.c) .= parent(model.c)

function ssp_substep!(model::DecayModel, Δt, a, b, callbacks)
    c⁻ = interior(model.timestepper.Ψ⁻.c)
    c = interior(model.c)
    c .= a .* c⁻ .+ b .* (c .- Δt .* model.λ .* c)
    return nothing
end

function update_stage_state!(model::DecayModel, callbacks)
    push!(model.stages, model.clock.stage)
    return nothing
end

function finalize_time_step!(model::DecayModel, Δt, callbacks)
    push!(model.finished_iterations, model.clock.iteration)
    return nothing
end

function decay_error(Δt; T = 1)
    grid = RectilinearGrid(CPU(), size = (1, 1, 1), extent = (1, 1, 1))
    model = DecayModel(grid)
    set!(model.c, 1)
    Nt = round(Int, T / Δt)
    for _ in 1:Nt
        time_step!(model, Δt)
    end
    return abs(model.c[1, 1, 1] - exp(-T))
end

@testset "Time stepping" begin
    @testset "Clock equality and isapprox" begin
        clock1 = Clock(time=1.0, last_Δt=1.0, last_stage_Δt=1.0, iteration=1, stage=1)
        clock2 = Clock(time=1.0, last_Δt=1.0, last_stage_Δt=1.0, iteration=1, stage=1)
        @test clock1 == clock2
        @test clock1 ≈ clock2

        # Different iteration => not equal and not approx
        clock3 = Clock(time=1.0, last_Δt=1.0, last_stage_Δt=1.0, iteration=2, stage=1)
        @test clock1 != clock3
        @test !(clock1 ≈ clock3)

        # Different stage => not equal and not approx
        clock4 = Clock(time=1.0, last_Δt=1.0, last_stage_Δt=1.0, iteration=1, stage=2)
        @test clock1 != clock4
        @test !(clock1 ≈ clock4)

        # Slightly perturbed time => not equal but approx
        clock5 = Clock(time=1.0 + 1e-15, last_Δt=1.0, last_stage_Δt=1.0, iteration=1, stage=1)
        @test clock1 != clock5
        @test clock1 ≈ clock5

        # Slightly perturbed last_Δt => not equal but approx
        clock6 = Clock(time=1.0, last_Δt=1.0 + 1e-15, last_stage_Δt=1.0, iteration=1, stage=1)
        @test clock1 != clock6
        @test clock1 ≈ clock6

        # Significantly different time => not approx
        clock7 = Clock(time=2.0, last_Δt=1.0, last_stage_Δt=1.0, iteration=1, stage=1)
        @test !(clock1 ≈ clock7)
    end

    @testset "zero(clock) starts at time zero with the time types of clock" begin
        clock = Clock{Float64}(time=3.5, last_Δt=1.0, iteration=4, stage=2, kernel_time_type=Float32)
        @test zero(clock) == Clock{Float64}(time=0)
        @test Oceananigans.TimeSteppers.kernel_time_type(zero(clock)) == Float32
    end

    @testset "Clock(grid) accumulates in Float64 and adapts to grid eltype" begin
        for arch in archs, FT in float_types
            grid = RectilinearGrid(arch, FT; size=(1, 1, 1), extent=(1, 1, 1))
            clock = Clock(grid)

            @test eltype(grid) == FT
            @test clock isa Clock{Float64}
            @test Oceananigans.TimeSteppers.kernel_time_type(clock) == FT

            kernel_clock = Adapt.adapt(nothing, clock)
            @test kernel_clock.time isa FT
            @test propertynames(kernel_clock) == (:time, :last_Δt, :last_stage_Δt, :iteration, :stage)
        end

        explicit_clock = Clock(time=0.0f0)
        @test explicit_clock isa Clock{Float32}
        @test Oceananigans.TimeSteppers.kernel_time_type(explicit_clock) == Float32
    end

    @testset "kernel_time_step demotes Δt to the grid eltype" begin
        for arch in archs, FT in float_types
            grid = RectilinearGrid(arch, FT; size=(1, 1, 1), extent=(1, 1, 1))

            @test kernel_time_step(arch, grid, 60.0) isa FT
            @test kernel_time_step(arch, grid, 60.0f0) isa FT
            @test kernel_time_step(arch, grid, 60) isa FT
        end
    end

    # https://github.com/CliMA/Oceananigans.jl/issues/5939
    @testset "time_step! demotes Δt to the kernel time type" begin
        for arch in archs, FT in float_types
            grid = RectilinearGrid(arch, FT; size=(2, 2, 2), extent=(1, 1, 1))

            x = on_architecture(arch, FT[0.5])
            y = on_architecture(arch, FT[0.5])
            z = on_architecture(arch, FT[-0.5])

            for timestepper in (:QuasiAdamsBashforth2, :RungeKutta3)
                recorder = ΔtTypeRecorder(nothing)
                particles = LagrangianParticles(; x, y, z, dynamics=recorder)
                model = NonhydrostaticModel(grid; particles, timestepper)

                time_step!(model, 1.0) # Float64, as `aligned_time_step` may return
                @test recorder.Δt_type === FT
            end

            for timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3)
                recorder = ΔtTypeRecorder(nothing)
                particles = LagrangianParticles(; x, y, z, dynamics=recorder)
                model = HydrostaticFreeSurfaceModel(grid; particles, timestepper)

                time_step!(model, 1.0)
                @test recorder.Δt_type === FT
            end
        end
    end

    @testset "Clock with integer time adapts to a kernel argument" begin
        # The default `last_Δt = Inf` cannot be represented by the integer time type.
        clock = Clock(time=1)
        @test clock.last_Δt === Inf

        kernel_clock = @inferred Adapt.adapt(nothing, clock)
        @test kernel_clock.time === 1
        @test kernel_clock.last_Δt === Inf
        @test kernel_clock.last_stage_Δt === Inf

        integer_clock = Clock{Int}(time=0)
        @test integer_clock.last_Δt === Inf
        @test Adapt.adapt(nothing, integer_clock).last_Δt === Inf
    end

    @testset "Clock last_Δt tracks the most recent time step" begin
        for arch in archs
            grid = RectilinearGrid(arch, size=(2, 2, 2), extent=(1, 1, 1))

            for timestepper in (:QuasiAdamsBashforth2, :RungeKutta3)
                model = NonhydrostaticModel(grid; timestepper)
                time_step!(model, 1)
                @test model.clock.last_Δt == 1
                time_step!(model, 2)
                @test model.clock.last_Δt == 2
            end

            for timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta2, :SplitRungeKutta3, :SplitRungeKutta4, :SplitRungeKutta5)
                model = HydrostaticFreeSurfaceModel(grid; timestepper)
                time_step!(model, 1)
                @test model.clock.last_Δt == 1
                time_step!(model, 2)
                @test model.clock.last_Δt == 2
            end
        end
    end

    @testset "Lagrangian particle state advances with the clock" begin
        for arch in archs
            grid = RectilinearGrid(arch, size=(2, 2, 2), extent=(1, 1, 1))

            for timestepper in (:QuasiAdamsBashforth2, :RungeKutta3)
                model = NonhydrostaticModel(grid; timestepper, particles=ElapsedTimeParticles(0))
                time_step!(model, 1)
                time_step!(model, 2)
                @test model.particles.elapsed_time ≈ model.clock.time
            end

            for timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta2, :SplitRungeKutta3, :SplitRungeKutta4, :SplitRungeKutta5)
                model = HydrostaticFreeSurfaceModel(grid; timestepper, particles=ElapsedTimeParticles(0))
                time_step!(model, 1)
                time_step!(model, 2)
                @test model.particles.elapsed_time ≈ model.clock.time
            end
        end
    end

    @testset "SSPRungeKutta3 integrates the η forcing with the stage quadrature [$arch]" for arch in archs
        errors = [η_forcing_error(arch, :SSPRungeKutta3, Δt) for Δt in (0.2, 0.1, 0.05)]
        @test all(log2(errors[i] / errors[i+1]) > 3 for i in 1:length(errors)-1)
        @test η_forcing_constancy_drift(arch, :SSPRungeKutta3) < 1e-10
    end

    @testset "Multi-stage time steppers execute TracerTendencyCallsite callbacks at every stage [$arch, $timestepper]" for
        arch in archs, timestepper in (:SplitRungeKutta3, :SSPRungeKutta3)

        grid = RectilinearGrid(arch; size=(4, 4, 4), extent=(1, 1, 1), topology=(Periodic, Periodic, Bounded))
        model = HydrostaticFreeSurfaceModel(grid; timestepper, tracers=:c, buoyancy=nothing,
                                            free_surface=SplitExplicitFreeSurface(grid; substeps=4))
        simulation = Simulation(model; Δt=1e-3, stop_iteration=2, verbose=false)
        executions = Ref(0)
        add_callback!(simulation, sim -> (executions[] += 1; nothing), IterationInterval(1); callsite=TracerTendencyCallsite())
        run!(simulation)
        @test executions[] == 6
    end

    @testset "CATKE steps with multi-stage time steppers [$arch, $timestepper]" for
        arch in archs, timestepper in (:SplitRungeKutta3, :SSPRungeKutta3)

        grid = RectilinearGrid(arch; size=(4, 4, 8), extent=(1000, 1000, 100), topology=(Periodic, Periodic, Bounded))
        model = HydrostaticFreeSurfaceModel(grid; timestepper, tracers=:b, buoyancy=BuoyancyTracer(),
                                            closure=CATKEVerticalDiffusivity(),
                                            free_surface=SplitExplicitFreeSurface(grid; substeps=4))
        set!(model, b=(x, y, z) -> 1e-5 * z, e=1e-5)
        time_step!(model, 10)
        @test all(isfinite, Array(interior(model.tracers.e)))
    end

    @testset "SplitRungeKutta stages evaluate time-dependent forcing at the stage time" begin
        split_runge_kutta_timesteppers = (:SplitRungeKutta2, :SplitRungeKutta3, :SplitRungeKutta4, :SplitRungeKutta5)

        for arch in archs, FT in float_types
            grid = RectilinearGrid(arch, FT; size=(1, 1, 1), x=(0, 1), y=(0, 1), z=(0, 1))

            # ∂c/∂t = t is integrated exactly by every SplitRungeKutta scheme (the last stage is
            # a midpoint rule) provided the stages see the stage times: c(t) = t² / 2.
            # If every stage sees tⁿ instead, c(t) = t (t - Δt) / 2.
            forcing = Forcing((x, y, z, t) -> t)

            for timestepper in (split_runge_kutta_timesteppers..., :SSPRungeKutta3)
                model = HydrostaticFreeSurfaceModel(grid; timestepper, tracers=:c, forcing=(; c=forcing),
                                                    velocities=PrescribedVelocityFields())
                for n in 1:3
                    time_step!(model, 0.1)
                    t = model.clock.time
                    c = first(Array(interior(model.tracers.c)))
                    @test c ≈ FT(t^2 / 2)
                end
            end

            # ∂c/∂t = -c + t is affine in (t, c), so an N-stage scheme converges at N-th order
            # only if every stage is evaluated at its stage time (and at first order otherwise).
            # Float32 round-off (~1e-7) requires coarse steps to resolve the 4th- and 5th-order errors.
            Δts = FT == Float32 ? (1.0, 0.5, 0.25) : (0.2, 0.1, 0.05)

            for (timestepper, order) in zip((split_runge_kutta_timesteppers..., :SSPRungeKutta3), (2, 3, 4, 5, 3))
                errors = [time_dependent_forcing_error(arch, FT, timestepper, Δt) for Δt in Δts]
                observed_orders = [log2(errors[i] / errors[i+1]) for i in 1:length(Δts)-1]
                @test all(observed_orders .> order - 0.3)
            end

            # Record the clock after every `update_state!`: once at initialization and once per stage,
            # when it should read the stage time tⁿ + Δt / βᵐ, for numeric and calendar clocks.
            Δt = 0.12 # so that every stage time is a whole number of milliseconds

            for timestepper in split_runge_kutta_timesteppers
                for (t⁰, tⁿ⁺¹) in ((0.0, Δt), (DateTime(2020), DateTime(2020) + Millisecond(120)))
                    clock_times = []
                    record_clock = Callback(model -> push!(clock_times, model.clock.time), callsite=UpdateStateCallsite())

                    clock = Clock(time=t⁰)
                    model = HydrostaticFreeSurfaceModel(grid; clock, timestepper, tracers=:c,
                                                        velocities=PrescribedVelocityFields())
                    time_step!(model, Δt; callbacks=[record_clock])

                    β = model.timestepper.β
                    Δτs = [Δt / β[m] for m in 1:length(β)-1]
                    expected_clock_times = if t⁰ isa DateTime
                        [t⁰; [t⁰ + Millisecond(round(Int, 1000Δτ)) for Δτ in Δτs]; tⁿ⁺¹]
                    else
                        [t⁰; [t⁰ + Δτ for Δτ in Δτs]; tⁿ⁺¹]
                    end

                    @test clock_times == expected_clock_times
                    @test model.clock.time == tⁿ⁺¹
                end
            end
        end
    end

    FT₀ = Oceananigans.defaults.FloatType
    for arch in archs, FT in float_types
        Oceananigans.defaults.FloatType = FT
        try
            @testset "Time stepping with DateTimes [$(summary(arch)), $FT]" begin
                grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 1, 1))
                @test eltype(grid) == FT

                clock = Clock(time=DateTime(2020))
                model = NonhydrostaticModel(grid; clock)

                time_step!(model, 7.883)
                @test model.clock.time == DateTime("2020-01-01T00:00:07.883")

                clock = Clock(; time=TimeDate(2020))
                model = NonhydrostaticModel(grid; clock)
                time_step!(model, 123e-9)  # 123 nanoseconds
                @test model.clock.time == TimeDate("2020-01-01T00:00:00.000000123")

                # Test HydrostaticFreeSurfaceModel
                for closure in (nothing, CATKEVerticalDiffusivity(FT), TKEDissipationVerticalDiffusivity(FT)),
                    timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3)

                    if closure isa TKEDissipationVerticalDiffusivity && (FT == Float32 || timestepper == :SplitRungeKutta3)
                        # skip --- TKEDissipationVerticalDiffusivity may not work with Float32 yet
                        # and only supports :QuasiAdamsBashforth2
                    else
                        @testset "HydrostaticFreeSurfaceModel [$(nameof(typeof(closure))), $timestepper]" begin
                            tracers = (:b, :c)
                            clock = Clock(; time=DateTime(2020, 1, 1))
                            grid = RectilinearGrid(arch; size=(2, 2, 2), extent=(1, 1, 1))
                            @test eltype(grid) == FT

                            model = HydrostaticFreeSurfaceModel(grid; clock, closure, tracers, timestepper, buoyancy = BuoyancyTracer())
                            time_step!(model, 1)
                            @test model.clock.time == DateTime("2020-01-01T00:00:01")
                        end
                    end
                end
            end
        finally
            Oceananigans.defaults.FloatType = FT₀
        end
    end

    @testset "Flat dimensions" begin
        topologies = ((Flat, Periodic, Periodic),
                      (Periodic, Flat, Periodic),
                      (Periodic, Periodic, Flat),
                      (Flat, Flat, Bounded))

        @testset "[$(summary(arch)), $(join(nameof.(topology), ", "))]" for arch in archs, topology in topologies
            @test time_stepping_works_with_flat_dimensions(arch, topology)
        end
    end

    @testset "Coriolis" begin
        @testset "[$(summary(arch)), $FT, $(nameof(Coriolis))]" for arch in archs, FT in [Float64], Coriolis in Planes
            @test time_stepping_works_with_coriolis(arch, FT, Coriolis)
        end
    end

    @testset "SphericalCoriolis with NonhydrostaticFormulation" begin
        for arch in archs, FT in [Float64]
            H = 7
            halo = (7, 7, 7)
            precompute_metrics = true
            lat_lon_sector_grid = LatitudeLongitudeGrid(arch, FT; size=(H, H, H), longitude=(0, 60), latitude=(15, 75), z=(-1, 0), precompute_metrics, halo)
            lat_lon_strip_grid  = LatitudeLongitudeGrid(arch, FT; size=(H, H, H), longitude=(-180, 180), latitude=(15, 75), z=(-1, 0), precompute_metrics, halo)

            for coriolis in (nothing,
                             SphericalCoriolis(FT, scheme=EnergyConserving()),
                             SphericalCoriolis(FT, scheme=EnstrophyConserving()))

                @testset "Time-stepping NonhydrostaticModels [$(summary(arch)), $(summary(coriolis))]" begin
                    @test time_step_nonhydrostatic_model_works(lat_lon_sector_grid; coriolis)
                    @test time_step_nonhydrostatic_model_works(lat_lon_strip_grid; coriolis)
                end
            end
        end
    end

    @testset "NonhydrostaticModel with ImplicitFreeSurface" begin
        @testset "[$(summary(arch)), $FT]" for arch in archs, FT in float_types
            @test time_step_nonhydrostatic_model_with_implicit_free_surface_works(arch, FT)
        end
    end

    @testset "Advection schemes" begin
        @testset "[$(summary(arch)), $(summary(advection_scheme))]" for arch in archs, advection_scheme in advection_schemes
            @test time_stepping_works_with_advection_scheme(arch, advection_scheme)
        end
    end

    @testset "Stokes drift" begin
        @testset "[$(summary(arch)), $(nameof(typeof(stokes_drift)))]" for arch in archs, stokes_drift in stokes_drifts
            @test time_stepping_works_with_stokes_drift(arch, stokes_drift)
        end
    end


    @testset "BackgroundFields" begin
        @testset "[$(summary(arch))]" for arch in archs
            @test time_stepping_with_background_fields(arch)
        end
    end

    @testset "Euler time stepping propagate NaNs in previous tendency G⁻" begin
        @testset "[$(summary(arch))]" for arch in archs
            @test euler_time_stepping_doesnt_propagate_NaNs(arch)
        end
    end

    @testset "Turbulence closures" begin
        for arch in archs, FT in [Float64]
            @testset "[$(summary(arch)), $FT, nothing]" begin
                @test time_stepping_works_with_nothing_closure(arch, FT)
            end

            @testset "[$(summary(arch)), $FT, $(nameof(Closure))]" for Closure in Closures
                if Closure === CATKEVerticalDiffusivity || Closure === IsopycnalSkewSymmetricDiffusivity
                    # CATKE isn't supported with NonhydrostaticModel yet
                    @test time_stepping_works_with_closure(arch, FT, Closure; Model=HydrostaticFreeSurfaceModel)
                elseif Closure() isa DynamicSmagorinsky
                    @test_skip time_stepping_works_with_closure(arch, FT, Closure)
                else
                    @test time_stepping_works_with_closure(arch, FT, Closure)
                end
            end

            # AnisotropicMinimumDissipation can depend on buoyancy...
            @test time_stepping_works_with_closure(arch, FT, AnisotropicMinimumDissipation; buoyancy=nothing)
        end
    end

    @testset "UniformStokesDrift" begin
        for arch in archs
            grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 1, 1))
            # Cover three cases:
            stokes_drift = UniformStokesDrift(grid, ∂z_vˢ=nothing, ∂t_uˢ= (z, t) -> exp(z/20))
            model = NonhydrostaticModel(grid; stokes_drift)
            time_step!(model, 1)
            @test true
        end
    end

    @testset "Idealized nonlinear equation of state" begin
        for arch in archs, FT in [Float64]
            @testset "[$(summary(arch)), $FT, $(nameof(eos_type))]" for eos_type in (SeawaterPolynomials.RoquetEquationOfState, SeawaterPolynomials.TEOS10EquationOfState)
                @test time_stepping_works_with_nonlinear_eos(arch, FT, eos_type)
            end
        end
    end

    @testset "2nd-order Adams-Bashforth" begin
        for arch in archs, FT in float_types
            run_first_AB2_time_step_tests(arch, FT)
        end
    end

    @testset "Incompressibility" begin
        for FT in float_types, arch in archs
            Nx, Ny, Nz = 16, 16, 16

            regular_grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), x=(0, 1), y=(0, 1), z=(-1, 1))

            S = 1.3 # Stretching factor
            hyperbolically_spaced_nodes(k) = tanh(S * (2 * (k - 1) / Nz - 1)) / tanh(S)
            hyperbolic_vs_grid = RectilinearGrid(arch, FT,
                                             size = (Nx, Ny, Nz),
                                                x = (0, 1),
                                                y = (0, 1),
                                                z = hyperbolically_spaced_nodes)

            regular_vs_grid = RectilinearGrid(arch, FT,
                                             size = (Nx, Ny, Nz),
                                                x = (0, 1),
                                                y = (0, 1),
                                                z = collect(range(0, stop=1, length=Nz+1)))

            @testset "[$(summary(arch)), $FT, $(nameof(typeof(grid)))]" for grid in (regular_grid, hyperbolic_vs_grid, regular_vs_grid)
                # The pressure projection removes the divergence of the full predictor velocity every time step,
                # so the divergence left after a step is set by that step's Poisson solve and does not accumulate.
                # Nt=1 covers the first (Euler) step of QuasiAdamsBashforth2 and one full RungeKutta3 step;
                # Nt=10 covers the multi-step Adams-Bashforth combination and repeated solves.
                for Nt in [1, 10], timestepper in timesteppers
                    incompressible_in_time(grid, Nt, timestepper)
                end
            end
        end
    end

    @testset "Tracer conservation in channel [$(summary(arch)), $FT]" for arch in archs, FT in float_types
        tracer_conserved_in_channel(arch, FT, 10)
    end

    @testset "SSPRungeKutta3TimeStepper extension interface" begin
        grid = RectilinearGrid(CPU(), size = (1, 1, 1), extent = (1, 1, 1))

        @test isnothing(DecayModel(grid).timestepper.rounding)
        @test DecayModel(grid; rounding = :stochastic).timestepper.rounding === :stochastic

        model = DecayModel(grid)
        set!(model.c, 1)
        for _ in 1:2
            time_step!(model, 0.1)
        end

        @test model.stages == [1, 2, 3, 1, 2, 3]
        @test model.finished_iterations == [1, 2]
        @test model.clock.time ≈ 0.2

        errors = [decay_error(Δt) for Δt in (0.1, 0.05)]
        @test log2(errors[1] / errors[2]) ≈ 3 atol = 0.1
    end
end
