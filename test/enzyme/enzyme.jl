include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Enzyme
using Oceananigans.Operators: Δzᶜᶜᶜ
using Oceananigans.TimeSteppers: reset!

# Required presently
Enzyme.API.looseTypeAnalysis!(true)
Enzyme.API.maxtypeoffset!(2032)

# OceananigansLogger doesn't work here -- not sure why
Logging.global_logger(TestLogger())

f(grid) = CenterField(grid)
const maximum_diffusivity = 100

"""
    set_diffusivity!(model, diffusivity)

Change diffusivity of model to `diffusivity`.
"""
function set_diffusivity!(model, diffusivity)
    closure = VerticalScalarDiffusivity(; κ=diffusivity)
    names = tuple(:c) # tracernames(model.tracers)
    closure = with_tracers(names, closure)
    model.closure = closure
    return nothing
end

function set_initial_condition!(model, amplitude)
    amplitude_ref = Ref(amplitude)

    # This has a "width" of 0.1
    cᵢ(x, y, z) = amplitude_ref[] * exp(-z^2 / 0.02 - (x^2 + y^2) / 0.05)
    set!(model, c=cᵢ)

    return nothing
end

function stable_diffusion!(model, amplitude, diffusivity)
    reset!(model.clock)
    set_diffusivity!(model, diffusivity)
    set_initial_condition!(model, amplitude)

    # Do time-stepping
    Nx, Ny, Nz = size(model.grid)
    κ_max = maximum_diffusivity
    Δz = 1 / Nz
    Δt = 1e-1 * Δz^2 / κ_max

    for _ = 1:10
        time_step!(model, Δt; euler=true)
    end

    # Compute scalar metric
    c = model.tracers.c

    # Hard way (for enzyme - the sum function sometimes errors with AD)
    # c² = c^2
    # sum_c² = sum(c²)

    # Another way to compute it
    sum_c² = 0.0
    for k = 1:Nz, j = 1:Ny,  i = 1:Nx
        sum_c² += c[i, j, k]^2
    end

    # Need the ::Float64 for type inference with automatic differentiation
    return sum_c²::Float64
end

@testset "Enzyme unit tests" begin
    arch = CPU()
    FT = Float64

    N = 100
    topo = (Periodic, Flat, Flat)
    grid = RectilinearGrid(arch, FT, topology=topo, size=N, halo=2, x=(-1, 1), y=(-1, 1), z=(-1, 1))
    fwd, rev = Enzyme.autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Duplicated, typeof(Const(grid)))
    tape, primal, shadowp = fwd(Const(f), Const(grid))

    # @show tape primal shadowp

    shadow = if shadowp isa Base.RefValue
        shadowp[]
    else
        shadowp
    end

    @test size(primal) == size(shadow)
end

function set_initial_condition_via_launch!(model_tracer, amplitude)
    # Set initial condition
    amplitude_ref = Ref(amplitude)
    cᵢ(x, y, z) = amplitude_ref[]

    temp = Base.broadcasted(Base.identity, FunctionField((Center, Center, Center), cᵢ, model_tracer.grid))

    temp = convert(Base.Broadcast.Broadcasted{Nothing}, temp)
    grid = model_tracer.grid
    arch = architecture(model_tracer)

    param = Oceananigans.Utils.KernelParameters(size(model_tracer), map(Oceananigans.Fields.offset_index, model_tracer.indices))
    Oceananigans.Utils.launch!(arch, grid, param, Oceananigans.Fields._broadcast_kernel!, model_tracer, temp)

    return nothing
end

function momentum_equation!(model)

    # Do time-stepping
    Nx, Ny, Nz = size(model.grid)
    Δz = 1 / Nz
    Δt = 1e-1 * Δz^2

    model.clock.time = 0
    model.clock.iteration = 0

    for _ = 1:100
        time_step!(model, Δt; euler=true)
    end

    # Compute scalar metric
    u = model.velocities.u

    # Hard way (for enzyme - the sum function sometimes errors with AD)
    # c² = c^2
    # sum_c² = sum(c²)

    # Another way to compute it
    sum_u² = 0.0
    for k = 1:Nz, j = 1:Ny,  i = 1:Nx
        sum_u² += u[i, j, k]^2
    end

    # Need the ::Float64 for type inference with automatic differentiation
    return sum_u²::Float64
end

@testset "Enzyme + Oceananigans Initialization Broadcast Kernel" begin
    Nx = Ny = 64
    Nz = 8

    x = y = (-π, π)
    z = (-0.5, 0.5)
    topology = (Periodic, Periodic, Bounded)

    grid = RectilinearGrid(size=(Nx, Ny, Nz); x, y, z, topology)
    model = HydrostaticFreeSurfaceModel(grid; tracers=:c, timestepper=:QuasiAdamsBashforth2)
    model_tracer = model.tracers.c

    amplitude_ref = Ref(1.0)
    cᵢ(x, y, z) = amplitude_ref[]
    temp = Base.broadcasted(Base.identity, FunctionField((Center, Center, Center), cᵢ, model_tracer.grid))

    temp = convert(Base.Broadcast.Broadcasted{Nothing}, temp)
    grid = model_tracer.grid
    arch = architecture(model_tracer)

    if arch == CPU()
        param = Oceananigans.Utils.KernelParameters(size(model_tracer),
                                                    map(Oceananigans.Fields.offset_index, model_tracer.indices))
        dmodel_tracer = Enzyme.make_zero(model_tracer)

        # Test the individual kernel launch
        autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse),
                 Oceananigans.Utils.launch!,
                 Const(arch),
                 Const(grid),
                 Const(param),
                 Const(Oceananigans.Fields._broadcast_kernel!),
                 Duplicated(model_tracer, dmodel_tracer),
                 Const(temp))

        # Test out differentiation of the broadcast infrastructure
        autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse),
                 set_initial_condition_via_launch!,
                 Duplicated(model_tracer, dmodel_tracer),
                 Active(1.0))

        # Test differentiation of the high-level set interface
        dmodel = Enzyme.make_zero(model)
        autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse),
                 set_initial_condition!,
                 Duplicated(model, dmodel),
                 Active(1.0))
    end
end

@testset "Enzyme for advection and diffusion with various boundary conditions" begin
    Nx = Ny = 64
    Nz = 8

    Lx = Ly = L = 2π
    Lz = 1

    x = y = (-L/2, L/2)
    z = (-Lz/2, Lz/2)
    topology = (Periodic, Periodic, Bounded)

    grid = RectilinearGrid(size=(Nx, Ny, Nz); x, y, z, topology)
    diffusion = VerticalScalarDiffusivity(κ=0.1)

    u = XFaceField(grid)
    v = YFaceField(grid)

    U = 1
    u₀(x, y, z) = - U * cos(x + L/8) * sin(y) * (z + L/2)
    v₀(x, y, z) = + U * sin(x + L/8) * cos(y) * (z + L/2)

    set!(u, u₀)
    set!(v, v₀)
    fill_halo_regions!(u)
    fill_halo_regions!(v)

    @inline function tracer_flux(i, j, grid, clock, model_fields, p)
        c₀ = p.surface_tracer_concentration
        u★ = p.piston_velocity
        return - u★ * (c₀ - model_fields.c[i, j, p.level])
    end

    parameters = (surface_tracer_concentration = 1,
                  piston_velocity = 0.1,
                  level = Nz)

    top_c_bc = FluxBoundaryCondition(tracer_flux; discrete_form=true, parameters)
    c_bcs = FieldBoundaryConditions(top=top_c_bc)

    # TODO:
    # 1. Make the velocity fields evolve
    # 2. Add surface fluxes
    # 3. Do a problem where we invert for the tracer fluxes (maybe with CATKE)

    model_no_bc = HydrostaticFreeSurfaceModel(grid;
                                              timestepper = :QuasiAdamsBashforth2,
                                              tracer_advection = WENO(),
                                              tracers = :c,
                                              velocities = PrescribedVelocityFields(; u, v),
                                              closure = diffusion)

    model_bc = HydrostaticFreeSurfaceModel(grid;
                                           timestepper = :QuasiAdamsBashforth2,
                                           tracer_advection = WENO(),
                                           tracers = :c,
                                           velocities = PrescribedVelocityFields(; u, v),
                                           boundary_conditions = (; c=c_bcs),
                                           closure = diffusion)

    models = [model_no_bc, model_bc]

    @info "Advection-diffusion results, first without then with flux BC"

    for i in 1:2
        # Compute derivative by hand
        κ₁, κ₂ = 0.99, 1.01
        c²₁ = stable_diffusion!(models[i], 1, κ₁)
        c²₂ = stable_diffusion!(models[i], 1, κ₂)
        dc²_dκ_fd = (c²₂ - c²₁) / (κ₂ - κ₁)

        # Now for real
        amplitude = 1.0
        κ = 1.0
        dmodel = Enzyme.make_zero(models[i])
        set_diffusivity!(dmodel, 0)

        dc²_dκ = autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse),
                          stable_diffusion!,
                          Duplicated(models[i], dmodel),
                          Const(amplitude),
                          Active(κ))

        @info """ \n
        Advection-diffusion:
        Enzyme computed $dc²_dκ
        Finite differences computed $dc²_dκ_fd
        """

        tol = 0.01
        rel_error = abs(dc²_dκ[1][3] - dc²_dκ_fd) / abs(dc²_dκ_fd)
        @test rel_error < tol
    end
end

function set_viscosity!(model, viscosity)
    new_closure = ScalarDiffusivity(ν=viscosity)
    names = ()
    new_closure = with_tracers(names, new_closure)
    model.closure = new_closure
    return nothing
end

function viscous_hydrostatic_turbulence(ν, model, u_init, v_init, Δt, u_truth, v_truth)
    # Initialize the model
    reset!(model.clock)
    set_viscosity!(model, ν)
    set!(model, u=u_init, v=v_init)
    fill!(model.free_surface.displacement, 0)

    # Step it forward
    for n = 1:10
        time_step!(model, Δt)
    end

    # Compute the sum square error
    u, v, w = model.velocities
    Nx, Ny, Nz = size(model.grid)
    err = 0.0
    for j = 1:Ny, i = 1:Nx
        err += @inbounds (u[i, j, 1] - u_truth[i, j, 1])^2 +
                         (v[i, j, 1] - v_truth[i, j, 1])^2
    end

    return err::Float64
end

@testset "Enzyme autodifferentiation of hydrostatic turbulence" begin
    Random.seed!(123)
    arch = CPU()
    Nx = Ny = 32
    Nz = 1
    x = y = (0, 2π)
    z = (0, 1)
    ν₀ = 1e-2

    grid = RectilinearGrid(arch, size=(Nx, Ny, 1); x, y, z, topology=(Periodic, Periodic, Bounded))
    closure = ScalarDiffusivity(ν=ν₀)
    momentum_advection = Centered(order=2)

    g = 4^2
    c = sqrt(g)
    free_surface = ExplicitFreeSurface(gravitational_acceleration=g)
    model = HydrostaticFreeSurfaceModel(grid; momentum_advection, free_surface, closure, timestepper=:QuasiAdamsBashforth2)

    ϵ(x, y, z) = 2randn() - 1
    set!(model, u=ϵ, v=ϵ)

    u_init = deepcopy(model.velocities.u)
    v_init = deepcopy(model.velocities.v)

    Δx = minimum_xspacing(grid)
    Δt = 0.01 * Δx / c
    for n = 1:10
        time_step!(model, Δt)
    end

    u_truth = deepcopy(model.velocities.u)
    v_truth = deepcopy(model.velocities.v)

    # Use a manual finite difference (central difference) to compute the gradient at ν1 = ν₀ + Δν
    Δν = 1e-6
    ν0 = ν₀
    ν1 = ν₀ + Δν
    ν2 = ν₀ + 2Δν
    e0 = viscous_hydrostatic_turbulence(ν0, model, u_init, v_init, Δt, u_truth, v_truth)
    e2 = viscous_hydrostatic_turbulence(ν2, model, u_init, v_init, Δt, u_truth, v_truth)
    ΔeΔν = (e2 - e0) / 2Δν

    @info "Finite difference computed: $ΔeΔν"

    @info "Now with autodiff..."
    start_time = time_ns()

    # Use autodiff to compute a gradient at ν1 = ν₀ + Δν
    dmodel = Enzyme.make_zero(model)
    dedν = @with_stack_size autodiff(set_runtime_activity(Enzyme.Reverse),
                                     viscous_hydrostatic_turbulence,
                                     Active(ν1),
                                     Duplicated(model, dmodel),
                                     Const(u_init),
                                     Const(v_init),
                                     Const(Δt),
                                     Const(u_truth),
                                     Const(v_truth))

    @info "Automatically computed: $dedν."
    @info "Elapsed time: " * prettytime(1e-9 * (time_ns() - start_time))

    tol = 1e-1
    rel_error = abs(dedν[1][1] - ΔeΔν) / abs(ΔeΔν)
    @test rel_error < tol
end

# Σ Δx² over the latitudes of a latitude-longitude grid, whose Δx is stored in an array
function sum_of_squared_spacings(grid)
    total = 0.0
    for j in 1:size(grid, 2)
        total += @inbounds grid.Δxᶠᶜᵃ[j]^2
    end
    return total
end

@testset "Enzyme gradient with respect to grid metrics" begin
    grid = LatitudeLongitudeGrid(size=(4, 4, 1), longitude=(0, 60), latitude=(-30, 30), z=(-1, 0))
    Ny = size(grid, 2)
    Δx = grid.Δxᶠᶜᵃ[1:Ny]
    dgrid = Enzyme.make_zero(grid)
    autodiff(Reverse, sum_of_squared_spacings, Active, Duplicated(grid, dgrid))
    @test grid.Δxᶠᶜᵃ[1:Ny] == Δx
    @test dgrid.Δxᶠᶜᵃ[1:Ny] ≈ 2 .* Δx
end

# Σ Δz² of a z-star grid after a few time steps from a free-surface bump of the given amplitude
function zstar_squared_thicknesses(model, amplitude, Δt)
    reset!(model.clock)
    fill!(model.velocities.u, 0)
    fill!(model.velocities.v, 0)
    ηᵢ(x, y, z) = amplitude * exp(-(x^2 + y^2) / 0.1)
    set!(model; η=ηᵢ)

    for _ in 1:4
        time_step!(model, Δt; euler=true)
    end

    grid = model.grid
    Nx, Ny, Nz = size(grid)
    total = 0.0
    for k in 1:Nz, j in 1:Ny, i in 1:Nx
        total += Δzᶜᶜᶜ(i, j, k, grid)^2
    end

    return total::Float64
end

@testset "Enzyme gradient through z-star grid metrics" begin
    z = MutableVerticalDiscretization(collect(range(-1, 0, length=3)))
    grid = RectilinearGrid(; size=(4, 4, 2), x=(-1, 1), y=(-1, 1), z, topology=(Periodic, Periodic, Bounded))
    model = HydrostaticFreeSurfaceModel(grid; free_surface=ExplicitFreeSurface(gravitational_acceleration=1),
                                        vertical_coordinate=ZStarCoordinate(), momentum_advection=nothing,
                                        timestepper=:QuasiAdamsBashforth2, tracers=(), buoyancy=nothing)
    Δt = 0.01
    amplitude, ϵ = 0.1, 1e-4
    finite_difference = (zstar_squared_thicknesses(model, amplitude + ϵ, Δt) -
                         zstar_squared_thicknesses(model, amplitude - ϵ, Δt)) / 2ϵ

    dmodel = Enzyme.make_zero(model)
    derivative = autodiff(set_runtime_activity(Reverse), zstar_squared_thicknesses, Active,
                          Duplicated(model, dmodel), Active(amplitude), Const(Δt))[1][2]

    @test derivative ≈ finite_difference rtol=1e-6
end

#####
##### FFT-based Poisson solver
#####

function fft_poisson_objective(ϕ, solver, b, c)
    solver.storage .= b
    solve!(ϕ, solver)
    return sum(interior(ϕ) .* c)
end

function nonhydrostatic_objective(model, b₀, Δt, Nt)
    interior(model.tracers.b) .= b₀
    set!(model, u=0, v=0, w=0)
    reset!(model.clock)
    for _ in 1:Nt
        time_step!(model, Δt)
    end
    return sum(abs2, interior(model.velocities.w))
end

@testset "Enzyme + FFT-based Poisson solver" begin
    using Oceananigans.Solvers: FFTBasedPoissonSolver, solve!
    using Random: Xoshiro

    rng = Xoshiro(42)

    for topo in ((Periodic, Periodic, Periodic), (Periodic, Periodic, Bounded), (Bounded, Periodic, Bounded))
        @info "Testing Enzyme through the FFT Poisson solve on $topo..."
        grid = RectilinearGrid(CPU(); topology=topo, size=(8, 6, 4), extent=(1, 2, 3))
        solver = FFTBasedPoissonSolver(grid)
        ϕ = CenterField(grid)
        b = randn(rng, size(grid)...)
        c = randn(rng, size(grid)...)

        db = zero(b)
        autodiff(set_runtime_activity(Reverse), fft_poisson_objective, Active,
                 Duplicated(ϕ, Enzyme.make_zero(ϕ)), Duplicated(solver, Enzyme.make_zero(solver)),
                 Duplicated(b, db), Const(c))

        δ = randn(rng, size(b)...)
        ε = 1e-6
        Jp = fft_poisson_objective(ϕ, solver, b .+ ε .* δ, c)
        Jm = fft_poisson_objective(ϕ, solver, b .- ε .* δ, c)
        fd = (Jp - Jm) / 2ε
        @test isapprox(sum(db .* δ), fd; rtol=1e-6)
    end

    @info "Testing Enzyme through NonhydrostaticModel time steps..."
    grid = RectilinearGrid(CPU(); topology=(Periodic, Periodic, Bounded), size=(8, 8, 8), extent=(1, 1, 1))
    model = NonhydrostaticModel(grid; tracers=:b, buoyancy=BuoyancyTracer(), advection=Centered())
    z = znodes(grid, Center())
    b₀ = [1e-2 * z[k] + 1e-3 * randn(rng) for i in 1:8, j in 1:8, k in 1:8]
    Δt, Nt = 0.01, 3

    db₀ = zero(b₀)
    autodiff(set_runtime_activity(Reverse), nonhydrostatic_objective, Active,
             Duplicated(model, Enzyme.make_zero(model)), Duplicated(b₀, db₀), Const(Δt), Const(Nt))

    δ = randn(rng, size(b₀)...)
    ε = 1e-6
    fd = (nonhydrostatic_objective(model, b₀ .+ ε .* δ, Δt, Nt) -
          nonhydrostatic_objective(model, b₀ .- ε .* δ, Δt, Nt)) / 2ε
    @test isapprox(sum(db₀ .* δ), fd; rtol=1e-5)
end

@testset "Enzyme forward mode + FFT-based Poisson solver" begin
    using Oceananigans.Solvers: FFTBasedPoissonSolver, solve!
    using Random: Xoshiro

    rng = Xoshiro(43)

    for topo in ((Periodic, Periodic, Periodic), (Periodic, Periodic, Bounded), (Bounded, Periodic, Bounded))
        grid = RectilinearGrid(CPU(); topology=topo, size=(8, 6, 4), extent=(1, 2, 3))
        solver = FFTBasedPoissonSolver(grid)
        ϕ = CenterField(grid)
        b = randn(rng, size(grid)...)
        c = randn(rng, size(grid)...)
        δ₁ = randn(rng, size(b)...)
        δ₂ = randn(rng, size(b)...)

        ε = 1e-6
        fd(δ) = (fft_poisson_objective(ϕ, solver, b .+ ε .* δ, c) - fft_poisson_objective(ϕ, solver, b .- ε .* δ, c)) / 2ε
        fd₁ = fd(δ₁)
        fd₂ = fd(δ₂)

        tangent = autodiff(set_runtime_activity(Forward), fft_poisson_objective, Duplicated,
                           Duplicated(ϕ, Enzyme.make_zero(ϕ)), Duplicated(solver, Enzyme.make_zero(solver)),
                           Duplicated(b, copy(δ₁)), Const(c))
        @test isapprox(only(tangent), fd₁; rtol=1e-6)

        tangents = autodiff(set_runtime_activity(Forward), fft_poisson_objective, BatchDuplicated,
                            BatchDuplicated(ϕ, (Enzyme.make_zero(ϕ), Enzyme.make_zero(ϕ))),
                            BatchDuplicated(solver, (Enzyme.make_zero(solver), Enzyme.make_zero(solver))),
                            BatchDuplicated(b, (copy(δ₁), copy(δ₂))), Const(c))
        t₁, t₂ = values(only(tangents))
        @test isapprox(t₁, fd₁; rtol=1e-6)
        @test isapprox(t₂, fd₂; rtol=1e-6)
    end

    grid = RectilinearGrid(CPU(); topology=(Periodic, Periodic, Bounded), size=(8, 8, 8), extent=(1, 1, 1))
    model = NonhydrostaticModel(grid; tracers=:b, buoyancy=BuoyancyTracer(), advection=Centered())
    z = znodes(grid, Center())
    b₀ = [1e-2 * z[k] + 1e-3 * randn(rng) for i in 1:8, j in 1:8, k in 1:8]
    Δt, Nt = 0.01, 3
    δ₁ = randn(rng, size(b₀)...)
    δ₂ = randn(rng, size(b₀)...)

    ε = 1e-6
    fd(δ) = (nonhydrostatic_objective(model, b₀ .+ ε .* δ, Δt, Nt) - nonhydrostatic_objective(model, b₀ .- ε .* δ, Δt, Nt)) / 2ε
    fd₁ = fd(δ₁)
    fd₂ = fd(δ₂)

    tangents = autodiff(set_runtime_activity(Forward), nonhydrostatic_objective, BatchDuplicated,
                        BatchDuplicated(model, (Enzyme.make_zero(model), Enzyme.make_zero(model))),
                        BatchDuplicated(b₀, (copy(δ₁), copy(δ₂))), Const(Δt), Const(Nt))
    t₁, t₂ = values(only(tangents))
    @test isapprox(t₁, fd₁; rtol=1e-5)
    @test isapprox(t₂, fd₂; rtol=1e-5)
end
