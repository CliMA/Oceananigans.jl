include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.BoundaryConditions: ContinuousBoundaryFunction, BoundaryAdjacent,
                                       fill_halo_regions!, getbc

using Oceananigans: prognostic_fields
using Oceananigans.BoundaryConditions: has_target_transport, get_target_transport, ObliqueRadiation, MixedBoundaryCondition,
                                       cache_boundary_conditions!, step_boundary_conditions!
using Oceananigans.Models: possible_field_time_series, boundary_total_area, needs_transport_correction
using Oceananigans.BoundaryConditions: West, East, South, North, Bottom, Top
using Oceananigans.Models: BoundaryAdjacentMean
using Oceananigans.Grids: immersed_peripheral_node
using Oceananigans.Solvers: ConjugateGradientPoissonSolver
using Oceananigans.OutputReaders: extract_field_time_series
using Oceananigans.Fields: flattened_unique_values
using Oceananigans.Units: Time
using Oceananigans.TimeSteppers: update_state!

function test_boundary_condition(arch, FT, Model, topo, side, field_name, boundary_condition; model_kwargs...)
    grid = RectilinearGrid(arch, FT, size=(1, 1, 1), extent=(1, π, 42), topology=topo)

    boundary_condition_kwarg = (; side => boundary_condition)
    field_boundary_conditions = FieldBoundaryConditions(; boundary_condition_kwarg...)
    bcs = (; field_name => field_boundary_conditions)
    model = Model(grid; boundary_conditions=bcs,
                    buoyancy=SeawaterBuoyancy(), tracers=(:T, :S), model_kwargs...)

    # Type instabilities in field-dependent boundary conditions fail to compile on GPUs,
    # check them on CPU too
    condition = getproperty(fields(model)[field_name].boundary_conditions, side).condition
    if arch isa CPU && condition isa ContinuousBoundaryFunction
        @test @inferred(getbc(condition, 1, 1, grid, model.clock, fields(model))) isa FT
    end

    success = try
        time_step!(model, 1e-16)
        true
    catch err
        @warn "test_boundary_condition errored with " * sprint(showerror, err)
        false
    end

    return success
end

# The FFT-based pressure solver is only approximate on immersed boundary grids, and warns about it
pressure_solver_logs(grid) = grid isa ImmersedBoundaryGrid ?
    ((:warn, r"^The FFT-based pressure_solver for NonhydrostaticModels on ImmersedBoundaryGrid"),) : ()

function test_nonhydrostatic_flux_budget(grid, name, side, L)
    FT = eltype(grid)
    flux = FT(π)
    direction = side ∈ (:west, :south, :bottom, :immersed) ? 1 : -1
    bc_kwarg = Dict(side => BoundaryCondition(Flux(), flux * direction))
    field_bcs = FieldBoundaryConditions(; bc_kwarg...)
    boundary_conditions = (; name => field_bcs)

    model = @test_logs pressure_solver_logs(grid)... NonhydrostaticModel(grid; boundary_conditions, tracers=:c)

    is_velocity_field = name ∈ (:u, :v, :w)
    field = is_velocity_field ? getproperty(model.velocities, name) : getproperty(model.tracers, name)
    set!(field, 0)

    simulation = Simulation(model; Δt = 1.0, stop_iteration = 1, verbose = false)
    run!(simulation)

    mean_ϕ = mean(field)

    # budget: L * ∂<ϕ>/∂t = -Δflux = -flux / L (left) + flux / L (right)
    # therefore <ϕ> = flux * t / L
    #
    # Note \approx, because velocity budgets are off by machine precision (due to pressure solve?)
    return mean_ϕ ≈ flux * model.clock.time / L
end

function immersed_coast_flux_budget(arch, FT)
    underlying_grid = LatitudeLongitudeGrid(arch, FT, size=(4, 8, 2), longitude=(0, 40), latitude=(0, 60), z=(-100, 0))
    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom((λ, φ) -> φ > 30 ? 0 : -100))
    q = FT(π)
    tracer_boundary_conditions = FieldBoundaryConditions(immersed=ImmersedBoundaryCondition(north=FluxBoundaryCondition(q)))
    model = HydrostaticFreeSurfaceModel(grid; timestepper=:QuasiAdamsBashforth2, tracers=:c, buoyancy=nothing, boundary_conditions=(; c=tracer_boundary_conditions))
    time_step!(model, 1)

    # The coast at 30°N spans 40° of longitude and the 100 m depth
    coast_area = underlying_grid.radius * cosd(30) * deg2rad(40) * 100
    return Array(interior(Field(Integral(model.tracers.c))))[1, 1, 1] ≈ q * coast_area
end

function immersed_value_flux_on_stretched_grid(arch, FT)
    underlying_grid = RectilinearGrid(arch, FT, size=(4, 2), x=[0, 1, 3, 6, 10], z=(-1, 0), topology=(Bounded, Flat, Bounded))
    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(x -> x > 3 ? 0 : -1))
    tracer_boundary_conditions = FieldBoundaryConditions(immersed=ImmersedBoundaryCondition(east=ValueBoundaryCondition(1)))
    model = HydrostaticFreeSurfaceModel(grid; timestepper=:QuasiAdamsBashforth2, tracers=:c, buoyancy=nothing,
                                        closure=HorizontalScalarDiffusivity(κ=1), boundary_conditions=(; c=tracer_boundary_conditions))
    time_step!(model, 1)

    # The wall at x = 3 bounds a cell of width 2: the flux κ (1 - 0) / (2 / 2) crosses a face of unit area
    return Array(interior(Field(Integral(model.tracers.c))))[1, 1, 1] ≈ 1
end

function fluxes_with_diffusivity_boundary_conditions_are_correct(arch, FT)
    Lz = 1
    κ₀ = FT(exp(-3))
    bz = FT(π)
    flux = - κ₀ * bz

    grid = RectilinearGrid(arch, FT, size=(16, 16, 16), extent=(1, 1, Lz))

    buoyancy_bcs = FieldBoundaryConditions(bottom=GradientBoundaryCondition(bz))
    κₑ_bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center()), bottom=ValueBoundaryCondition(κ₀))
    model_bcs = (b=buoyancy_bcs, κₑ=(b=κₑ_bcs,))

    model = NonhydrostaticModel(grid;
                                timestepper = :QuasiAdamsBashforth2,
                                tracers = :b,
                                buoyancy = BuoyancyTracer(),
                                closure = AnisotropicMinimumDissipation(),
                                boundary_conditions = model_bcs)

    b₀(x, y, z) = z * bz
    set!(model, b=b₀)

    b = model.tracers.b
    mean_b₀ = mean(b)

    τκ = Lz^2 / κ₀  # Diffusion time-scale
    Δt = 1e-6 * τκ  # Time step much less than diffusion time-scale
    Nt = 10         # Number of time steps

    for n in 1:Nt
        time_step!(model, Δt, euler= n==1)
    end

    # budget: Lz*∂<ϕ>/∂t = -Δflux = -top_flux/Lz (left) + bottom_flux/Lz (right)
    # therefore <ϕ> = bottom_flux * t / Lz
    #
    # Use an atol of 1e-6 so test passes with Float32 as there's a big cancellation
    # error due to buoyancy order of magnitude.
    #
    # Float32:
    # mean_b₀ = -1.5707965f0
    # mean(interior(b)) = -1.5708286f0
    # mean(interior(b)) - mean_b₀ = -3.20673f-5
    # (flux * model.clock.time) / Lz = -3.141593f-5
    #
    # Float64
    # mean_b₀ = -1.5707963267949192
    # mean(interior(b)) = -1.57082774272148
    # mean(interior(b)) - mean_b₀ = -3.141592656086267e-5
    # (flux * model.clock.time) / Lz = -3.141592653589793e-5

    return isapprox(mean(b) - mean_b₀, flux * model.clock.time / Lz, atol=1e-6)
end

end_position(::Val{1}, grid) = (grid.Nx+1, 1, 1)
end_position(::Val{2}, grid) = (1, grid.Ny+1, 1)
end_position(::Val{3}, grid) = (1, 1, grid.Nz+1)

wall_normal_boundary_condition(::Val{1}, obc) = (; u = FieldBoundaryConditions(east = obc, west = obc))
wall_normal_boundary_condition(::Val{2}, obc) = (; v = FieldBoundaryConditions(south = obc, north = obc))
wall_normal_boundary_condition(::Val{3}, obc) = (; w = FieldBoundaryConditions(bottom = obc, top = obc))

normal_velocity(::Val{1}, model) = model.velocities.u
normal_velocity(::Val{2}, model) = model.velocities.v
normal_velocity(::Val{3}, model) = model.velocities.w

velocity_forcing(::Val{1}, forcing) = (; u = forcing)
velocity_forcing(::Val{2}, forcing) = (; v = forcing)
velocity_forcing(::Val{3}, forcing) = (; w = forcing)

function test_perturbation_advection_open_boundary_conditions(arch, FT)
    for orientation in 1:3
        topology = tuple(map(n -> ifelse(n == orientation, Open, Flat), 1:3)...)

        grid = RectilinearGrid(arch, FT; topology, size = (4, ), x = (0, 4), y = (0, 4), z = (0, 4), halo = (1, ))

        obc = NormalFlowBoundaryCondition(-1, scheme = PerturbationAdvection(inflow_timescale = 10.0))
        boundary_conditions = wall_normal_boundary_condition(Val(orientation), obc)

        model = NonhydrostaticModel(grid; boundary_conditions, timestepper = :QuasiAdamsBashforth2)
        u = normal_velocity(Val(orientation), model)
        fill!(u, -1)

        time_step!(model, 1)

        # nothing going on
        @test all(view(parent(u), :, :, :) .== -1)
        @test all(interior(u) .== -1)

        obc = NormalFlowBoundaryCondition(t -> 0.1*t, scheme = PerturbationAdvection(inflow_timescale = 0.01, outflow_timescale = 0.5))
        forcing = velocity_forcing(Val(orientation), Forcing((x, t) -> 0.1))
        boundary_conditions = wall_normal_boundary_condition(Val(orientation), obc)

        model = NonhydrostaticModel(grid; boundary_conditions, timestepper = :QuasiAdamsBashforth2, forcing)

        u = normal_velocity(Val(orientation), model)

        for _ in 1:100
            time_step!(model, 0.1)
        end

        @test all(map(u->isapprox(u, 1, atol=0.1), interior(u)))
    end
end

# Unit-cube grid for the targeted-transport tests.
targeted_flux_grid(arch, FT; N = 4, topology = (Open, Bounded, Bounded)) =
    RectilinearGrid(arch, FT; size = (N, N, N), x = (0, 1), y = (0, 1), z = (-one(FT), zero(FT)), topology)

# Targeted-transport tests run for NonhydrostaticModel only: there the correction is
# applied before the pressure solve, which holds ∮u·dA exactly. For
# HydrostaticFreeSurfaceModel the correction is only approximate — see the note in
# `hydrostatic_free_surface_ab2_step.jl`.
make_targeted_flux_model(::Type{NonhydrostaticModel}, grid, boundary_conditions) =
    NonhydrostaticModel(grid; boundary_conditions, timestepper=:RungeKutta3)

function test_target_transport_interface(arch, FT, Scheme; N = 4)
    grid = targeted_flux_grid(arch, FT; N)

    @test !has_target_transport(Scheme())
    @test has_target_transport(Scheme(; target_transport = 1))

    fixed = Scheme(FT; target_transport = 2)
    @test fixed.target_transport isa FT
    @test get_target_transport(fixed, grid) == 2

    # A callable target is evaluated on the grid.
    west_area(grid) = boundary_total_area(West(), grid)
    @test get_target_transport(Scheme(; target_transport = west_area), grid) == west_area(grid)

    # Regularization must carry the target into the model, which then tracks only the targeted side.
    u_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(FT(1); scheme = Scheme(; target_transport = 2)),
                                    east = NormalFlowBoundaryCondition(FT(1); scheme = Scheme()))

    nonhydrostatic = NonhydrostaticModel(grid; boundary_conditions = (; u = u_bcs))
    @test has_target_transport(nonhydrostatic.velocities.u.boundary_conditions.west.classification.scheme)
    @test !has_target_transport(nonhydrostatic.velocities.u.boundary_conditions.east.classification.scheme)
    @test nonhydrostatic.boundary_transport.total_area_pool_boundaries ≈ boundary_total_area(East(), grid)

    hydrostatic = HydrostaticFreeSurfaceModel(grid; boundary_conditions = (; u = u_bcs), buoyancy = nothing, tracers = ())
    @test has_target_transport(hydrostatic.velocities.u.boundary_conditions.west.classification.scheme)
    @test haskey(hydrostatic.boundary_transport, :west_transport)
    @test !haskey(hydrostatic.boundary_transport, :east_transport)
end

function test_targeted_transport_achieved(arch, FT, ModelType, Scheme; N = 4)
    grid = targeted_flux_grid(arch, FT; N)

    # West boundary with a prescribed target flux; east boundary is in the pool.
    Q_target = FT(0.5)
    u_bcs = FieldBoundaryConditions(
        west = NormalFlowBoundaryCondition(FT(1); scheme = Scheme(; inflow_timescale=1e-1, target_transport=Q_target)),
        east = NormalFlowBoundaryCondition(FT(1); scheme = Scheme(; inflow_timescale=1e-1))
    )
    model = make_targeted_flux_model(ModelType, grid, (; u=u_bcs))
    set!(model, u = (x, y, z) -> 1 + 1e-2 * rand())

    Δt = 0.1 * minimum_xspacing(grid) / 2
    run!(Simulation(model; stop_time=1, Δt, verbose=false))

    u = model.velocities.u
    west_flux = Field(Integral(view(u, 1, :, :), dims=(2, 3)))
    compute!(west_flux)
    @test Array(interior(west_flux))[1, 1, 1] ≈ Q_target atol = N^2 * eps(FT)
end

function test_targeted_transport_conservation(arch, FT, ModelType, Scheme; N = 4)
    grid = targeted_flux_grid(arch, FT; N)

    # Both boundaries targeted with equal fluxes — net inflow is zero, no pool needed.
    Q = FT(0.5)
    u_bcs = FieldBoundaryConditions(
        west = NormalFlowBoundaryCondition(FT(1); scheme = Scheme(; inflow_timescale=1e-1, target_transport=Q)),
        east = NormalFlowBoundaryCondition(FT(1); scheme = Scheme(; inflow_timescale=1e-1, target_transport=Q))
    )
    model = make_targeted_flux_model(ModelType, grid, (; u=u_bcs))
    set!(model, u = (x, y, z) -> 1 + 1e-2 * rand())

    u, v, w = model.velocities
    Δt = 0.1 * minimum_xspacing(grid) / 2

    run!(Simulation(model; stop_time=1, Δt, verbose=false))

    ∫δu = Field(Integral(Field(∂x(u) + ∂y(v) + ∂z(w))))
    compute!(∫δu)
    @test Array(interior(∫δu))[1, 1, 1] ≈ 0 atol = 5 * eps(FT)

    west_flux = Field(Integral(view(u, 1, :, :), dims=(2, 3)))
    east_flux = Field(Integral(view(u, u.grid.Nx + 1, :, :), dims=(2, 3)))
    compute!(west_flux)
    compute!(east_flux)
    @test Array(interior(west_flux))[1, 1, 1] ≈ Q atol = N^2 * eps(FT)
    @test Array(interior(east_flux))[1, 1, 1] ≈ Q atol = N^2 * eps(FT)
end

function test_zero_inflow_open_boundary_conserves_mass(arch, FT; N = 4)
    # west = zero-inflow OBC (NormalFlowBoundaryCondition(nothing) → ZIOBC, no scheme, nothing condition)
    # east = pool PerturbationAdvection OBC
    # Exercises: ZIOBC init, open_boundary_transport ZIOBC,
    #            IOBC dispatch in pool correction
    grid = RectilinearGrid(arch, FT, size=(N, N, N), extent=(1, 1, 1),
                           topology=((Closed, Open), Bounded, Bounded))
    u_bcs = FieldBoundaryConditions(
        west = NormalFlowBoundaryCondition(nothing),
        east = NormalFlowBoundaryCondition(0; scheme = PerturbationAdvection(; inflow_timescale=1e-1))
    )
    model = NonhydrostaticModel(grid; boundary_conditions=(; u=u_bcs), timestepper=:RungeKutta3)
    set!(model, u = (x, y, z) -> 1 + 1e-2 * rand())

    u, v, w = model.velocities
    Δt = 0.1 * minimum_xspacing(grid) / 2

    δu = Field(∂x(u) + ∂y(v) + ∂z(w))
    ∫δu = Field(Integral(δu))

    run!(Simulation(model; stop_time=1, Δt, verbose=false))
    compute!(∫δu)
    @test Array(interior(∫δu))[1, 1, 1] ≈ 0 atol = 5 * eps(FT)
end

function test_fixed_imposed_velocity_open_boundary_conserves_mass(arch, FT; N = 4)
    # west = fixed-imposed-velocity OBC (NormalFlowBoundaryCondition(FT(1)) → FIOBC, no scheme, Number condition)
    # east = pool PerturbationAdvection OBC that adjusts to balance the fixed inflow
    # Exercises: FIOBC init (lines 71–76), IOBC dispatch in pool correction (line 227)
    grid = RectilinearGrid(arch, FT, size=(N, N, N), extent=(1, 1, 1),
                           topology=(Open, Bounded, Bounded))
    u_bcs = FieldBoundaryConditions(
        west = NormalFlowBoundaryCondition(1),
        east = NormalFlowBoundaryCondition(0; scheme = PerturbationAdvection(; inflow_timescale=1e-1))
    )
    model = NonhydrostaticModel(grid; boundary_conditions=(; u=u_bcs), timestepper=:RungeKutta3)
    set!(model, u = (x, y, z) -> 1 + 1e-2 * rand())

    u, v, w = model.velocities
    Δt = 0.1 * minimum_xspacing(grid) / 2

    δu = Field(∂x(u) + ∂y(v) + ∂z(w))
    ∫δu = Field(Integral(δu))

    run!(Simulation(model; stop_time=1, Δt, verbose=false))
    compute!(∫δu)
    @test Array(interior(∫δu))[1, 1, 1] ≈ 0 atol = 5 * eps(FT)
end

# Net transport through a boundary plane, counting only the faces off the immersed boundary.
function boundary_plane_transport(u, side)
    N = size(u.grid)
    plane = side == :west ? view(u, 1, :, :) : view(u, N[1] + 1, :, :)
    ∫udA = Field(Integral(plane, dims=(2, 3)))
    compute!(∫udA)
    return @allowscalar ∫udA[]
end

# The grid for the immersed-face tests: the lower half of the west column is immersed, so the west
# boundary has half the active area of the east boundary.
function west_immersed_grid(arch, FT; N)
    underlying = RectilinearGrid(arch, FT, size=(N, N, N), extent=(1, 1, 1), topology=(Open, Bounded, Bounded))
    bottom(x, y) = -1 + (1 - x) / 2
    return ImmersedBoundaryGrid(underlying, GridFittedBottom(bottom))
end

immersed_west_faces(grid, N) = [(j, k) for j in 1:N, k in 1:N if immersed_peripheral_node(1, j, k, grid, Face(), Center(), Center())]

function test_net_zero_transport_skips_immersed_faces(arch, FT; N = 8)
    grid = west_immersed_grid(arch, FT; N)
    cpu_grid = on_architecture(CPU(), grid)
    immersed = immersed_west_faces(cpu_grid, N)
    @test length(immersed) == N^2 ÷ 2
    @test boundary_total_area(West(), grid) ≈ 1/2
    @test boundary_total_area(East(), grid) ≈ 1

    scheme = PerturbationAdvection(; inflow_timescale=1e-1, outflow_timescale=Inf)
    u_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(FT(1); scheme),
                                    east = NormalFlowBoundaryCondition(FT(1); scheme))
    pressure_solver = ConjugateGradientPoissonSolver(grid)
    model = NonhydrostaticModel(grid; boundary_conditions=(; u=u_bcs), pressure_solver)

    # `set!` masks the immersed faces; the uniform flow then carries half as much transport
    # through the west boundary as through the east, a net outflow that the correction must remove.
    set!(model, u = (x, y, z) -> 1 + 1e-2 * rand(); enforce_incompressibility=false)
    u = model.velocities.u
    @test boundary_plane_transport(u, :west) - boundary_plane_transport(u, :east) ≈ -1/2 atol=0.1

    enforce_net_zero_transport!(model.velocities, model.boundary_transport)

    @test boundary_plane_transport(u, :west) - boundary_plane_transport(u, :east) ≈ 0 atol=10 * N^2 * eps(FT)

    # The immersed faces are walls: the shift must not touch them, so the correction also balances
    # the unmasked transport seen by a pressure solver that works on the underlying grid.
    u_cpu = Array(interior(u))
    @test all(u_cpu[1, j, k] == 0 for (j, k) in immersed)
    @test sum(u_cpu[1, :, :] .- u_cpu[N+1, :, :]) / N^2 ≈ 0 atol=10 * N^2 * eps(FT)

    # The same for a targeted boundary on the immersed side
    Q = FT(1/4)
    targeted = PerturbationAdvection(; inflow_timescale=1e-1, outflow_timescale=Inf, target_transport=Q)
    u_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(FT(1); scheme=targeted),
                                    east = NormalFlowBoundaryCondition(FT(1); scheme))
    model = NonhydrostaticModel(grid; boundary_conditions=(; u=u_bcs), pressure_solver)
    set!(model, u = (x, y, z) -> 1 + 1e-2 * rand(); enforce_incompressibility=false)
    u = model.velocities.u
    enforce_net_zero_transport!(model.velocities, model.boundary_transport)

    @test boundary_plane_transport(u, :west) ≈ Q atol=10 * N^2 * eps(FT)
    @test boundary_plane_transport(u, :east) ≈ Q atol=10 * N^2 * eps(FT)
    u_cpu = Array(interior(u))
    @test all(u_cpu[1, j, k] == 0 for (j, k) in immersed)
end

function test_balanced_transport_boundaries(arch, FT; N = 8)
    # Imposed values are never adjusted by default
    @test !needs_transport_correction(NormalFlowBoundaryCondition(FT(1)))
    @test needs_transport_correction(NormalFlowBoundaryCondition(FT(1); scheme=BalancedTransport()))

    # Unequal imposed inflow and outflow: fixed, they would force a net inflow of 1/2 with no solution
    # of the pressure Poisson problem. With BalancedTransport, the imbalance is split evenly between them.
    u_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(FT(1); scheme=BalancedTransport()),
                                    east = NormalFlowBoundaryCondition(FT(1/2); scheme=BalancedTransport()))

    # Allowed on `Closed` sides too, like any imposed normal flow
    bounded_grid = RectilinearGrid(arch, FT, size=(N, N, N), extent=(1, 1, 1), topology=(Bounded, Bounded, Bounded))
    model = NonhydrostaticModel(bounded_grid; boundary_conditions=(; u=u_bcs))
    @test model.boundary_transport.total_area_pool_boundaries ≈ 2

    grid = RectilinearGrid(arch, FT, size=(N, N, N), extent=(1, 1, 1), topology=(Open, Bounded, Bounded))
    Δt = 0.1 * minimum_xspacing(grid) / 2

    for timestepper in (:RungeKutta3, :QuasiAdamsBashforth2)
        model = NonhydrostaticModel(grid; boundary_conditions=(; u=u_bcs), timestepper)
        set!(model, u = (x, y, z) -> 1 + 1e-2 * rand())
        u, v, w = model.velocities

        for _ in 1:5
            time_step!(model, Δt)
        end

        # Nothing after the pressure correction refills the boundary faces, so the balanced
        # boundaries survive the step: the final state is divergence-free up to and including
        # the boundary-adjacent edges and corners.
        @test boundary_plane_transport(u, :west) ≈ 3/4 atol=10 * N^2 * eps(FT)
        @test boundary_plane_transport(u, :east) ≈ 3/4 atol=10 * N^2 * eps(FT)

        δ = Field(∂x(u) + ∂y(v) + ∂z(w))
        compute!(δ)
        @test maximum(abs, interior(δ)) < 100 * N * eps(FT)

        # The correction is a fixed point of balanced data
        before = Array(interior(u))
        enforce_net_zero_transport!(model.velocities, model.boundary_transport)
        @test Array(interior(u)) == before
    end
end

function test_net_zero_transport_for_momentum(arch, FT; N = 4)
    # Mass-flux use: the correction is uniform in momentum over each boundary, so the velocity
    # increment scales as 1/ρ and the mass-flux integral closes exactly for any ρ(z).
    grid = RectilinearGrid(arch, FT, size=(N, N, N), x=(0, 1), y=(0, 1), z=(-1, 0), topology=(Open, Bounded, Bounded))
    bcs = FieldBoundaryConditions(grid, (Face(), Center(), Center()),
                                  west = NormalFlowBoundaryCondition(0; scheme=BalancedTransport()),
                                  east = NormalFlowBoundaryCondition(0; scheme=BalancedTransport()))
    ρu = XFaceField(grid; boundary_conditions=bcs)
    ρv = YFaceField(grid)
    ρw = ZFaceField(grid)

    ρ(z) = 1 + (z + 1) / 2
    set!(ρu, (x, y, z) -> ρ(z) * (1 + x)) # ρ in at the west, 2ρ out at the east: net mass inflow -∫ρ dz = -5/4
    before = Array(interior(ρu))

    momentum = (; ρu, ρv, ρw)
    bt = initialize_boundary_transport(momentum)
    @test bt.total_area_pool_boundaries ≈ 2
    enforce_net_zero_transport!(momentum, bt)
    after = Array(interior(ρu))

    @test all(after[1, :, :] .- before[1, :, :] .≈ 5/8)
    @test all(after[N+1, :, :] .- before[N+1, :, :] .≈ -5/8)
    @test boundary_plane_transport(ρu, :west) ≈ boundary_plane_transport(ρu, :east)
end

function test_targeted_south_transport_achieved(arch, FT, ModelType, Scheme; N = 4)
    # v.south = targeted OBC, v.north = pool OBC
    # Exercises: apply_targeted_left_boundary_correction! for south,
    #            targeted boundary skipped in pool step for south,
    #            pool correction applied to north OBC
    grid = targeted_flux_grid(arch, FT; N, topology = (Bounded, Open, Bounded))
    Q_target = FT(0.5)
    v_bcs = FieldBoundaryConditions(
        south = NormalFlowBoundaryCondition(FT(1); scheme = Scheme(; inflow_timescale=1e-1, target_transport=Q_target)),
        north = NormalFlowBoundaryCondition(FT(1); scheme = Scheme(; inflow_timescale=1e-1))
    )
    model = make_targeted_flux_model(ModelType, grid, (; v=v_bcs))
    set!(model, v = (x, y, z) -> 1 + 1e-2 * rand())

    Δt = 0.1 * minimum_yspacing(grid) / 2
    run!(Simulation(model; stop_time=1, Δt, verbose=false))

    v = model.velocities.v
    south_flux = Field(Integral(view(v, :, 1, :), dims=(1, 3)))
    compute!(south_flux)
    @test Array(interior(south_flux))[1, 1, 1] ≈ Q_target atol = N^2 * eps(FT)
end

function test_targeted_east_with_west_pool(arch, FT, ModelType, Scheme; N = 4)
    # u.west = pool OBC, u.east = targeted OBC
    # Exercises: targeted boundary skipped in pool correction for east,
    #            pool correction applied to west OBC
    grid = targeted_flux_grid(arch, FT; N)
    Q_target = FT(0.5)
    u_bcs = FieldBoundaryConditions(
        west = NormalFlowBoundaryCondition(FT(1); scheme = Scheme(; inflow_timescale=1e-1)),
        east = NormalFlowBoundaryCondition(FT(1); scheme = Scheme(; inflow_timescale=1e-1, target_transport=Q_target))
    )
    model = make_targeted_flux_model(ModelType, grid, (; u=u_bcs))
    set!(model, u = (x, y, z) -> 1 + 1e-2 * rand())

    Δt = 0.1 * minimum_xspacing(grid) / 2
    run!(Simulation(model; stop_time=1, Δt, verbose=false))

    u = model.velocities.u
    east_flux = Field(Integral(view(u, u.grid.Nx + 1, :, :), dims=(2, 3)))
    compute!(east_flux)
    @test Array(interior(east_flux))[1, 1, 1] ≈ Q_target atol = N^2 * eps(FT)
end

function test_perturbation_advection_tracer_open_boundary_conditions(arch, FT)
    # Tracer (Center-located) radiation now lives on `Value` (with a `scheme`), so it is
    # filled through the standard value/gradient halo path rather than the open-velocity path.
    grid = RectilinearGrid(arch, FT; topology = (Open, Flat, Bounded),
                           size = (4, 4), x = (0, 4), z = (0, 4))

    Nx, Nz, Hx, Hz = grid.Nx, grid.Nz, grid.Hx, grid.Hz

    c̄ = 1   # prescribed exterior tracer value
    c₀ = 5  # uniform initial tracer value (interior and halos)

    east_halo(c)      = Array(view(parent(c), Nx + 1 + Hx, 1, Hz + 1))[]
    west_halo(c)      = Array(view(parent(c), Hx,          1, Hz + 1))[]  # boundary halo node (0) in x
    top_halo(c)       = Array(view(parent(c), Hx + 1, 1, Nz + 1 + Hz))[]
    bottom_halo(c)    = Array(view(parent(c), Hx + 1, 1, Hz))[]           # boundary halo node (0) in z
    first_interior(c) = Array(interior(c, 1, 1, 1))[]                     # must stay prognostic

    # Lateral boundaries: radiation must key off the sign of the boundary-normal flow,
    # not the tracer. A uniform flow makes one x-boundary inflow and the other outflow;
    # inflow relaxes instantly to c̄, outflow radiates and preserves the uniform c₀. The
    # relaxed/radiated value lands in the boundary halo, leaving the first interior cell prognostic.
    for U₀ in (-2, 2)
        scheme = PerturbationAdvection(inflow_timescale = 0, outflow_timescale = Inf)
        u_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(U₀),
                                        east = NormalFlowBoundaryCondition(U₀))
        c_bcs = FieldBoundaryConditions(west = ValueBoundaryCondition(c̄; scheme),
                                        east = ValueBoundaryCondition(c̄; scheme))

        model = HydrostaticFreeSurfaceModel(grid; tracers = :c, buoyancy = nothing,
                                            boundary_conditions = (u = u_bcs, c = c_bcs))

        set!(model, u = U₀, c = c₀)
        parent(model.tracers.c) .= c₀
        time_step!(model, 1e-2)

        c = model.tracers.c
        if U₀ < 0  # inflow at east, outflow at west
            @test east_halo(c) ≈ c̄
            @test west_halo(c) ≈ c₀
        else       # outflow at east, inflow at west
            @test east_halo(c) ≈ c₀
            @test west_halo(c) ≈ c̄
        end
    end

    # Vertical boundaries: in a quiescent column (w ≈ 0) with infinite timescales the
    # scheme freezes the boundary, so a uniform tracer stays uniform. This confirms the
    # top/bottom Center methods run the radiation scheme rather than falling back to a
    # plain prescribed-value condition (which would set the boundary to c̄).
    scheme = PerturbationAdvection(inflow_timescale = Inf, outflow_timescale = Inf)
    c_bcs = FieldBoundaryConditions(bottom = ValueBoundaryCondition(c̄; scheme),
                                    top    = ValueBoundaryCondition(c̄; scheme))
    w_bcs = FieldBoundaryConditions(bottom = NormalFlowBoundaryCondition(0),
                                    top    = NormalFlowBoundaryCondition(0))

    grid = RectilinearGrid(arch, FT; topology = (Bounded, Flat, Open),
                           size = (4, 4), x = (0, 4), z = (0, 4))
    model = NonhydrostaticModel(grid; tracers = :c, boundary_conditions = (c = c_bcs, w = w_bcs))

    set!(model, c = c₀)
    parent(model.tracers.c) .= c₀
    time_step!(model, 1e-2)

    c = model.tracers.c
    @test top_halo(c)       ≈ c₀
    @test bottom_halo(c)    ≈ c₀
    @test first_interior(c) ≈ c₀
end

function test_perturbation_advection_tracer_open_boundary_conditions_nonhydrostatic(arch, FT)
    # `NonhydrostaticModel` fills velocity + tracer halos together with `fill_normal_flow_bcs = false`,
    # which historically suppressed tracer open boundaries entirely (see #5646). Because tracer
    # radiation now lives on `Value` — ungated by `fill_normal_flow_bcs` — it fires during the regular
    # halo fill. This exercises that previously-broken path.
    grid = RectilinearGrid(arch, FT; topology = (Open, Flat, Bounded),
                           size = (4, 4), x = (0, 4), z = (0, 4))

    Nx, Hx, Hz = grid.Nx, grid.Hx, grid.Hz

    c̄ = 1   # prescribed exterior tracer value
    c₀ = 5  # uniform initial tracer value (interior and halos)

    east_halo(c) = Array(view(parent(c), Nx + 1 + Hx, 1, Hz + 1))[]
    west_halo(c) = Array(view(parent(c), Hx,          1, Hz + 1))[]  # boundary halo node (0) in x

    for U₀ in (-2, 2)
        scheme = PerturbationAdvection(inflow_timescale = 0, outflow_timescale = Inf)
        u_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(U₀),
                                        east = NormalFlowBoundaryCondition(U₀))
        c_bcs = FieldBoundaryConditions(west = ValueBoundaryCondition(c̄; scheme),
                                        east = ValueBoundaryCondition(c̄; scheme))

        model = NonhydrostaticModel(grid; tracers = :c,
                                    boundary_conditions = (u = u_bcs, c = c_bcs))

        set!(model, u = U₀, c = c₀)
        parent(model.tracers.c) .= c₀
        time_step!(model, 1e-2)

        c = model.tracers.c
        if U₀ < 0  # inflow at east, outflow at west
            @test east_halo(c) ≈ c̄
            @test west_halo(c) ≈ c₀
        else       # outflow at east, inflow at west
            @test east_halo(c) ≈ c₀
            @test west_halo(c) ≈ c̄
        end
    end
end

function test_perturbation_advection_tracer_left_boundary_fills_halo(arch, FT)
    # Center tracer open boundaries must fill the boundary *halo* node (0) and leave the first
    # interior cell (1) prognostic. On east/north/top the Face-velocity boundary index (N+1)
    # coincides with the Center halo index, which masked a west/south/bottom bug that wrote the
    # first interior cell instead of the halo. Pin the three left boundaries explicitly.
    Hx = Hy = Hz = 3

    c̄ = convert(FT, -1)          # inflow relaxes the boundary halo to this
    sentinel = convert(FT, 999)   # marks the first interior cell as prognostic
    scheme = PerturbationAdvection(inflow_timescale = 0, outflow_timescale = Inf)
    open_left = (Open, Closed)

    # (boundary, boundary-normal velocity, parent index of the boundary halo node, topology)
    cases = ((:west,   :u, (Hx,     Hy + 1, Hz + 1), (open_left, Bounded, Bounded)),
             (:south,  :v, (Hx + 1, Hy,     Hz + 1), (Bounded, open_left, Bounded)),
             (:bottom, :w, (Hx + 1, Hy + 1, Hz),     (Bounded, Bounded, open_left)))

    for (side, vel, halo_index, topology) in cases
        grid = RectilinearGrid(arch, FT; size = (4, 4, 4), extent = (1, 1, 1), topology, halo = (Hx, Hy, Hz))
        c_bcs   = FieldBoundaryConditions(; NamedTuple{(side,)}((ValueBoundaryCondition(c̄; scheme),))...)
        vel_bcs = FieldBoundaryConditions(; NamedTuple{(side,)}((NormalFlowBoundaryCondition(1),))...)
        model = NonhydrostaticModel(grid; tracers = :c,
                                    boundary_conditions = NamedTuple{(:c, vel)}((c_bcs, vel_bcs)))

        set!(model; NamedTuple{(vel,)}((1,))..., c = 0)
        view(interior(model.tracers.c), 1, 1, 1) .= sentinel
        cache_boundary_conditions!(model.tracers, model.clock, fields(model))
        step_boundary_conditions!(model.tracers, model.clock, fields(model), convert(FT, 1e-2))

        c = model.tracers.c
        @test Array(view(parent(c), halo_index...))[] ≈ c̄       # boundary halo node filled with the inflow value
        @test Array(interior(c, 1, 1, 1))[] == sentinel          # first interior cell left prognostic
    end
end

function test_perturbation_advection_tracer_radiation_formula(arch, FT)
    # Single-step check of the radiation formula at an outflow boundary:
    #   ψ_new = (ψᴮ + Ũ ψᴬ + ψ̄ τ̃) / (1 + τ̃ + Ũ),  Ũ = U Δt / Δx,  τ̃ = Δt / τ
    # with non-trivial ψᴮ ≠ ψᴬ, finite τ̃, and 0 < Ũ < 1 — a regime the uniform-interior
    # checks above never reach.
    grid = RectilinearGrid(arch, FT; topology = (Open, Flat, Bounded),
                           size = (4, 4), x = (0, 4), z = (0, 4))

    U = 1
    c̄ = convert(FT, 1//2)
    Δt = convert(FT, 1//2)
    outflow_timescale = convert(FT, 1)

    scheme = PerturbationAdvection(; inflow_timescale = 0, outflow_timescale)
    u_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(U),
                                    east = NormalFlowBoundaryCondition(U))
    c_bcs = FieldBoundaryConditions(east = ValueBoundaryCondition(c̄; scheme))

    model = HydrostaticFreeSurfaceModel(grid; tracers = :c, buoyancy = nothing,
                                        boundary_conditions = (u = u_bcs, c = c_bcs))

    ψᴬ = convert(FT, 2)
    ψᴮ = convert(FT, 3)
    set!(model, u = U, c = ψᴬ)
    Nx, Hx, Hz = grid.Nx, grid.Hx, grid.Hz
    parent(model.tracers.c)[Nx + 1 + Hx, :, :] .= ψᴮ

    Δx = minimum_xspacing(grid)
    Ũ = Δt / Δx * U
    τ̃ = Δt / outflow_timescale
    expected = (ψᴮ + Ũ * ψᴬ + c̄ * τ̃) / (1 + τ̃ + Ũ)

    # One step of the exterior state from the ψᴮ we just wrote, instead of advancing the model state
    cache_boundary_conditions!(model.tracers, model.clock, fields(model))
    step_boundary_conditions!(model.tracers, model.clock, fields(model), Δt)

    @test Array(parent(model.tracers.c))[Nx + 1 + Hx, 1, Hz + 1] ≈ expected
end

function test_nonhydrostatic_tracer_value_boundary_is_applied(arch, FT)
    # Tracer open boundaries are `Value` conditions, which are NOT gated by
    # `fill_normal_flow_bcs`, so they must still be applied during the single merged
    # velocity+tracer halo fill in the NonhydrostaticModel update_state! (#5646, now without
    # splitting the fill). Poke a sentinel into the east boundary halo and confirm the fill
    # overwrites it with the value-BC extrapolation during stepping.
    grid = RectilinearGrid(arch, FT; size = 16, x = (0, 1), topology = (Bounded, Flat, Flat), halo = 4)

    c̄ = -1
    c_bcs = FieldBoundaryConditions(west = ValueBoundaryCondition(c̄), east = ValueBoundaryCondition(c̄))

    model = NonhydrostaticModel(grid; tracers = :c, advection = Centered(order = 2),
                                boundary_conditions = (; c = c_bcs))
    set!(model, c = 0.5)

    east = grid.Hx + grid.Nx + 1  # parent index of the east boundary halo cell (Nx + 1)
    view(parent(model.tracers.c), east, 1, 1) .= 999
    time_step!(model, 1e-4)

    east_halo     = Array(view(parent(model.tracers.c), east, 1, 1))[]
    east_interior = Array(interior(model.tracers.c, grid.Nx, 1, 1))[]

    # A `Value` BC sets the east halo by linear extrapolation: c_halo = 2 c̄ - c_interior.
    @test east_halo ≈ 2c̄ - east_interior   # tracer Value BC applied during the merged fill
    @test east_halo != 999                  # sentinel was overwritten (the fill ran)
end

# The time stepper advances open-boundary states once per stage: updating the state or filling halos again changes nothing
function test_open_boundary_states_are_stepped_once_per_stage(arch, FT)
    grid = RectilinearGrid(arch, FT; size = (8, 4), x = (0, 1), z = (-1, 0), topology = (Open, Flat, Bounded))
    perturbation_advection = PerturbationAdvection(inflow_timescale = 1, outflow_timescale = 1)
    radiation = NormalRadiation(inflow_timescale = 1, outflow_timescale = 1)
    u_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(1; scheme = perturbation_advection),
                                    east = NormalFlowBoundaryCondition(1; scheme = perturbation_advection))
    c_bcs = FieldBoundaryConditions(west = ValueBoundaryCondition(0; scheme = radiation),
                                    east = ValueBoundaryCondition(0; scheme = radiation))

    model = NonhydrostaticModel(grid; tracers = :c, boundary_conditions = (u = u_bcs, c = c_bcs))
    set!(model, u = 1, c = (x, z) -> exp(-(x - 0.7)^2 / 0.01))

    for _ in 1:3
        time_step!(model, 0.01)
    end

    model_data(model) = map(field -> Array(parent(field)), fields(model))
    stepped = model_data(model)

    update_state!(model)
    fill_halo_regions!(merge(model.velocities, model.tracers), model.clock, fields(model))

    return model_data(model) == stepped
end

# The velocity normal to `side`, and the indices of the faces next to it and of the boundary faces in its interior
boundary_adjacent_mean_case(::West,   N) = :u, :west,   (2,      :, :), (1,     :, :)
boundary_adjacent_mean_case(::East,   N) = :u, :east,   (N,      :, :), (N + 1, :, :)
boundary_adjacent_mean_case(::South,  N) = :v, :south,  (:, 2,      :), (:, 1,     :)
boundary_adjacent_mean_case(::North,  N) = :v, :north,  (:, N,      :), (:, N + 1, :)
boundary_adjacent_mean_case(::Bottom, N) = :w, :bottom, (:, :, 2     ), (:, :, 1    )
boundary_adjacent_mean_case(::Top,    N) = :w, :top,    (:, :, N     ), (:, :, N + 1)

# A `BoundaryAdjacentMean` normal flow condition, updated by the model, holds the mean of the normal velocity on the
# faces next to its side, which halo fills impose on the boundary faces
function test_boundary_adjacent_mean(arch, side; N = 4)
    grid = RectilinearGrid(arch; size=(N, N, N), extent=(1, 1, 1), topology=(Bounded, Bounded, Bounded))
    name, side_name, adjacent, boundary = boundary_adjacent_mean_case(side, N)

    bam = BoundaryAdjacentMean(grid, side)
    bcs = FieldBoundaryConditions(; (side_name => NormalFlowBoundaryCondition(bam),)...)
    model = NonhydrostaticModel(grid; boundary_conditions = (; name => bcs))

    set!(model; (name => (x, y, z) -> 1 + x * y + y * z,)...)
    @test bam.value[] ≈ mean(Array(interior(model.velocities[name]))[adjacent...])

    fill_halo_regions!(model.velocities[name], model.clock, fields(model))
    @test all(Array(interior(model.velocities[name]))[boundary...] .== bam.value[])

    time_step!(model, 1e-3)
    @test bam.value[] ≈ mean(Array(interior(model.velocities[name]))[adjacent...])

    return nothing
end

function test_open_boundary_condition_mass_conservation(arch, FT, boundary_conditions; N = 8)
    grid = RectilinearGrid(arch, FT, size=(N, N, N), extent=(1, 1, 1),
                           topology=(Open, Bounded, Bounded))

    model = NonhydrostaticModel(grid; boundary_conditions, timestepper = :RungeKutta3)
    uᵢ(x, y, z) = 1 + 1e-2 * rand()
    set!(model, u = uᵢ)

    u, v, w = model.velocities
    Δt = 0.1 * minimum_zspacing(grid) / maximum(abs, u)
    simulation = Simulation(model; stop_time=1, Δt, verbose=false)

    δu = Field(∂x(u) + ∂y(v) + ∂z(w))
    ∫δu = Field(Integral(δu))

    run!(simulation)
    compute!(∫δu)
    @test (@allowscalar ∫δu[]) ≈ 0 atol=5*eps(FT)
end

test_boundary_conditions(C, FT, ArrayType) = (integer_bc(C, FT, ArrayType),
                                              float_bc(C, FT, ArrayType),
                                              irrational_bc(C, FT, ArrayType),
                                              array_bc(C, FT, ArrayType),
                                              simple_function_bc(C, FT, ArrayType),
                                              parameterized_function_bc(C, FT, ArrayType),
                                              field_dependent_function_bc(C, FT, ArrayType),
                                              parameterized_field_dependent_function_bc(C, FT, ArrayType),
                                              discrete_function_bc(C, FT, ArrayType),
                                              parameterized_discrete_function_bc(C, FT, ArrayType))

@testset "Boundary condition integration tests" begin
    @testset "Boundary condition regularization" begin
        FT = Float64
        arch = first(archs)

        grid = RectilinearGrid(arch, FT, size=(1, 1, 1), extent=(1, π, 42), topology=(Bounded, Bounded, Bounded))

        u_boundary_conditions = FieldBoundaryConditions(bottom = simple_function_bc(Value),
                                                        top    = simple_function_bc(Value),
                                                        north  = simple_function_bc(Value),
                                                        south  = simple_function_bc(Value),
                                                         east  = simple_function_bc(NormalFlow),
                                                         west  = simple_function_bc(NormalFlow))

        v_boundary_conditions = FieldBoundaryConditions(bottom = simple_function_bc(Value),
                                                        top    = simple_function_bc(Value),
                                                        north  = simple_function_bc(NormalFlow),
                                                        south  = simple_function_bc(NormalFlow),
                                                         east  = simple_function_bc(Value),
                                                         west  = simple_function_bc(Value))


        w_boundary_conditions = FieldBoundaryConditions(bottom = simple_function_bc(NormalFlow),
                                                        top    = simple_function_bc(NormalFlow),
                                                        north  = simple_function_bc(Value),
                                                        south  = simple_function_bc(Value),
                                                         east  = simple_function_bc(Value),
                                                         west  = simple_function_bc(Value))

        T_boundary_conditions = FieldBoundaryConditions(bottom = simple_function_bc(Value),
                                                        top    = simple_function_bc(Value),
                                                        north  = simple_function_bc(Value),
                                                        south  = simple_function_bc(Value),
                                                         east  = simple_function_bc(Value),
                                                         west  = simple_function_bc(Value))

        boundary_conditions = (u=u_boundary_conditions,
                               v=v_boundary_conditions,
                               w=w_boundary_conditions,
                               T=T_boundary_conditions)

        model = NonhydrostaticModel(grid; boundary_conditions, buoyancy = SeawaterBuoyancy(), tracers = (:T, :S))

        BN = BoundaryAdjacent
        @test location(model.velocities.u.boundary_conditions.bottom.condition) == (Face, Center, BN)
        @test location(model.velocities.u.boundary_conditions.top.condition)    == (Face, Center, BN)
        @test location(model.velocities.u.boundary_conditions.north.condition)  == (Face, BN, Center)
        @test location(model.velocities.u.boundary_conditions.south.condition)  == (Face, BN, Center)
        @test location(model.velocities.u.boundary_conditions.east.condition)   == (BN, Center, Center)
        @test location(model.velocities.u.boundary_conditions.west.condition)   == (BN, Center, Center)

        @test location(model.velocities.v.boundary_conditions.bottom.condition) == (Center, Face, BN)
        @test location(model.velocities.v.boundary_conditions.top.condition)    == (Center, Face, BN)
        @test location(model.velocities.v.boundary_conditions.north.condition)  == (Center, BN, Center)
        @test location(model.velocities.v.boundary_conditions.south.condition)  == (Center, BN, Center)
        @test location(model.velocities.v.boundary_conditions.east.condition)   == (BN, Face, Center)
        @test location(model.velocities.v.boundary_conditions.west.condition)   == (BN, Face, Center)

        @test location(model.velocities.w.boundary_conditions.bottom.condition) == (Center, Center, BN)
        @test location(model.velocities.w.boundary_conditions.top.condition)    == (Center, Center, BN)
        @test location(model.velocities.w.boundary_conditions.north.condition)  == (Center, BN, Face)
        @test location(model.velocities.w.boundary_conditions.south.condition)  == (Center, BN, Face)
        @test location(model.velocities.w.boundary_conditions.east.condition)   == (BN, Center, Face)
        @test location(model.velocities.w.boundary_conditions.west.condition)   == (BN, Center, Face)

        @test location(model.tracers.T.boundary_conditions.bottom.condition) == (Center, Center, BN)
        @test location(model.tracers.T.boundary_conditions.top.condition)    == (Center, Center, BN)
        @test location(model.tracers.T.boundary_conditions.north.condition)  == (Center, BN, Center)
        @test location(model.tracers.T.boundary_conditions.south.condition)  == (Center, BN, Center)
        @test location(model.tracers.T.boundary_conditions.east.condition)   == (BN, Center, Center)
        @test location(model.tracers.T.boundary_conditions.west.condition)   == (BN, Center, Center)
    end

    @testset "Boundary condition time-stepping works" begin
        for arch in archs, FT in (Float64,) #float_types

            topo = (Bounded, Bounded, Bounded)

            # The barotropic velocities of `SplitExplicitFreeSurface` make `model_fields` heterogeneous,
            # which used to break field-dependent boundary conditions on GPUs, see
            # https://github.com/CliMA/Oceananigans.jl/issues/4165
            free_surface = SplitExplicitFreeSurface(; substeps=10)

            @testset "$boundary_condition [$(summary(arch)), $FT]" for C in (Gradient, Flux, Value), boundary_condition in test_boundary_conditions(C, FT, array_type(arch))
                @test test_boundary_condition(arch, FT, NonhydrostaticModel, topo, :east, :T, boundary_condition)
                @test test_boundary_condition(arch, FT, NonhydrostaticModel, topo, :south, :T, boundary_condition)
                @test test_boundary_condition(arch, FT, NonhydrostaticModel, topo, :top, :T, boundary_condition)

                @test test_boundary_condition(arch, FT, HydrostaticFreeSurfaceModel, topo, :east, :T, boundary_condition; free_surface)
                @test test_boundary_condition(arch, FT, HydrostaticFreeSurfaceModel, topo, :south, :T, boundary_condition; free_surface)
                @test test_boundary_condition(arch, FT, HydrostaticFreeSurfaceModel, topo, :top, :T, boundary_condition; free_surface)
            end

            mixed = MixedBoundaryCondition(FT(1), FT(1))
            @test test_boundary_condition(arch, FT, NonhydrostaticModel, topo, :top, :T, mixed)
            @test test_boundary_condition(arch, FT, HydrostaticFreeSurfaceModel, topo, :top, :T, mixed; free_surface)

            for boundary_condition in test_boundary_conditions(NormalFlow, FT, array_type(arch))
                @test test_boundary_condition(arch, FT, NonhydrostaticModel, topo, :east, :u, boundary_condition)
                @test test_boundary_condition(arch, FT, NonhydrostaticModel, topo, :south, :v, boundary_condition)
                @test test_boundary_condition(arch, FT, NonhydrostaticModel, topo, :top, :w, boundary_condition)

                @test test_boundary_condition(arch, FT, HydrostaticFreeSurfaceModel, topo, :east, :u, boundary_condition; free_surface)
                @test test_boundary_condition(arch, FT, HydrostaticFreeSurfaceModel, topo, :south, :v, boundary_condition; free_surface)
            end
        end
    end

    @testset "Budgets with Flux boundary conditions [$(summary(arch))]" for arch in archs
        Lx = 0.3
        Ly = 0.4
        Lz = 0.5

        bottom(x, y) = 0
        ib = GridFittedBottom(bottom)
        grid_kw = (size = (2, 2, 2), x = (0, Lx), y = (0, Ly))

        rectilinear_grid(topology) = RectilinearGrid(arch; topology, z=(0, Lz), grid_kw...)
        immersed_rectilinear_grid(topology) = ImmersedBoundaryGrid(RectilinearGrid(arch; topology, z=(-Lz, Lz), grid_kw...), ib)
        immersed_active_rectilinear_grid(topology) = ImmersedBoundaryGrid(RectilinearGrid(arch; topology, z=(-Lz, Lz), grid_kw...), ib; active_cells_map = true)
        grids_to_test(topo) = [rectilinear_grid(topo), immersed_rectilinear_grid(topo), immersed_active_rectilinear_grid(topo)]

        for grid in grids_to_test((Periodic, Bounded, Bounded)), name in (:u, :c)
            bottom_side = grid isa ImmersedBoundaryGrid ? :immersed : :bottom
            @testset "[$(summary(grid)), $name, $side]" for (side, L) in zip((:north, :south, :top, bottom_side), (Ly, Ly, Lz, Lz))
                @test test_nonhydrostatic_flux_budget(grid, name, side, L)
            end
        end

        for grid in grids_to_test((Bounded, Periodic, Bounded)), name in (:v, :c)
            bottom_side = grid isa ImmersedBoundaryGrid ? :immersed : :bottom
            @testset "[$(summary(grid)), $name, $side]" for (side, L) in zip((:east, :west, :top, bottom_side), (Lx, Lx, Lz, Lz))
                @test test_nonhydrostatic_flux_budget(grid, name, side, L)
            end
        end

        # Omit ImmersedBoundaryGrid from vertically-periodic test
        grid = rectilinear_grid((Bounded, Bounded, Periodic))
        for name in (:w, :c)
            @testset "[$(summary(grid)), $name, $side]" for (side, L) in zip((:east, :west, :north, :south), (Lx, Lx, Ly, Ly))
                @test test_nonhydrostatic_flux_budget(grid, name, side, L)
            end
        end
    end

    @testset "Immersed boundary fluxes [$(summary(arch))]" for arch in archs
        @test immersed_coast_flux_budget(arch, Float64)
        @test immersed_value_flux_on_stretched_grid(arch, Float64)
    end

    @testset "Custom diffusivity boundary conditions [$(summary(arch)), $FT]" for arch in archs, FT in (Float64,) #float_types
        @test fluxes_with_diffusivity_boundary_conditions_are_correct(arch, FT)
    end

    @testset "Open boundary conditions [$(summary(arch)), $FT]" for arch in archs, FT in (Float64,) #float_types
        test_perturbation_advection_open_boundary_conditions(arch, FT)
        test_perturbation_advection_tracer_open_boundary_conditions(arch, FT)
        test_perturbation_advection_tracer_open_boundary_conditions_nonhydrostatic(arch, FT)
        test_perturbation_advection_tracer_left_boundary_fills_halo(arch, FT)
        test_perturbation_advection_tracer_radiation_formula(arch, FT)
        test_nonhydrostatic_tracer_value_boundary_is_applied(arch, FT)
        @test test_open_boundary_states_are_stepped_once_per_stage(arch, FT)

        # Only PerturbationAdvection NormalFlowBoundaryCondition
        U₀ = 1
        inflow_timescale = 1e-1
        outflow_timescale = Inf

        u_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(U₀; scheme = PerturbationAdvection(; inflow_timescale, outflow_timescale)),
                                        east = NormalFlowBoundaryCondition(U₀; scheme = PerturbationAdvection(; inflow_timescale, outflow_timescale)))
        boundary_conditions = (; u = u_bcs)
        test_open_boundary_condition_mass_conservation(arch, FT, boundary_conditions)

        @testset "Targeted open boundary transport with $(nameof(Scheme))" for Scheme in (PerturbationAdvection, NormalRadiation, ObliqueRadiation)
            test_target_transport_interface(arch, FT, Scheme)
            test_targeted_transport_achieved(arch, FT, NonhydrostaticModel, Scheme)
            test_targeted_transport_conservation(arch, FT, NonhydrostaticModel, Scheme)
            test_targeted_south_transport_achieved(arch, FT, NonhydrostaticModel, Scheme)
            test_targeted_east_with_west_pool(arch, FT, NonhydrostaticModel, Scheme)
        end

        test_zero_inflow_open_boundary_conserves_mass(arch, FT)
        test_fixed_imposed_velocity_open_boundary_conserves_mass(arch, FT)
        test_net_zero_transport_skips_immersed_faces(arch, FT)
        test_balanced_transport_boundaries(arch, FT)
        test_net_zero_transport_for_momentum(arch, FT)
    end

    @testset "BoundaryAdjacentMean normal flow [$(summary(arch)), $(nameof(typeof(side)))]" for arch in archs,
        side in (West(), East(), South(), North(), Bottom(), Top())

        test_boundary_adjacent_mean(arch, side)
    end

    @testset "FieldTimeSeries boundary conditions [$(summary(arch)), $FT]" for arch in archs, FT in (Float64,)
        topo = (Bounded, Bounded, Bounded)
        for C in (Flux, Value)
            bc = field_time_series_bc(C, FT, array_type(arch))
            @test test_boundary_condition(arch, FT, NonhydrostaticModel, topo, :top, :T, bc)
        end
    end

    @testset "FieldTimeSeries in boundary conditions are advanced in time [$(summary(arch))]" for arch in archs
        grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 1, 1))
        bare  = FieldTimeSeries{Center, Center, Nothing}(grid, [0.0, 1.0])
        param = FieldTimeSeries{Center, Center, Nothing}(grid, [0.0, 1.0])

        @inline ϕ_top(i, j, grid, clock, fields, p) = @inbounds p[i, j, 1, Time(clock.time)]

        bcs = (T = FieldBoundaryConditions(top = ValueBoundaryCondition(bare)),
               S = FieldBoundaryConditions(top = ValueBoundaryCondition(ϕ_top; discrete_form=true, parameters=param)))
        model = NonhydrostaticModel(grid; tracers=(:T, :S), boundary_conditions=bcs)

        collected = flattened_unique_values(extract_field_time_series(possible_field_time_series(model)))
        @test bare  ∈ collected
        @test param ∈ collected
    end

    @testset "Fields reduced in x and z read their y index on x and z boundaries [$(summary(arch))]" for arch in archs
        for Nz in (1, 5)
            Nx, Ny = 3, 4
            grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(1, 1, 1), topology=(Bounded, Bounded, Bounded))
            condition = Field{Nothing, Center, Nothing}(grid)
            set!(condition, identity)

            bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center());
                                          east = ValueBoundaryCondition(condition),
                                          top = ValueBoundaryCondition(condition))
            c = CenterField(grid; boundary_conditions=bcs)
            fill_halo_regions!(c)

            # The interior is zero, so the halo is twice the boundary value
            y = Array(interior(condition, 1, :, 1))
            c = on_architecture(CPU(), c)
            @test all(c[Nx+1, j, k] ≈ 2 * y[j] for j in 1:Ny, k in 1:Nz)
            @test all(c[i, j, Nz+1] ≈ 2 * y[j] for i in 1:Nx, j in 1:Ny)
        end
    end

    @testset "FieldTimeSeries reduced in x and z read their y index on x and z boundaries [$(summary(arch))]" for arch in archs
        for Nz in (1, 5)
            Nx, Ny = 3, 4
            grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(1, 1, 1), topology=(Bounded, Bounded, Bounded))
            times = [0.0, 1.0]
            series = FieldTimeSeries{Nothing, Center, Nothing}(grid, times)
            for n in eachindex(times)
                interior(series, 1, :, 1, n) .= on_architecture(arch, collect(1:Ny) .+ times[n])
            end

            bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center());
                                          east = ValueBoundaryCondition(series),
                                          top = ValueBoundaryCondition(series))
            c = CenterField(grid; boundary_conditions=bcs)
            @test series ∈ flattened_unique_values(extract_field_time_series(c.boundary_conditions))

            clock = Clock(time=0.5)
            fill_halo_regions!(c, clock, (; c))

            # The interior is zero, so the halo is twice the boundary value
            c = on_architecture(CPU(), c)
            @test all(c[Nx+1, j, k] ≈ 2 * (j + 0.5) for j in 1:Ny, k in 1:Nz)
            @test all(c[i, j, Nz+1] ≈ 2 * (j + 0.5) for i in 1:Nx, j in 1:Ny)
        end
    end

    # A condition reduced in every direction also matches the types reduced in x and z,
    # but holds one point, so it is read there on every boundary rather than at y index j.
    @testset "Fields and FieldTimeSeries reduced in every direction read their one point on x and z boundaries [$(summary(arch))]" for arch in archs
        for Nz in (1, 5)
            Nx, Ny = 3, 4
            grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(1, 1, 1), topology=(Bounded, Bounded, Bounded))

            condition = Field{Nothing, Nothing, Nothing}(grid)
            set!(condition, 3)

            times = [0.0, 1.0]
            series = FieldTimeSeries{Nothing, Nothing, Nothing}(grid, times)
            for n in eachindex(times)
                interior(series, 1, 1, 1, n) .= times[n] + 1
            end

            for (bc, value) in ((condition, 3), (series, 1.5))
                bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center());
                                              east = ValueBoundaryCondition(bc),
                                              top = ValueBoundaryCondition(bc))
                c = CenterField(grid; boundary_conditions=bcs)
                fill_halo_regions!(c, Clock(time=0.5), (; c))

                # The interior is zero, so the halo is twice the boundary value
                c = on_architecture(CPU(), c)
                @test all(c[Nx+1, j, k] ≈ 2value for j in 1:Ny, k in 1:Nz)
                @test all(c[i, j, Nz+1] ≈ 2value for i in 1:Nx, j in 1:Ny)
            end
        end
    end
end
