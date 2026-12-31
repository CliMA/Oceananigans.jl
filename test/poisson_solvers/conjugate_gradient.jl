include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))
include(joinpath(@__DIR__, "..", "setup", "dependencies_for_poisson_solvers.jl"))

using Oceananigans.Solvers: fft_poisson_solver, ConjugateGradientPoissonSolver, FourierTridiagonalPoissonSolver, DiagonallyDominantPreconditioner, ColumnwiseTridiagonalPreconditioner, iteration, VolumeInverseNorm,
                            ZeroMeanGaugeCondition, compute_symmetric_laplacian!, precondition!
using Oceananigans.Models.NonhydrostaticModels: compute_pressure_correction!, solve_for_pressure!
using Oceananigans.Operators: V⁻¹ᶜᶜᶜ
using Oceananigans.Grids: XYZRegularRG
using Oceananigans.ImmersedBoundaries: mask_immersed_field!
using LinearAlgebra: norm
using Random: seed!

topos_3d = [(Periodic, Bounded,  Bounded),
            (Bounded,  Periodic, Bounded),
            (Bounded,  Bounded,  Bounded),
            (Periodic, Periodic, Bounded)]

topos_2d = [(Flat,     Bounded,  Bounded),
            (Bounded,  Flat,     Bounded),
            (Flat,     Periodic, Bounded),
            (Periodic, Flat,     Bounded)]

topos = vcat(topos_3d, topos_2d)

function make_random_immersed_grid(grid)
    seed!(536)
    Lz = grid.Lz
    z_top = grid.z.cᵃᵃᶠ[grid.Nz+1]
    z_bottom = grid.z.cᵃᵃᶠ[1]

    random_bottom_topography(args...) = z_bottom + rand() * abs((z_top + z_bottom) / 2)
    return ImmersedBoundaryGrid(grid, GridFittedBottom(random_bottom_topography))
end

function compute_pressure_solution(grid)
    arch = architecture(grid)
    reltol = abstol = eps(eltype(grid))
    solver = ConjugateGradientPoissonSolver(grid; reltol, abstol, maxiter=Int(1e10))
    R, U = random_divergent_source_term(grid)

    p_bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center()))
    ϕ   = CenterField(grid, boundary_conditions=p_bcs)  # "kinematic pressure"
    ∇²ϕ = CenterField(grid, boundary_conditions=p_bcs)

    # Using Δt = 1 to avoid pressure rescaling
    solve_for_pressure!(ϕ, solver, nothing, U, 1)
    compute_∇²!(∇²ϕ, ϕ, arch, grid)
    return ϕ, ∇²ϕ, R
end

function test_conjugate_gradient_basic_functionality(grid, preconditioner)
    preconditioner_name = nameof(typeof(preconditioner))
    @info "  Unit testing ConjugateGradientPoissonSolver with $preconditioner_name..."

    # Test the preconditioner constructor
    solver = ConjugateGradientPoissonSolver(grid, preconditioner=preconditioner)
    pressure = CenterField(grid)
    @test_nowarn solve!(pressure, solver.conjugate_gradient_solver, solver.right_hand_side)

    # Should converge
    @test iteration(solver.conjugate_gradient_solver) <= solver.conjugate_gradient_solver.maxiter
end

function test_conjugate_gradient_partial_cell_bottom(underlying_grid, make_preconditioner)
    grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(-underlying_grid.Lz / 2))
    arch = architecture(grid)
    preconditioner = make_preconditioner(underlying_grid, grid)
    preconditioner_name = nameof(typeof(preconditioner))
    @info "  Testing CG solver with PartialCellBottom using $preconditioner_name..."

    reltol = abstol = eps(eltype(grid))
    maxiter = 10 * prod(size(grid))
    solver = ConjugateGradientPoissonSolver(grid; preconditioner, reltol, abstol, maxiter)
    R, U = random_divergent_source_term(grid)

    p_bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center()))
    ϕ   = CenterField(grid, boundary_conditions=p_bcs)
    ∇²ϕ = CenterField(grid, boundary_conditions=p_bcs)

    @test_nowarn solve_for_pressure!(ϕ, solver, nothing, U, 1)
    @test iteration(solver.conjugate_gradient_solver) <= solver.conjugate_gradient_solver.maxiter

    # The solution should be divergence-free: ∇²ϕ should recover the source term R
    compute_∇²!(∇²ϕ, ϕ, arch, grid)
    @test interior(∇²ϕ) ≈ interior(R)
end

# For ϕ nonzero in a single column, the preconditioner inverts V∇² within that column
function test_columnwise_tridiagonal_preconditioner(grid)
    i, j = grid.Nx ÷ 2, max(1, grid.Ny ÷ 2)
    ϕ = CenterField(grid)
    set!(ϕ, (args...) -> 1 + rand())
    mask_immersed_field!(ϕ)
    ϕᵢⱼ = zeros(eltype(grid), size(grid)...)
    ϕᵢⱼ[i, j, :] .= Array(interior(ϕ, i, j, :))
    set!(ϕ, ϕᵢⱼ)

    V∇²ϕ = CenterField(grid)
    compute_symmetric_laplacian!(V∇²ϕ, ϕ)

    p = CenterField(grid)
    precondition!(p, ColumnwiseTridiagonalPreconditioner(grid), V∇²ϕ)
    @test Array(interior(p, i, j, :)) ≈ ϕᵢⱼ[i, j, :] rtol=1e-5

    return nothing
end

function test_conjugate_gradient_default_constructor(arch)
    # Test default constructor with regular grid
    grid = RectilinearGrid(arch, size=(8, 8, 8), extent=(1, 1, 1))
    solver_default = ConjugateGradientPoissonSolver(grid)
    @test solver_default isa ConjugateGradientPoissonSolver

    # Test with immersed boundary grid (should use hybrid preconditioner by default)
    flat_bottom(x, y) = -0.8
    grid_immersed = ImmersedBoundaryGrid(grid, PartialCellBottom(flat_bottom))

    solver_immersed = ConjugateGradientPoissonSolver(grid_immersed)
    @test solver_immersed isa ConjugateGradientPoissonSolver

    # Test that both solvers can solve a simple problem
    for (solver, test_grid) in [(solver_default, grid), (solver_immersed, grid_immersed)]
        pressure = CenterField(test_grid)
        rhs = solver.right_hand_side

        fill!(pressure, 0.0)
        fill!(rhs, 0.0)

        # Set a simple source
        rhs[4, 4, 4] = 1.0

        # Should solve without errors
        @test_nowarn solve!(pressure, solver.conjugate_gradient_solver, rhs)

        # Should converge
        @test iteration(solver.conjugate_gradient_solver) > 0
        @test iteration(solver.conjugate_gradient_solver) <= solver.conjugate_gradient_solver.maxiter
    end
end

function test_conjugate_gradient_with_nonhydrostatic_model(grid, preconditioner)
    preconditioner_name = nameof(typeof(preconditioner))
    @info "  Testing CG solver integration with NonhydrostaticModel using $preconditioner_name..."
    seed!(198)  # For reproducible results

    # Create model with CG pressure solver using specified preconditioner
    pressure_solver = ConjugateGradientPoissonSolver(grid, preconditioner=preconditioner, maxiter=50)
    model = NonhydrostaticModel(grid; pressure_solver)

    @test model.pressure_solver isa ConjugateGradientPoissonSolver

    # Set up some initial conditions to create pressure solve need
    model.velocities.u[4, 4, 4] = 0.1
    model.velocities.v[4, 4, 4] = 0.05
    model.velocities.w[4, 4, 4] = -0.15

    # Store initial pressure (should be zero)
    initial_pressure = copy(Array(interior(model.pressures.pNHS)))
    initial_norm = norm(initial_pressure)
    @test initial_norm ≈ 0.0 atol=1e-15

    # Perform pressure correction (calls CG solver)
    Δt = 0.01
    compute_pressure_correction!(model, Δt)

    # Check results
    final_pressure = Array(interior(model.pressures.pNHS))
    final_norm = norm(final_pressure)
    iterations_first = iteration(model.pressure_solver.conjugate_gradient_solver)

    @test final_norm > 0  # Should have computed non-trivial pressure
    @test iterations_first > 0
    @test iterations_first <= 50  # Should converge within max iterations

    # Test second pressure solve (uses previous pressure as initial guess)
    model.velocities.u[2, 2, 2] = 0.12
    model.velocities.v[2, 2, 2] = 0.07
    model.velocities.w[2, 2, 2] = -0.19

    pressure_before_second = copy(Array(interior(model.pressures.pNHS)))
    pressure_before_norm = norm(pressure_before_second)
    @test pressure_before_norm > 0  # Should start with non-zero pressure from first solve

    # Perform second pressure correction
    compute_pressure_correction!(model, Δt)

    final_pressure_2 = Array(interior(model.pressures.pNHS))
    final_norm_2 = norm(final_pressure_2)
    iterations_second = iteration(model.pressure_solver.conjugate_gradient_solver)

    @test final_norm_2 > 0
    @test iterations_second > 0
    @test iterations_second <= 50

    @info "    $preconditioner_name convergence: first solve = $iterations_first iterations, second solve = $iterations_second iterations"
end

function test_conjugate_gradient_with_immersed_boundary_grid_and_flux_boundary_condition(underlying_grid, preconditioner)
    # See https://github.com/CliMA/Oceananigans.jl/issues/4603
    preconditioner_name = nameof(typeof(preconditioner))
    @info "  Testing CGSolver with ImmersedBoundaryGrid with a flux boundary condition using $preconditioner_name..."

    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(-0.5))
    model = NonhydrostaticModel(grid;
                                pressure_solver = ConjugateGradientPoissonSolver(grid),
                                boundary_conditions = (; u = FieldBoundaryConditions(top=FluxBoundaryCondition(1.0))))
    @test model.pressure_solver isa ConjugateGradientPoissonSolver

    time_step!(model, 1)
    @test norm(interior(model.velocities.u)) / grid.Nx < 1e2 # Test that u didn't blow up

    return nothing
end

function test_cgsolver_with_immersed_boundary_and_open_boundaries(underlying_grid, preconditioner, immersed_bottom)
    preconditioner_name = nameof(typeof(preconditioner))
    immersed_bottom_name = nameof(typeof(immersed_bottom))
    underlying_grid_name = underlying_grid isa XYZRegularRG ? "regular grid" : "stretched grid"
    @info "  Testing ConjugateGradientPoissonSolver + $preconditioner_name, on $underlying_grid_name with $immersed_bottom_name"
    seed!(198)  # For reproducible results

    grid = ImmersedBoundaryGrid(underlying_grid, immersed_bottom)
    cg_solver = ConjugateGradientPoissonSolver(grid, preconditioner=preconditioner, maxiter=100)
    @test cg_solver isa ConjugateGradientPoissonSolver

    # Test with open boundary conditions
    U = 1
    inflow_timescale = 1e-4
    outflow_timescale = Inf
    u_boundaries = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(U; scheme = PerturbationAdvection(; inflow_timescale, outflow_timescale)),
                                           east = NormalFlowBoundaryCondition(U; scheme = PerturbationAdvection(; inflow_timescale, outflow_timescale)))

    model = NonhydrostaticModel(grid;
                                boundary_conditions = (u = u_boundaries,),
                                pressure_solver = cg_solver,
                                advection = WENO(order=5))

    @test model.pressure_solver isa ConjugateGradientPoissonSolver

    u₀(x, y, z) = U + 1e-2 * rand()
    set!(model, u=u₀)

    @test norm(interior(model.velocities.u)) / grid.Nx < 1e2 # Test that u didn't blow up
    @test all(interior(model.pressures.pNHS, :, :, 1) .== 0) # Pressure is zero inside immersed boundary (assumes the bottommost Center is immersed)

    # Test that pressure correction works with immersed boundaries
    Δt = 0.1 * minimum_zspacing(grid) / abs(U)
    compute_pressure_correction!(model, Δt)

    final_pressure_norm = norm(Array(interior(model.pressures.pNHS)))
    iterations = iteration(model.pressure_solver.conjugate_gradient_solver)

    @test final_pressure_norm >= 0  # Norm should be non-negative
    @test iterations > 0
    @test iterations <= model.pressure_solver.conjugate_gradient_solver.maxiter  # Should converge within max iterations

    # Test that model can advance in time without blowing up
    @test_nowarn time_step!(model, Δt)
    @test norm(interior(model.velocities.u)) / grid.Nx < 1e2 # Test that u didn't blow up
    simulation = Simulation(model; Δt, stop_time=5, verbose=false)
    conjure_time_step_wizard!(simulation, IterationInterval(1), cfl = 0.1)
    run!(simulation)

    return norm(interior(model.velocities.u)) / grid.Nx < 1e2 # Test that u didn't blow up
end

function test_zero_mean_gauge_condition(arch)
    underlying_grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1), topology=(Periodic, Periodic, Bounded))
    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(-1/2))

    # The bottom half of the domain, k = 1, 2, is immersed
    gauge = ZeroMeanGaugeCondition(grid)
    @test gauge.number_of_active_cells == 4 * 4 * 2
    @test ConjugateGradientPoissonSolver(grid).conjugate_gradient_solver.enforce_gauge_condition! isa ZeroMeanGaugeCondition

    x = CenterField(grid)
    r = CenterField(grid)
    set!(x, (x, y, z) -> 1 + x + y^2 + z^3)
    set!(r, (x, y, z) -> 3 + sin(2π * x))

    active_x = Array(interior(x))[:, :, 3:4]
    active_r = Array(interior(r))[:, :, 3:4]

    gauge(x, r)

    gauged_x = Array(interior(x))
    gauged_r = Array(interior(r))

    @test all(gauged_x[:, :, 1:2] .== 0)
    @test all(gauged_r[:, :, 1:2] .== 0)
    @test gauged_x[:, :, 3:4] ≈ active_x .- mean(active_x)
    @test gauged_r[:, :, 3:4] ≈ active_r .- mean(active_r)

    return nothing
end

function test_free_surface_solution(arch)
    z = [-1 + (k / 8)^1.3 for k in 0:8]
    underlying_grid = RectilinearGrid(arch, size=(8, 8, 8), x=(0, 1), y=(0, 1), z=z, topology=(Periodic, Bounded, Bounded))
    bump(x, y) = -0.8 + 0.3 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.02)
    immersed_grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bump))

    u₀(x, y, z) = sin(2π * x) * y * (1 - y)
    maxiter = 100

    function free_surface_model(grid, pressure_solver)
        model = NonhydrostaticModel(grid; pressure_solver, free_surface=ImplicitFreeSurface(gravitational_acceleration=1))
        set!(model, u=u₀)
        time_step!(model, 0.01)
        return model
    end

    direct_model = free_surface_model(underlying_grid, nothing)

    preconditioner = FourierTridiagonalPoissonSolver(underlying_grid)
    solver = ConjugateGradientPoissonSolver(underlying_grid; preconditioner, reltol=1e-12, abstol=0, maxiter)
    cg_model = free_surface_model(underlying_grid, solver)

    @test iteration(cg_model.pressure_solver) < maxiter
    @test Array(interior(cg_model.velocities.w)) ≈ Array(interior(direct_model.velocities.w))
    @test Array(interior(cg_model.free_surface.displacement)) ≈ Array(interior(direct_model.free_surface.displacement))

    immersed_model = free_surface_model(immersed_grid, ConjugateGradientPoissonSolver(immersed_grid; maxiter))
    @test iteration(immersed_model.pressure_solver) < maxiter

    return nothing
end

function size_and_extent_from_topo(N, topo)
    contains_flat = any(t -> t == Flat, topo)
    if contains_flat
        return (; size=(N, N), extent=(1, 1))
    else
        return (; size=(N, N, N), extent=(1, 1, 1))
    end
end


function test_divergence_free_solution(arch, float_type, topos)
    for topo in topos
        @info "    Testing $topo topology on square grids [$(typeof(arch)), $float_type]..."
        for N in [7, 16]
            grid = make_random_immersed_grid(RectilinearGrid(arch, float_type, topology=topo; size_and_extent_from_topo(N, topo)...))
            ϕ, ∇²ϕ, R = compute_pressure_solution(grid)
            @test @allowscalar interior(∇²ϕ) ≈ interior(R)
            @test isapprox(sum(Float64, Array(interior(ϕ))) / conditional_length(ϕ), 0, atol=eps(eltype(grid)))
        end
    end
end

function test_divergence_free_solution_on_rectangular_grids(arch, topos)
    Ns = [11, 16]
    for topo in topos
        @info "    Testing $topo topology on rectangular grids with even and prime sizes [$(typeof(arch))]..."
        for Nx in Ns, Ny in Ns, Nz in Ns
            grid = make_random_immersed_grid(RectilinearGrid(arch, topology=topo, size=(Nx, Ny, Nz), extent=(1, 1, 1)))
            ϕ, ∇²ϕ, R = compute_pressure_solution(grid)
            @test @allowscalar interior(∇²ϕ) ≈ interior(R)
            @test isapprox(sum(Float64, Array(interior(ϕ))) / conditional_length(ϕ), 0, atol=eps(eltype(grid)))
        end
    end
end


@testset "Conjugate gradient Poisson solver" begin
    @info "Testing ConjugateGradientPoissonSolver..."
    for arch in archs
        @testset "Conjugate gradient solver default constructor behavior on [$arch]" begin
            @info "  Testing CG solver default constructor and hybrid behavior..."
            test_conjugate_gradient_default_constructor(arch)
        end

        for float_type in float_types
            @testset "Divergence-free solution on [$(typeof(arch)), $float_type]" begin
                @info "  Testing divergence-free solution [$(typeof(arch)), $float_type]..."
                test_divergence_free_solution(arch, float_type, topos)
            end
        end

        @testset "Divergence-free solution on rectangular grids [$(typeof(arch))]" begin
            @info "  Testing divergence-free solution on rectangular grids [$(typeof(arch))]..."
            test_divergence_free_solution_on_rectangular_grids(arch, topos_3d)
        end

        # Test more than one underlying_grid
        underlying_grids = Dict("regular grid"   => RectilinearGrid(arch, topology = (Bounded, Periodic, Bounded), size=(8, 4, 8), halo=(4, 4, 4), extent = (1, 1, 1)),
                                "stretched grid" => RectilinearGrid(arch, topology = (Bounded, Bounded, Bounded), size=(8, 4, 8), halo=(4, 4, 4),
                                                                    x = (0, 1), y = (0, 1), z = -1:0.125:0))

        for (underlying_grid_name, underlying_grid) in underlying_grids
            @testset "Conjugate gradient Poisson solver unit tests on a $underlying_grid_name [$(typeof(arch))]" begin
                test_conjugate_gradient_basic_functionality(underlying_grid, DiagonallyDominantPreconditioner(underlying_grid))
                test_conjugate_gradient_basic_functionality(underlying_grid, fft_poisson_solver(underlying_grid))
            end

            @testset "Conjugate gradient solver with NonhydrostaticModel on a $underlying_grid_name [$(typeof(arch))]" begin
                test_conjugate_gradient_with_nonhydrostatic_model(underlying_grid, DiagonallyDominantPreconditioner(underlying_grid))
                test_conjugate_gradient_with_nonhydrostatic_model(underlying_grid, fft_poisson_solver(underlying_grid))
            end

            @testset "Conjugate gradient solver with ImmersedBoundaryGrid on a $underlying_grid_name and flux boundary condition [$(typeof(arch))]" begin
                test_conjugate_gradient_with_immersed_boundary_grid_and_flux_boundary_condition(underlying_grid, DiagonallyDominantPreconditioner(underlying_grid))
                test_conjugate_gradient_with_immersed_boundary_grid_and_flux_boundary_condition(underlying_grid, fft_poisson_solver(underlying_grid))
            end
        end

        open_underlying_grids = Dict("regular grid"   => RectilinearGrid(arch, topology = (Open, Periodic, Bounded), size=(8, 4, 8), halo=(4, 4, 4), extent = (1, 1, 1)),
                                     "stretched grid" => RectilinearGrid(arch, topology = (Open, Bounded, Bounded), size=(8, 4, 8), halo=(4, 4, 4),
                                                                         x = (0, 1), y = (0, 1), z = -1:0.125:0))

        @testset "Conjugate gradient solver with ImmersedBoundaryGrid, a GridFittedBottom and open boundary conditions [$(typeof(arch))]" begin
            bottom = GridFittedBottom(-0.6)
            for (underlying_grid_name, underlying_grid) in open_underlying_grids
                @info "  Testing $underlying_grid_name with different bottom types and open boundary conditions [$(typeof(arch))]..."
                @test test_cgsolver_with_immersed_boundary_and_open_boundaries(underlying_grid, DiagonallyDominantPreconditioner(ImmersedBoundaryGrid(underlying_grid, bottom)), bottom)
                @test test_cgsolver_with_immersed_boundary_and_open_boundaries(underlying_grid, fft_poisson_solver(underlying_grid), bottom)
            end
        end

        @testset "Conjugate gradient solver with ImmersedBoundaryGrid, a PartialCellBottom and open boundary conditions [$(typeof(arch))]" begin
            bottom = PartialCellBottom(-0.5)
            for (underlying_grid_name, underlying_grid) in open_underlying_grids
                @test test_cgsolver_with_immersed_boundary_and_open_boundaries(underlying_grid, DiagonallyDominantPreconditioner(ImmersedBoundaryGrid(underlying_grid, bottom)), bottom)
                @test test_cgsolver_with_immersed_boundary_and_open_boundaries(underlying_grid, fft_poisson_solver(underlying_grid), bottom)
            end
        end

        @testset "Conjugate gradient solver with ImmersedBoundaryGrid, a sinusoidal GridFittedBottom and open boundary conditions [$(typeof(arch))]" begin
            sinusoidal_bottom(x, y) = -0.8 + 0.1 * sin(2π * x) * cos(2π * y)
            bottom = GridFittedBottom(sinusoidal_bottom)
            for (underlying_grid_name, underlying_grid) in open_underlying_grids
                @test test_cgsolver_with_immersed_boundary_and_open_boundaries(underlying_grid, DiagonallyDominantPreconditioner(ImmersedBoundaryGrid(underlying_grid, bottom)), bottom)
                @test test_cgsolver_with_immersed_boundary_and_open_boundaries(underlying_grid, fft_poisson_solver(underlying_grid), bottom)
            end
        end

        Nh, Nz = 8, 8
        Lh, Lz = 1, 1/8
        stretched_aniso_z = [-Lz * (1 - tanh(2k / Nz) / tanh(2)) for k in 0:Nz]
        anisotropic_grids = Dict(
            "regular grid"   => RectilinearGrid(arch, topology=(Periodic, Periodic, Bounded),
                                                size=(Nh, Nh, Nz), x=(0, Lh), y=(0, Lh), z=(-Lz, 0)),
            "stretched grid" => RectilinearGrid(arch, topology=(Bounded, Bounded, Bounded),
                                                size=(Nh, Nh, Nz), x=(0, Lh), y=(0, Lh), z=stretched_aniso_z))

        # (ug, g) -> preconditioner, given the underlying grid ug and the (possibly immersed) grid g
        preconditioner_builders = [(ug, g) -> DiagonallyDominantPreconditioner(g),
                                   (ug, g) -> fft_poisson_solver(ug),
                                   (ug, g) -> ColumnwiseTridiagonalPreconditioner(g)]

        @testset "Conjugate gradient solver on anisotropic grids [$(typeof(arch))]" begin
            for (underlying_grid_name, grid) in anisotropic_grids, make_preconditioner in preconditioner_builders
                @info "  Testing CG solver on anisotropic $underlying_grid_name [$(typeof(arch))]..."
                test_conjugate_gradient_basic_functionality(grid, make_preconditioner(grid, grid))
                test_conjugate_gradient_with_nonhydrostatic_model(grid, make_preconditioner(grid, grid))
            end
        end

        @testset "ColumnwiseTridiagonalPreconditioner inverts single columns [$(typeof(arch))]" begin
            z = [-1 + (k / 8)^1.3 for k in 0:8]
            three_dimensional_grid = RectilinearGrid(arch; size=(8, 8, 8), x=(0, 1), y=(0, 1), z, topology=(Periodic, Bounded, Bounded))
            two_dimensional_grid = RectilinearGrid(arch; size=(8, 8), x=(0, 1), z, topology=(Bounded, Flat, Bounded))
            single_periodic_cell_grid = RectilinearGrid(arch; size=(8, 1, 8), halo=(1, 1, 1), x=(0, 1), y=(0, 0.01), z, topology=(Bounded, Periodic, Bounded))
            test_columnwise_tridiagonal_preconditioner(ImmersedBoundaryGrid(three_dimensional_grid, PartialCellBottom((x, y) -> -0.7 + 0.2 * sin(2π * x) * y)))
            test_columnwise_tridiagonal_preconditioner(ImmersedBoundaryGrid(two_dimensional_grid, GridFittedBottom(x -> -0.7 + 0.2 * x)))
            test_columnwise_tridiagonal_preconditioner(single_periodic_cell_grid)
        end

        @testset "Conjugate gradient solver with a PartialCellBottom [$(typeof(arch))]" begin
            for (underlying_grid_name, underlying_grid) in anisotropic_grids, make_preconditioner in preconditioner_builders
                test_conjugate_gradient_partial_cell_bottom(underlying_grid, make_preconditioner)
            end
        end

        @testset "VolumeInverseNorm correctness [$(typeof(arch))]" begin
            grid = RectilinearGrid(arch; topology=(Periodic, Periodic, Bounded), size=(4, 4, 4), extent=(2, 3, 5))
            r = CenterField(grid)
            set!(r, (x, y, z) -> sin(x) * cos(y) * z)
            r_before = Array(interior(r))

            vin = VolumeInverseNorm(grid)
            computed = vin(r)

            @test Array(interior(r)) == r_before

            # Check norm value against manual computation
            expected = 0.0
            for k in 1:4, j in 1:4, i in 1:4
                v_inv = @allowscalar V⁻¹ᶜᶜᶜ(i, j, k, grid)
                expected += (r_before[i, j, k] * v_inv)^2
            end
            @test computed ≈ sqrt(expected) rtol=1e-10
        end

        @testset "Zero-mean gauge condition [$(typeof(arch))]" begin
            test_zero_mean_gauge_condition(arch)
        end

        @testset "Conjugate gradient solver with an implicit free surface [$(typeof(arch))]" begin
            test_free_surface_solution(arch)
        end

        @testset "PCG volume-independent convergence [$(typeof(arch))]" begin
            N = 8
            topo = (Periodic, Periodic, Bounded)
            z_stretched(L) = L .* [-1 + (tanh(2(k/N - 1)) + tanh(2)) / (2tanh(2)) for k in 0:N]
            Ls = [1, 1e-3, 1e4]

            for (grid_type, make_grid) in [
                ("uniform",   L -> RectilinearGrid(arch; topology=topo, size=(N, N, N), extent=(L, L, L))),
                ("stretched", L -> RectilinearGrid(arch; topology=topo, size=(N, N, N), x=(0, L), y=(0, L), z=z_stretched(L)))
            ]
                for L in Ls
                    grid = make_grid(L)
                    ibg = ImmersedBoundaryGrid(grid, GridFittedBottom(-L * 0.6))
                    solver = ConjugateGradientPoissonSolver(ibg; maxiter=5000)
                    vin = VolumeInverseNorm(ibg)

                    u, v, w = XFaceField(ibg), YFaceField(ibg), ZFaceField(ibg)
                    seed!(42)
                    set!(u, (x, y, z) -> rand())
                    set!(v, (x, y, z) -> rand())
                    set!(w, (x, y, z) -> rand())
                    fill_halo_regions!((u, v, w))

                    pressure = CenterField(ibg)
                    solve_for_pressure!(pressure, solver, nothing, (u=u, v=v, w=w), 1.0)

                    cgs = solver.conjugate_gradient_solver
                    initial_weighted_residual = vin(solver.right_hand_side)
                    final_weighted_residual = vin(cgs.residual)
                    tolerance = max(cgs.reltol * initial_weighted_residual, cgs.abstol)

                    @info "  PCG $grid_type convergence on $(typeof(arch))" L iteration=iteration(solver) initial_weighted_residual final_weighted_residual tolerance
                    @test final_weighted_residual ≤ tolerance
                end
            end
        end
    end
end
