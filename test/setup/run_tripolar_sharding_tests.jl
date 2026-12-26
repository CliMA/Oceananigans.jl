# Virtual CPU devices, one process. The device count must be set before Reactant starts.
ENV["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

using Reactant, CUDA, Enzyme, Oceananigans, Test
using KernelAbstractions: @kernel, @index
using Oceananigans.Advection: RecomputedFluxes, StoredFluxes
using Oceananigans.Architectures: ReactantState, architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: MutableVerticalDiscretization, ZDirection, topology
using Oceananigans.Models.HydrostaticFreeSurfaceModels: prepare_advection
using Oceananigans.Solvers: BatchedTridiagonalSolver, solve!
using Oceananigans.TimeSteppers: time_step!, first_time_step!
using Oceananigans.Utils: NormalDivision, launch!
using Reactant: @trace

Reactant.set_default_backend("cpu")

const OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)
const compile_options = OceananigansReactantExt.reactant_compile_options(Distributed(ReactantState(); partition = Partition(2, 2)))

distinct_shards(array) = length(unique(array.sharding.device_to_array_slices))

# Land around the two poles of the grid and in the southernmost rows, and a ridge that crosses the fold
near(λ, φ, λ₀, φ₀) = sind(φ) * sind(φ₀) + cosd(φ) * cosd(φ₀) * cosd(λ - λ₀) > cosd(8)
bottom_height(λ, φ) = φ < -72 || near(λ, φ, 70, 55) || near(λ, φ, 250, 55) ? 100 : -1000 + 500 * exp(-(φ - 85)^2 / 50)

function tripolar_model(arch, z; size = (40, 40, 4), halo = (4, 4, 4), momentum_advection = VectorInvariant(), tracer_advection = Centered())
    grid = TripolarGrid(arch; size, halo, z)
    grid = ImmersedBoundaryGrid(grid, GridFittedBottom(bottom_height))
    return HydrostaticFreeSurfaceModel(grid;
                                       free_surface = SplitExplicitFreeSurface(grid; substeps = 10),
                                       tracers = (:b, :c), buoyancy = BuoyancyTracer(),
                                       momentum_advection, tracer_advection,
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

function test_compiled_tripolar(arch, z; kw...)
    serial = tripolar_model(CPU(), z; kw...)
    sharded = tripolar_model(arch, z; kw...)
    @test topology(sharded.grid) == topology(serial.grid)

    set!(serial, u = (λ, φ, z) -> sind(2λ) * cosd(φ) / 10, v = (λ, φ, z) -> cosd(λ) * cosd(φ) / 10,
         b = (λ, φ, z) -> 1e-5 * z + 1e-3 * sind(φ)^2, c = (λ, φ, z) -> sind(λ) * cosd(φ), η = (λ, φ, z) -> cosd(λ) * cosd(φ) / 10)
    initial = map(field -> Array(parent(field)), prognostic_fields(serial))
    foreach((a, b) -> copyto!(parent(b), a), initial, prognostic_fields(sharded))
    copy_scaling!(sharded.grid.z, serial.grid.z)

    Δt = 300
    compile_options = OceananigansReactantExt.reactant_compile_options(arch)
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
        arch isa Distributed && @test distinct_shards(parent(b)) == 4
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
    @test !occursin(r" (all-gather|all-to-all|all-reduce)(-start)?\(", hlo)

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

# The coefficients of a vertical system read a neighbor in both horizontal directions. The interior and the arrays with halos are split
# at different columns in a direction with four devices, and a sweep must not exchange the columns in between once for each level.
struct Lower end
struct Upper end
struct Main end
@inline Oceananigans.Solvers.get_coefficient(i, j, k, grid, ::Lower, p, ::ZDirection, κ) = @inbounds - (κ[i, j, k] + κ[i-1, j, k])
@inline Oceananigans.Solvers.get_coefficient(i, j, k, grid, ::Upper, p, ::ZDirection, κ) = @inbounds - (κ[i, j, k] + κ[i, j-1, k])
@inline Oceananigans.Solvers.get_coefficient(i, j, k, grid, ::Main, p, ::ZDirection, κ) = @inbounds 5 + κ[i-1, j, k] + κ[i, j-1, k]

function vertical_system(arch, Nz)
    grid = RectilinearGrid(arch; size = (56, 56, Nz), halo = (4, 4, 4), extent = (1, 1, 1), topology = (Periodic, Periodic, Bounded))
    solver = BatchedTridiagonalSolver(grid; lower_diagonal = Lower(), diagonal = Main(), upper_diagonal = Upper())
    return solver, CenterField(grid), CenterField(grid)
end

# The coefficients of the second system read the solution of the first, as the drag on `v` reads `u`
solve_in_place!(solver, ϕ, κ) = (solve!(ϕ, solver, ϕ, κ); nothing)
solve_in_place!(solver, ϕ, κ, ψ) = (solve_in_place!(solver, ψ, κ); solve_in_place!(solver, ϕ, ψ))

reactant_architecture(::Nothing) = ReactantState()
reactant_architecture(partition) = Distributed(ReactantState(); partition)

function test_vertical_solve(partition, Nz, solves)
    serial, sharded = map((CPU(), reactant_architecture(partition))) do arch
        solver, ϕ, κ = vertical_system(arch, Nz)
        solves == 1 ? (solver, ϕ, κ) : (solver, ϕ, κ, CenterField(solver.grid))
    end
    random(scale) = [scale * abs(sin(i + 7j + 31k)) for i in 1:64, j in 1:64, k in 1:Nz+8]
    values = (random(3), random(1), random(2))
    for system in (serial, sharded), (field, a) in zip(system[2:end], values)
        copyto!(parent(field), a)
    end

    compiled_solve! = @compile compile_options = compile_options solve_in_place!(sharded...)
    hlo = string(first(Reactant.XLA.get_hlo_modules(compiled_solve!.exec)))
    @test !occursin(r" (all-gather|all-to-all|all-reduce)(-start)?\(", hlo)

    solve_in_place!(serial...)
    compiled_solve!(sharded...)
    ϕ = Array(parent(sharded[2]))
    isnothing(partition) || @test distinct_shards(parent(sharded[2])) == 4
    @test parent(serial[2]) != values[1]
    @test relative_error(ϕ, parent(serial[2])) < 1e-14   # the halos included, which the solve leaves as they are
    return count(r" collective-permute(-start)?\(", hlo)
end

# The sum of the solution times `w`, for the right-hand side `r` and the coefficients of `κ`
function weighted_solution(ϕ, solver, κ, r, w)
    copyto!(parent(ϕ), parent(r))
    solve!(ϕ, solver, ϕ, κ)
    return sum(parent(ϕ) .* parent(w))
end

function gradient_of_solution!(dκ, dr, ϕ, dϕ, solver, κ, r, w)
    Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.Reverse), weighted_solution, Enzyme.Active, Enzyme.Duplicated(ϕ, dϕ),
                    Enzyme.Const(solver), Enzyme.Duplicated(κ, dκ), Enzyme.Duplicated(r, dr), Enzyme.Const(w))
    return nothing
end

# Reverse mode against centered differences of the serial solve, along one direction in `κ` and one in `r`
function test_vertical_solve_gradient(partition, Nz)
    serial_solver, serial_ϕ, serial_κ = vertical_system(CPU(), Nz)
    solver, ϕ, κ = vertical_system(reactant_architecture(partition), Nz)
    pattern(a, b, c) = [sin(a * i + b * j + c * k) for i in 1:64, j in 1:64, k in 1:Nz+8]
    κ₀, r₀, w₀, δκ, δr = abs.(pattern(1, 7, 31)), pattern(3, 5, 11), pattern(2, 13, 17), pattern(5, 3, 19), pattern(7, 2, 23)
    r, w, dκ, dr, dϕ = (CenterField(solver.grid) for _ in 1:5)
    foreach((field, a) -> copyto!(parent(field), a), (κ, r, w), (κ₀, r₀, w₀))

    compiled_gradient! = @compile compile_options = compile_options gradient_of_solution!(dκ, dr, ϕ, dϕ, solver, κ, r, w)
    hlo = string(first(Reactant.XLA.get_hlo_modules(compiled_gradient!.exec)))
    @test !occursin(r" (all-gather|all-to-all)(-start)?\(", hlo)
    compiled_gradient!(dκ, dr, ϕ, dϕ, solver, κ, r, w)

    serial_r, serial_w = CenterField(serial_solver.grid), CenterField(serial_solver.grid)
    copyto!(parent(serial_w), w₀)
    function serial_weighted_solution(ε_κ, ε_r)
        copyto!(parent(serial_κ), κ₀ .+ ε_κ .* δκ)
        copyto!(parent(serial_r), r₀ .+ ε_r .* δr)
        return weighted_solution(serial_ϕ, serial_solver, serial_κ, serial_r, serial_w)
    end
    ε = 1e-5
    κ_difference = (serial_weighted_solution(ε, 0) - serial_weighted_solution(-ε, 0)) / 2ε
    r_difference = (serial_weighted_solution(0, ε) - serial_weighted_solution(0, -ε)) / 2ε
    κ_slope, r_slope = sum(Array(parent(dκ)) .* δκ), sum(Array(parent(dr)) .* δr)
    @info "Slopes of a vertical solve: reverse mode, centered differences" partition κ_slope κ_difference r_slope r_difference
    @test abs(κ_difference) > 1e-3
    @test abs(r_difference) > 1e-3
    @test κ_slope ≈ κ_difference rtol = 1e-6
    @test r_slope ≈ r_difference rtol = 1e-6
    return count(r" collective-permute(-start)?\(", hlo)
end

@testset "Vertical solves of a grid split by $partition" for partition in (nothing, Partition(2, 2), Partition(4, 1), Partition(1, 4))
    for solves in (1, 2)
        permutes = [test_vertical_solve(partition, Nz, solves) for Nz in (8, 24)]
        @info "Collective permutes of vertical solves with 8 and 24 levels" partition solves permutes
        @test permutes[1] == permutes[2]
    end
end

@testset "Reverse mode of vertical solves of a grid split by $partition" for partition in (nothing, Partition(2, 2), Partition(1, 4))
    permutes = [test_vertical_solve_gradient(partition, Nz) for Nz in (8, 24)]
    @info "Collective permutes of the gradient of a vertical solve with 8 and 24 levels" partition permutes
    @test permutes[1] == permutes[2]
end

# Compiled solves take the path above, on one device and on several
@testset "Which vertical solves are replaced" begin
    extension = Base.get_extension(Oceananigans, :OceananigansReactantExt)
    replaced(arch) = first(vertical_system(arch, 8)) isa extension.Solvers.ColumnSolver
    @test !replaced(CPU())
    @test replaced(ReactantState())
    @test replaced(Distributed(ReactantState(); partition = Partition(2, 2)))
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
            test_compiled_tripolar(Distributed(ReactantState(); partition), z)
        end
    end
end

# The tendencies of a compiled model with WENO advection are computed from stored fluxes and differences
@testset "WENO advection on a compiled TripolarGrid" begin
    weno = (size = (38, 38, 4), halo = (5, 5, 4),
            momentum_advection = WENOVectorInvariant(order = 5, weight_computation = NormalDivision),
            tracer_advection = WENO(order = 5, weight_computation = NormalDivision))
    z = MutableVerticalDiscretization(collect(range(-1000, 0, length = 5)))
    for arch in (Distributed(ReactantState(); partition = Partition(2, 2)), ReactantState())
        test_compiled_tripolar(arch, z; weno...)
        # The bounds cut into the initial range of `c`, so that the limiter acts
        for limited_fluxes in (RecomputedFluxes(), StoredFluxes())
            bounded = WENO(order = 5, bounds = (-1/2, 1/2), weight_computation = NormalDivision; limited_fluxes)
            test_compiled_tripolar(arch, z; weno..., tracer_advection = (b = weno.tracer_advection, c = bounded))
        end
    end

    stores_operands(arch) = (model = tripolar_model(arch, z; weno...); prepare_advection(model.advection.momentum, model.grid, model) !== model.advection.momentum)
    @test !stores_operands(CPU())
    @test stores_operands(ReactantState())
end
