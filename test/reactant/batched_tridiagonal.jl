include(joinpath(@__DIR__, "..", "setup", "reactant_test_utils.jl"))

using Oceananigans.Grids: XDirection, YDirection, ZDirection

solve_tridiagonal!(ϕ, solver, f) = (solve!(ϕ, solver, f); nothing)
factor_and_solve!(ϕ, solver, f) = (compute_factorization!(solver); solve!(ϕ, solver, f); nothing)

function cpu_and_reactant_solutions(direction; factorized = false, inactive_bottom_row = false, Nx = 3, Ny = 4, Nz = 5)
    a, b, c, f = rand(Nx, Ny, Nz), 3 .+ rand(Nx, Ny, Nz), rand(Nx, Ny, Nz), rand(Nx, Ny, Nz)
    if inactive_bottom_row
        b[:, :, 1] .= NaN
        f[:, :, 1] .= NaN
        a[:, :, 1] .= 0
        c[:, :, 1] .= 0
    end
    step! = factorized ? factor_and_solve! : solve_tridiagonal!

    return map((CPU(), ReactantState())) do arch
        to_architecture = arch isa CPU ? identity : Reactant.to_rarray
        grid = RectilinearGrid(arch; size = (Nx, Ny, Nz), extent = (1, 1, 1))
        a′, b′, c′ = to_architecture.((a, b, c))
        solver = BatchedTridiagonalSolver(grid; lower_diagonal = a′, diagonal = b′, upper_diagonal = c′,
                                          tridiagonal_direction = direction, factorized)
        ϕ, rhs = to_architecture(zeros(Nx, Ny, Nz)), to_architecture(f)
        if arch isa CPU
            step!(ϕ, solver, rhs)
        else
            compiled_step! = @compile compile_options=reactant_compile_options() step!(ϕ, solver, rhs)
            compiled_step!(ϕ, solver, rhs)
        end
        Array(ϕ)
    end
end

@testset "Batched tridiagonal solves under Reactant" begin
    for direction in (XDirection(), YDirection(), ZDirection()), factorized in (false, true)
        cpu, reactant = cpu_and_reactant_solutions(direction; factorized)
        @test reactant ≈ cpu
    end

    cpu, reactant = cpu_and_reactant_solutions(ZDirection(); inactive_bottom_row = true)
    @test all(isfinite, reactant[:, :, 2:end])
    @test reactant[:, :, 2:end] ≈ cpu[:, :, 2:end]
end
