module Solvers

using ..Architectures: AnyConcreteReactantArray
using Oceananigans: Oceananigans
using Oceananigans.Architectures: ReactantState
using Oceananigans.Grids: BoundaryTopology, Flat, Periodic, XDirection, YDirection, ZDirection
using Oceananigans.Solvers: BatchedTridiagonalSolver, dimension, get_coefficient, permute_index, unpermute_index
using Oceananigans.Utils: launch!
using KernelAbstractions: @kernel, @index
using Reactant: Reactant, @trace, TracedRArray

const AnyReactantArray = Union{AnyConcreteReactantArray, Reactant.AnyTracedRArray}
const ReactantAbstractFFTsExt = Base.get_extension(Reactant, :ReactantAbstractFFTsExt)

#####
##### FFTs: Periodic directions use them directly, and Bounded directions build DCTs from them,
##### as on the GPU (see `FFTBasedDCTArchitecture`)
#####

function Oceananigans.Solvers.plan_forward_transform(A::AnyReactantArray, ::Union{BoundaryTopology, Periodic}, dims, planner_flag=nothing)
    length(dims) == 0 && return nothing
    T = eltype(A)
    return ReactantAbstractFFTsExt.ReactantFFTInPlacePlan{T}(dims)
end

function Oceananigans.Solvers.plan_backward_transform(A::AnyReactantArray, ::Union{BoundaryTopology, Periodic}, dims, planner_flag=nothing)
    length(dims) == 0 && return nothing
    T = eltype(A)
    return ReactantAbstractFFTsExt.ReactantIFFTInPlacePlan{T}(dims)
end

Oceananigans.Solvers.plan_forward_transform(A::AnyReactantArray, ::Flat, args...) = nothing
Oceananigans.Solvers.plan_backward_transform(A::AnyReactantArray, ::Flat, args...) = nothing

#####
##### Complex-valued kernels with a computed store index or a complex `ifelse` cannot be raised yet
##### (Reactant.jl#3497, #3475), and raising is required for reverse-mode differentiation,
##### so these steps are array operations under Reactant.
#####

gather(A, indices, dim) = dim == 1 ? A[indices, :, :] : dim == 2 ? A[:, indices, :] : A[:, :, indices]

function Oceananigans.Solvers.permute_indices!(dst, src, ::ReactantState, grid, dim)
    N = size(src, dim)
    dst .= gather(src, [unpermute_index(i, N) for i in 1:N], dim)
    return nothing
end

function Oceananigans.Solvers.unpermute_indices!(dst, src, ::ReactantState, grid, dim)
    N = size(src, dim)
    dst .= gather(src, [permute_index(i, N) for i in 1:N], dim)
    return nothing
end

function Oceananigans.Solvers.spectral_poisson_solve!(ϕc, b, λx, λy, λz, m, ::ReactantState, grid)
    denominator = λx .+ λy .+ λz .- m
    ϕc .= ifelse.(denominator .== 0, zero(eltype(ϕc)), .- b ./ denominator)
    return nothing
end

#####
##### Batched tridiagonal solves. Raising the per-column kernels unrolls their loop over levels (#6719),
##### so under tracing the elimination runs on whole slabs of levels, one `while` loop per sweep.
#####

const TracedTridiagonalSolver = BatchedTridiagonalSolver{<:Any, <:Any, <:Any, <:TracedRArray}

# Level `n` of every system: the slab with index `n` in the direction of the systems
function slab(x, n, direction)
    d = dimension(direction)
    return Reactant.Ops.dynamic_slice(x, [m == d ? n : 1 for m in 1:3], [m == d ? 1 : size(x, m) for m in 1:3])
end

function set_slab!(x, xⁿ, n, direction)
    start = [m == dimension(direction) ? n : 1 for m in 1:3]
    x .= Reactant.Ops.dynamic_update_slice(x, Reactant.unwrapped_eltype(x).(xⁿ), start)
    return nothing
end

# `masked_multiply` with `ifelse`, since a product with a traced `false` is not a strong zero
@inline off_diagonal_multiply(::ZDirection, x, y) = ifelse(x != 0, x * y, zero(x * y))
@inline off_diagonal_multiply(direction, x, y) = x * y

# The off-diagonals have N - 1 entries per system; level N of `A` and `C` is never read
@inline clamped_index(i, j, k, m, ::XDirection) = (min(i, m), j, k)
@inline clamped_index(i, j, k, m, ::YDirection) = (i, min(j, m), k)
@inline clamped_index(i, j, k, m, ::ZDirection) = (i, j, min(k, m))

@kernel function _evaluate_diagonals!(A, B, C, a, b, c, grid, p, args, direction, N)
    i, j, k = @index(Global, NTuple)
    i⁻, j⁻, k⁻ = clamped_index(i, j, k, max(N - 1, 1), direction)
    @inbounds begin
        A[i, j, k] = get_coefficient(i⁻, j⁻, k⁻, grid, a, p, direction, args...)
        B[i, j, k] = get_coefficient(i, j, k, grid, b, p, direction, args...)
        C[i, j, k] = get_coefficient(i⁻, j⁻, k⁻, grid, c, p, direction, args...)
    end
end

@kernel function _evaluate_right_hand_side!(F, f, grid, p, args, direction)
    i, j, k = @index(Global, NTuple)
    @inbounds F[i, j, k] = get_coefficient(i, j, k, grid, f, p, direction, args...)
end

@kernel function _copy_solution!(ϕ, Φ)
    i, j, k = @index(Global, NTuple)
    @inbounds ϕ[i, j, k] = Φ[i, j, k]
end

# The pivots `β` and elimination ratios `t` from the diagonals, level by level
function factor!(β, t, A, B, C, direction, N)
    multiply(x, y) = off_diagonal_multiply(direction, x, y)
    set_slab!(β, slab(B, 1, direction), 1, direction)
    @trace track_numbers = false for n in 2:N
        set_slab!(t, slab(C, n - 1, direction) ./ slab(β, n - 1, direction), n, direction)
        set_slab!(β, slab(B, n, direction) .- multiply.(slab(A, n - 1, direction), slab(t, n, direction)), n, direction)
    end
    return nothing
end

# Forward and back substitution; `Φ` holds the right-hand side on entry and the solution on return
function substitute!(Φ, β, t, A, direction, N)
    multiply(x, y) = off_diagonal_multiply(direction, x, y)
    ε = 10 * eps(real(Reactant.unwrapped_eltype(Φ)))
    set_slab!(Φ, slab(Φ, 1, direction) ./ slab(β, 1, direction), 1, direction)
    @trace track_numbers = false for n in 2:N
        fⁿ, βⁿ = slab(Φ, n, direction), slab(β, n, direction)
        ϕ★ = (fⁿ .- multiply.(slab(A, n - 1, direction), slab(Φ, n - 1, direction))) ./ βⁿ
        # keep the right-hand side where the system is not definitely diagonally dominant
        set_slab!(Φ, ifelse.(abs.(βⁿ) .> ε, ϕ★, fⁿ), n, direction)
    end
    @trace track_numbers = false for m in 1:(N - 1)
        n = N - m
        set_slab!(Φ, slab(Φ, n, direction) .- multiply.(slab(t, n + 1, direction), slab(Φ, n + 1, direction)), n, direction)
    end
    return nothing
end

function factor_diagonals!(β, A, solver, args)
    grid, t, direction = solver.grid, solver.t, solver.tridiagonal_direction
    N = size(grid, dimension(direction))
    B, C = similar(t), similar(t)
    launch!(grid.architecture, grid, :xyz, _evaluate_diagonals!, A, B, C, solver.a, solver.b, solver.c,
            grid, solver.parameters, Tuple(args), direction, N)
    factor!(β, t, A, B, C, direction, N)
    return nothing
end

function Oceananigans.Solvers.compute_factorization!(solver::TracedTridiagonalSolver, args...)
    factor_diagonals!(solver.factors.β, solver.factors.a, solver, args)
    return nothing
end

function Oceananigans.Solvers.solve!(ϕ, solver::TracedTridiagonalSolver, rhs, args...)
    grid, t, direction = solver.grid, solver.t, solver.tridiagonal_direction
    if isnothing(solver.factors)
        A, β = similar(t), similar(t)
        factor_diagonals!(β, A, solver, args)
    else
        A, β = solver.factors.a, solver.factors.β
    end
    # `rhs` is read in full before `ϕ` is written, so it may be `ϕ`
    Φ = similar(t, Reactant.unwrapped_eltype(ϕ))
    launch!(grid.architecture, grid, :xyz, _evaluate_right_hand_side!, Φ, rhs, grid, solver.parameters, Tuple(args), direction)
    substitute!(Φ, β, t, A, direction, size(grid, dimension(direction)))
    launch!(grid.architecture, grid, :xyz, _copy_solution!, ϕ, Φ)
    return nothing
end

end # module
