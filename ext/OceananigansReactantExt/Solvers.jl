module Solvers

using ..Architectures: AnyConcreteReactantArray
using Oceananigans: Oceananigans
using Oceananigans.Architectures: ReactantState
using Oceananigans.Grids: BoundaryTopology, Flat, Periodic
using Oceananigans.Solvers: BatchedTridiagonalSolver, dimension, get_coefficient, permute_index, unpermute_index
using Oceananigans.Utils: launch!
using KernelAbstractions: @kernel, @index
using Reactant: Reactant, TracedRArray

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
##### Batched tridiagonal solves: one `Reactant.Ops.tridiagonal_solve` for all systems
#####

const TracedTridiagonalSolver = BatchedTridiagonalSolver{<:Any, <:Any, <:Any, <:TracedRArray}

# `A` and `C` hold the off-diagonals of rows 1 to N - 1, `ℓ` clamps their index to those rows
@kernel function _evaluate_diagonals!(A, B, C, a, b, c, grid, p, args, direction, ℓ)
    i, j, k = @index(Global, NTuple)
    i⁻, j⁻, k⁻ = min(i, ℓ[1]), min(j, ℓ[2]), min(k, ℓ[3])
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

function evaluate_diagonals!(A, B, C, solver, args)
    grid, direction = solver.grid, solver.tridiagonal_direction
    d = dimension(direction)
    ℓ = ntuple(m -> m == d ? max(size(grid, d) - 1, 1) : size(grid, m), 3)
    launch!(grid.architecture, grid, :xyz, _evaluate_diagonals!, A, B, C, solver.a, solver.b, solver.c,
            grid, solver.parameters, Tuple(args), direction, ℓ)
    return nothing
end

# The factorization stores the evaluated diagonals: `A` in `factors.a`, `B` in `factors.β` and `C` in `t`
function Oceananigans.Solvers.compute_factorization!(solver::TracedTridiagonalSolver, args...)
    evaluate_diagonals!(solver.factors.a, solver.factors.β, solver.t, solver, args)
    return nothing
end

function Oceananigans.Solvers.solve!(ϕ, solver::TracedTridiagonalSolver, rhs, args...)
    grid, t, direction = solver.grid, solver.t, solver.tridiagonal_direction
    if isnothing(solver.factors)
        A, B, C = similar(t), similar(t), similar(t)
        evaluate_diagonals!(A, B, C, solver, args)
    else
        A, B, C = solver.factors.a, solver.factors.β, t
    end

    T = Reactant.unwrapped_eltype(ϕ)
    F = similar(t, T)
    launch!(grid.architecture, grid, :xyz, _evaluate_right_hand_side!, F, rhs, grid, solver.parameters, Tuple(args), direction)

    # `Reactant.Ops.tridiagonal_solve` solves along the last dimension
    permutation = ((2, 3, 1), (1, 3, 2), (1, 2, 3))[dimension(direction)]
    A, B, C, F = (T.(permutedims(x, permutation)) for x in (A, B, C, F))
    N = size(F, 3)
    dl = cat(zero(A[:, :, 1:1]), A[:, :, 1:(N - 1)]; dims = 3)
    du = cat(C[:, :, 1:(N - 1)], zero(C[:, :, 1:1]); dims = 3)

    # Decoupled rows with NaN, such as inactive cells of immersed columns, are solved as 1 ⋅ ϕ = 0
    inactive = iszero.(dl) .& iszero.(du) .& .!(isfinite.(B) .& isfinite.(F))
    d = ifelse.(inactive, one(T), B)
    f = ifelse.(inactive, zero(T), F)

    X, _ = Reactant.Ops.tridiagonal_solve(dl, d, du, Reactant.Ops.reshape(f, size(f)..., 1))
    Φ = permutedims(Reactant.Ops.reshape(X, size(f)...), invperm(permutation))
    launch!(grid.architecture, grid, :xyz, _copy_solution!, ϕ, Φ)
    return nothing
end

end # module
