module Solvers

using KernelAbstractions: @index, @kernel

using ..Architectures: AnyConcreteReactantArray, device_mesh, horizontal_axes
using ..Grids: ShardedGrid
using ..MultiRegion: pinned
using Oceananigans: Oceananigans
using Oceananigans.Architectures: ReactantState, architecture
using Oceananigans.Fields: Field
using Oceananigans.Grids: BoundaryTopology, Flat, Periodic, ZDirection, halo_size
using Oceananigans.Solvers: BatchedTridiagonalSolver, get_coefficient, permute_index, solve_batched_tridiagonal_system_kernel!, unpermute_index
using Oceananigans.Utils: KernelParameters, launch!, rewrap
using Reactant: Ops, Reactant, TracedRArray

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
##### Vertical tridiagonal systems of fields that are split between devices
#####
##### Arrays are split with their halos, but the interior columns are split without them, so with more than two devices in a
##### direction the two splits differ by a few columns. A sweep over the interior, whose levels are unrolled, would send those
##### columns, and the neighbors that its coefficients read, once for each level. We therefore evaluate the coefficients
##### of all levels first, and sweep whole arrays, halos included, which reads and writes only the own column.
##### In the halos the systems are identities, which leave the field as it is. Barriers around the sweep keep the compiler
##### from evaluating the coefficients, or what reads the solution next, level by level.
#####

const ShardedColumnSolver = BatchedTridiagonalSolver{<:Any, <:Any, <:Any, <:Any, <:ShardedGrid, <:Any, <:ZDirection, Nothing}

@kernel function _evaluate_coefficients!(lower, diagonal, upper, right_hand_side, grid, a, b, c, f, p, args)
    i, j, k = @index(Global, NTuple)
    direction = ZDirection()
    @inbounds begin
        lower[i, j, k] = get_coefficient(i, j, k, grid, a, p, direction, args...)
        diagonal[i, j, k] = get_coefficient(i, j, k, grid, b, p, direction, args...)
        upper[i, j, k] = get_coefficient(i, j, k, grid, c, p, direction, args...)
        right_hand_side[i, j, k] = get_coefficient(i, j, k, grid, f, p, direction, args...)
    end
end

# The lower diagonal, diagonal, upper diagonal and right-hand side of all levels, as identity systems for `ϕ` in the halos.
function evaluated_coefficients(arch, solver, ϕ, rhs, args)
    x = parent(ϕ)
    coefficients = map(values -> rewrap(ϕ.data, values), (zero(x), zero(x) .+ one(eltype(x)), zero(x), copy(x)))
    launch!(arch, solver.grid, :xyz, _evaluate_coefficients!, coefficients..., solver.grid,
            solver.a, solver.b, solver.c, rhs, solver.parameters, args)
    return map(a -> rewrap(ϕ.data, a), separated(arch, map(parent, coefficients)...))
end

# The arrays, split between the devices as fields are. The compiler does not move work across this point.
function separated(arch, arrays...)
    split = (horizontal_axes(arch)..., nothing)
    return Ops.optimization_barrier(map(a -> pinned(a, device_mesh(arch), split), arrays)...)
end

function Oceananigans.Solvers.solve!(ϕ::Field, solver::ShardedColumnSolver, rhs, args...)
    generic = Tuple{Any, BatchedTridiagonalSolver, Any, Vararg{Any}}
    parent(ϕ) isa TracedRArray || return invoke(Oceananigans.Solvers.solve!, generic, ϕ, solver, rhs, args...)
    grid = solver.grid
    arch = architecture(grid)
    lower, diagonal, upper, right_hand_side = evaluated_coefficients(arch, solver, ϕ, rhs, args)
    Hx, Hy, _ = halo_size(grid)
    whole_arrays = KernelParameters((grid.Nx + 2Hx, grid.Ny + 2Hy), (-Hx, -Hy))
    scratch = zero(parent(ϕ))
    launch!(arch, grid, whole_arrays, solve_batched_tridiagonal_system_kernel!, ϕ, lower, diagonal, upper, right_hand_side,
            rewrap(ϕ.data, scratch), grid, nothing, (), solver.tridiagonal_direction, solver.factors)
    parent(ϕ)[:, :, :] = first(separated(arch, parent(ϕ)))
    return nothing
end

end # module
