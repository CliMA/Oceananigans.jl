module Solvers

using KernelAbstractions: @index, @kernel

using ..Architectures: AnyConcreteReactantArray, device_mesh, horizontal_axes
using ..Grids: ShardedGrid
using ..MultiRegion: joined, pinned, plain
using Oceananigans: Oceananigans
using Oceananigans.Architectures: ReactantState, architecture
using Oceananigans.Fields: Field
using Oceananigans.Grids: BoundaryTopology, Flat, Periodic, ZDirection, halo_size
using Oceananigans.Solvers: BatchedTridiagonalSolver, get_coefficient, permute_index, unpermute_index
using Oceananigans.Utils: launch!, rewrap
using Reactant: Ops, Reactant, TracedRArray, unwrapped_eltype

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
##### In the halos the systems are identities, which leave the field as it is.
#####
##### The sweep is written with one horizontal slice per level. Barriers keep the compiler from evaluating the coefficients,
##### or what reads the solution next, level by level, and from repeating the elimination where the solution is written.
##### Their arrays have the vertical dimension first, which is the order in memory of the arrays of kernels: XLA stores
##### the operands of a barrier in the order of their dimensions, and would otherwise transpose whole fields.
#####

const ShardedColumnSolver = BatchedTridiagonalSolver{<:Any, <:Any, <:Any, <:Any, <:ShardedGrid, <:Any, <:ZDirection, Nothing}

# Kernels that eliminate more levels than this at once run slower on GPUs
const LEVELS_PER_BARRIER = 17

@kernel function _evaluate_diagonals!(lower, diagonal, upper, grid, a, b, c, p, args)
    i, j, k = @index(Global, NTuple)
    direction = ZDirection()
    @inbounds begin
        lower[i, j, k] = get_coefficient(i, j, k, grid, a, p, direction, args...)
        diagonal[i, j, k] = get_coefficient(i, j, k, grid, b, p, direction, args...)
        upper[i, j, k] = get_coefficient(i, j, k, grid, c, p, direction, args...)
    end
end

@kernel function _evaluate_right_hand_side!(right_hand_side, grid, f, p, args)
    i, j, k = @index(Global, NTuple)
    @inbounds right_hand_side[i, j, k] = get_coefficient(i, j, k, grid, f, p, ZDirection(), args...)
end

# The lower diagonal, diagonal, upper diagonal and right-hand side of all levels, as identity systems for `ϕ` in the halos
function evaluated_system(arch, solver, ϕ, rhs, args)
    x = parent(ϕ)
    grid, p = solver.grid, solver.parameters
    diagonals = map(values -> rewrap(ϕ.data, values), (zero(x), zero(x) .+ one(eltype(x)), zero(x)))
    launch!(arch, grid, :xyz, _evaluate_diagonals!, diagonals..., grid, solver.a, solver.b, solver.c, p, args)
    right_hand_side = x
    if rhs !== ϕ
        right_hand_side = copy(x)
        launch!(arch, grid, :xyz, _evaluate_right_hand_side!, rewrap(ϕ.data, right_hand_side), grid, rhs, p, args)
    end
    return map(parent, diagonals)..., right_hand_side
end

vertical_first(a) = plain(permutedims(a, (3, 2, 1)))

# Arrays with the vertical dimension first, split between the devices as fields are. The compiler does not move work across this point.
function separated(arch, arrays...)
    x, y = horizontal_axes(arch)
    return Ops.optimization_barrier(map(a -> pinned(a, device_mesh(arch), (nothing, y, x)), arrays)...)
end

level(a, k) = a[k:k, :, :]
nonzero_product(a, b) = ifelse.(a .!= 0, a .* b, zero(a))

# The Thomas algorithm of `solve_batched_tridiagonal_system_kernel!` for arrays with the vertical dimension first
function sweep(lower, diagonal, upper, right_hand_side, levels)
    first_level, last_level = first(levels), last(levels)
    β = level(diagonal, first_level)
    ϕ, t = [level(right_hand_side, first_level) ./ β], typeof(β)[]
    tolerance = 10 * eps(unwrapped_eltype(β))
    for k in first_level+1:last_level
        a, f = level(lower, k-1), level(right_hand_side, k)
        push!(t, level(upper, k-1) ./ β)
        β = level(diagonal, k) .- nonzero_product(a, last(t))
        push!(ϕ, ifelse.(abs.(β) .> tolerance, (f .- nonzero_product(a, last(ϕ))) ./ β, f))
        # The slices since the last barrier
        if mod(k - first_level, LEVELS_PER_BARRIER) == 0 && k < last_level
            n = LEVELS_PER_BARRIER
            slices = Ops.optimization_barrier(β, ϕ[end-n+1:end]..., t[end-n+1:end]...)
            β = slices[1]
            ϕ[end-n+1:end] .= slices[2:n+1]
            t[end-n+1:end] .= slices[n+2:end]
        end
    end
    for n in length(t):-1:1
        ϕ[n] = ϕ[n] .- nonzero_product(t[n], ϕ[n+1])
    end
    solution = joined(Ops.optimization_barrier(ϕ...), 1)
    return Ops.dynamic_update_slice(right_hand_side, solution, [Ops.constant(first_level), Ops.constant(1), Ops.constant(1)])
end

function Oceananigans.Solvers.solve!(ϕ::Field, solver::ShardedColumnSolver, rhs, args...)
    generic = Tuple{Any, BatchedTridiagonalSolver, Any, Vararg{Any}}
    parent(ϕ) isa TracedRArray || return invoke(Oceananigans.Solvers.solve!, generic, ϕ, solver, rhs, args...)
    grid = solver.grid
    arch = architecture(grid)
    system = separated(arch, map(vertical_first, evaluated_system(arch, solver, ϕ, rhs, args))...)
    _, _, Hz = halo_size(grid)
    solution = sweep(system..., Hz+1:Hz+grid.Nz)
    parent(ϕ)[:, :, :] = vertical_first(only(separated(arch, solution)))
    return nothing
end

end # module
