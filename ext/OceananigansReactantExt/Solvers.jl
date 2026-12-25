module Solvers

using KernelAbstractions: @index, @kernel

using ..Architectures: AnyConcreteReactantArray, ShardedDistributed, device_mesh, horizontal_axes
using ..Grids: ShardedGrid
using ..MultiRegion: joined, pinned, plain
using Oceananigans: Oceananigans
using Oceananigans.Architectures: ReactantState, architecture
using Oceananigans.Fields: Field
using Oceananigans.Grids: AbstractGrid, BoundaryTopology, Flat, Periodic, ZDirection, halo_size
using Oceananigans.Solvers: BatchedTridiagonalSolver, get_coefficient, permute_index, unpermute_index
using Oceananigans.Utils: launch!, rewrap
using Reactant: Ops, Reactant, TracedRArray, TracedUtils, unwrapped_eltype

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
##### Vertical tridiagonal systems
#####
##### Fields that are split between devices are split with their halos, but the interior columns are split without them, so with
##### more than two devices in a direction the two splits differ by a few columns. A sweep over the interior, whose levels
##### are unrolled, would send those columns, and the neighbors that its coefficients read, once for each level. We therefore
##### evaluate the coefficients of all levels first, and sweep whole arrays, halos included, which reads and writes only the
##### own column.
##### In the halos the systems are identities, which leave the field as it is.
#####
##### The sweep takes horizontal slices, and is a loop over blocks of levels, so that the program does not grow with the number
##### of levels. Barriers keep the compiler from evaluating the coefficients, or what reads the solution next, level by level,
##### and from repeating the elimination where the solution is written.
##### Their arrays have the vertical dimension first, which is the order in memory of the arrays of kernels: XLA stores
##### the operands of a barrier in the order of their dimensions, and would otherwise transpose whole fields.
#####

const SerialReactantGrid = AbstractGrid{<:Any, <:Any, <:Any, <:Any, <:ReactantState}
const ColumnSolver = BatchedTridiagonalSolver{<:Any, <:Any, <:Any, <:Any, <:Union{SerialReactantGrid, ShardedGrid}, <:Any, <:ZDirection, Nothing}

# The levels that one pass of the loops takes. With fewer, GPUs spend more time on launches; with more, the program grows.
const LEVELS_PER_PASS = 7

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
separated(::ReactantState, arrays...) = Ops.optimization_barrier(arrays...)

function separated(arch::ShardedDistributed, arrays...)
    x, y = horizontal_axes(arch)
    return Ops.optimization_barrier(map(a -> pinned(a, device_mesh(arch), (nothing, y, x)), arrays)...)
end

level(a, k) = a[k:k, :, :]
nonzero_product(a, b) = ifelse.(a .!= 0, a .* b, zero(a))

# `n` levels from level `k` on, and the array with those levels replaced. `k` may be traced.
levels_from(a, k, n) = Ops.dynamic_slice(a, Any[k, 1, 1], [n, size(a, 2), size(a, 3)])
with_levels(a, new, k) = Ops.dynamic_update_slice(a, plain(new), Any[k, 1, 1])

function assign!(x, value)
    TracedUtils.set_mlir_data!(x, TracedUtils.get_mlir_data(value))
    return nothing
end

# Forward elimination in a block of levels. `β` and `ϕ⁻` belong to the level below the block. `lower` and `upper` are those of
# the interfaces below each level. Returns `β` and the solution of the last level, and the eliminated levels.
function eliminate(β, ϕ⁻, lower, diagonal, upper, right_hand_side)
    tolerance = 10 * eps(unwrapped_eltype(β))
    ϕ, t = typeof(β)[], typeof(β)[]
    for n in 1:size(diagonal, 1)
        a, f = level(lower, n), level(right_hand_side, n)
        push!(t, plain(level(upper, n) ./ β))
        β = plain(level(diagonal, n) .- nonzero_product(a, last(t)))
        ϕ⁻ = plain(ifelse.(abs.(β) .> tolerance, (f .- nonzero_product(a, ϕ⁻)) ./ β, f))
        push!(ϕ, ϕ⁻)
    end
    slices = Ops.optimization_barrier(β, ϕ..., t...)
    N = length(ϕ)
    return slices[1], slices[N+1], joined(slices[2:N+1], 1), joined(slices[N+2:end], 1)
end

# Back substitution in a block of levels, `ϕ⁺` being the solution of the level above it. Returns the lowest level and the block.
function substitute(ϕ⁺, ϕ, t)
    solution = typeof(ϕ⁺)[]
    for n in size(ϕ, 1):-1:1
        ϕ⁺ = plain(level(ϕ, n) .- nonzero_product(level(t, n), ϕ⁺))
        pushfirst!(solution, ϕ⁺)
    end
    slices = Ops.optimization_barrier(solution...)
    return first(slices), joined(slices, 1)
end

# The bodies and conditions of the loops, whose state is changed in place. `pass` counts from zero by ones up to a constant:
# reverse mode needs loops with a known number of passes. The first pass starts at level `first_level`.
struct EliminateBlock; first_level::Int; end
struct SubstituteBlock; first_level::Int; end
struct Passes; number::Int; end
(passes::Passes)(pass, state...) = pass < passes.number

function (block::EliminateBlock)(pass, β, ϕ⁻, ϕ, t, lower, diagonal, upper, right_hand_side)
    n = LEVELS_PER_PASS
    k = block.first_level + n * pass
    β⁺, ϕ⁺, ϕᵏ, tᵏ = eliminate(β, ϕ⁻, levels_from(lower, k - 1, n), levels_from(diagonal, k, n),
                               levels_from(upper, k - 1, n), levels_from(right_hand_side, k, n))
    assign!(ϕ, with_levels(ϕ, ϕᵏ, k))
    assign!(t, with_levels(t, tᵏ, k - 1))
    assign!(β, β⁺)
    assign!(ϕ⁻, ϕ⁺)
    assign!(pass, pass + 1)
    return nothing
end

function (block::SubstituteBlock)(pass, ϕ⁺, ϕ, t)
    n = LEVELS_PER_PASS
    k = block.first_level - n * pass
    lowest, ϕᵏ = substitute(ϕ⁺, levels_from(ϕ, k, n), levels_from(t, k, n))
    assign!(ϕ, with_levels(ϕ, ϕᵏ, k))
    assign!(ϕ⁺, lowest)
    assign!(pass, pass + 1)
    return nothing
end

# The Thomas algorithm of `solve_batched_tridiagonal_system_kernel!` for arrays with the vertical dimension first
function sweep(lower, diagonal, upper, right_hand_side, levels)
    first_level, last_level = first(levels), last(levels)
    passes, rest = divrem(length(levels) - 1, LEVELS_PER_PASS)
    β = plain(level(diagonal, first_level))
    ϕ⁻ = plain(level(right_hand_side, first_level) ./ β)
    ϕ = with_levels(right_hand_side, ϕ⁻, first_level)
    t = plain(zero(right_hand_side))
    # The levels that are left over from the blocks are eliminated first and substituted last
    if rest > 0
        k = first_level + 1
        β, ϕ⁻, ϕᵏ, tᵏ = eliminate(β, ϕ⁻, levels_from(lower, k - 1, rest), levels_from(diagonal, k, rest),
                                  levels_from(upper, k - 1, rest), levels_from(right_hand_side, k, rest))
        ϕ, t = with_levels(ϕ, ϕᵏ, k), with_levels(t, tᵏ, k - 1)
    end
    if passes > 0
        Ops.while_loop(Passes(passes), EliminateBlock(first_level + rest + 1), Ops.constant(0), β, ϕ⁻, ϕ, t,
                       lower, diagonal, upper, right_hand_side; track_numbers = false, mincut = true)
        Ops.while_loop(Passes(passes), SubstituteBlock(last_level - LEVELS_PER_PASS), Ops.constant(0), ϕ⁻, ϕ, t;
                       track_numbers = false, mincut = true)
    end
    if rest > 0
        _, ϕᵏ = substitute(ϕ⁻, levels_from(ϕ, first_level, rest), levels_from(t, first_level, rest))
        ϕ = with_levels(ϕ, ϕᵏ, first_level)
    end
    return ϕ
end

function Oceananigans.Solvers.solve!(ϕ::Field, solver::ColumnSolver, rhs, args...)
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
