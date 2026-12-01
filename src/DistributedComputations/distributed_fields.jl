using GPUArraysCore: @allowscalar

using LinearAlgebra: dot
using Statistics: mean

using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: Fields, ReducedAbstractField, condition_operand, conditional_length, filltype,
                           get_neutral_mask, indices, initialize_reduced_field!, instantiated_location, local_dot!,
                           reduced_dimensions, reduced_location, reduction_operand, set!, set_to_array!, set_to_field!,
                           validate_boundary_conditions, validate_field_data, validate_indices
using Oceananigans.Grids: topology
using Oceananigans.ImmersedBoundaries: NotImmersed
using Oceananigans.Solvers: reduce_partial_sums!

const DistributedField         = Field{<:Any, <:Any, <:Any, <:Any, <:DistributedGrid}
const DistributedFieldTuple    = NamedTuple{S, <:NTuple{N, DistributedField}} where {S, N}
const DistributedAbstractField = AbstractField{<:Any, <:Any, <:Any, <:DistributedGrid}

# A field windowed along a dimension stores no halo cells there, so it has nothing to communicate
# along it: drop the communication boundary conditions that were just injected in that dimension,
# as `FieldBoundaryConditions(indices, bcs)` does for every other boundary condition of a windowed field.
window_communication_boundary_conditions(bcs, ::Tuple{Colon, Colon, Colon}) = bcs
window_communication_boundary_conditions(bcs, indices) = Oceananigans.BoundaryConditions.FieldBoundaryConditions(indices, bcs)

function Fields.Field(loc::Tuple{<:LX, <:LY, <:LZ}, grid::DistributedGrid, data, global_bcs, indices::Tuple, op, status) where {LX, LY, LZ}
    indices = validate_indices(indices, loc, grid)
    validate_field_data(loc, data, grid, indices)
    validate_boundary_conditions(loc, grid, global_bcs)

    arch = architecture(grid)
    rank = arch.local_rank
    local_bcs = inject_halo_communication_boundary_conditions(global_bcs, loc, rank, arch.connectivity, topology(grid))
    local_bcs = window_communication_boundary_conditions(local_bcs, indices)
    buffers = communication_buffers(grid, data, local_bcs)

    return Field{LX, LY, LZ}(grid, data, local_bcs, indices, op, status, buffers)
end

global_size(f::DistributedField) = global_size(architecture(f), size(f))

# Automatically partition under the hood if sizes are compatible
Fields.set!(u::DistributedField, V::Union{Array, AbstractOffsetArray}) = _set!(u, V)

function _set!(u::DistributedField, V::VT) where {VT}
    NV = size(V)
    Nu = global_size(u)

    # Suppress singleton indices
    NV′ = filter(n -> n > 1, NV)
    Nu′ = filter(n -> n > 1, Nu)

    if NV′ == Nu′
        v = partition(V, u)
    else
        v = V
    end

    return set_to_array!(u, v)
end

function Fields.set!(u::DistributedField, V::Field)
    if size(V) == global_size(u)
        v = partition(V, u)
        return set_to_array!(u, v)
    else
        return set_to_field!(u, V)
    end
end

# Fallback -> not implemented
synchronize_communication!(var) = throw(ArgumentError("`synchronize_communication!` not implemented for variables of type $(typeof(var))"))

# Methods for types that do not require synchronization
synchronize_communication!(::AbstractField) = nothing
synchronize_communication!(::AbstractArray) = nothing
synchronize_communication!(::Number)        = nothing
synchronize_communication!(::Nothing)       = nothing
synchronize_communication!(::Tuple{})       = nothing

# Distribute synchronize_communication! over tuples and named tuples
synchronize_communication!(nt::NamedTuple) = synchronize_communication!(values(nt))

function synchronize_communication!(t::Tuple)
    synchronize_communication!(first(t))
    synchronize_communication!(Base.tail(t))
    return nothing
end

"""
$(TYPEDSIGNATURES)

complete the halo passing of `field` among processors.
"""
function synchronize_communication!(field::DistributedField)
    wait_for_messages!(field)
    recv_from_buffers!(field.data, field.communication_buffers, field.grid)
    return nothing
end

# Fallback
reconstruct_global_field(field) = field

"""
$(TYPEDSIGNATURES)

Reconstruct a global field from a local field by combining the data from all processes.
"""
function reconstruct_global_field(field::DistributedField)
    arch = architecture(field)
    field_indices = field.indices

    if (!(field_indices[1] isa Colon) && (arch.ranks[1] != 1)) ||
       (!(field_indices[2] isa Colon) && (arch.ranks[2] != 1))
        @warn "Windowed fields in a partitioned directions are not supported."
    end

    global_grid = reconstruct_global_grid(field.grid)
    global_field = Field(instantiated_location(field), global_grid; indices=field_indices)

    global_data = construct_global_array(interior(field), arch, size(field))

    set!(global_field, global_data)

    return global_field
end

"""
    partition_dimensions(arch::Distributed)
    partition_dimensions(f::DistributedField)

Return the partitioned dimensions of a distributed field or architecture.
"""
function partition_dimensions(arch::Distributed)
    R = ranks(arch)
    dims = []
    for r in eachindex(R)
        if R[r] > 1
            push!(dims, r)
        end
    end
    return tuple(dims...)
end

partition_dimensions(f::DistributedField) = partition_dimensions(architecture(f))

function maybe_all_reduce!(op, f::ReducedAbstractField)
    reduced_dims   = reduced_dimensions(f)
    partition_dims = partition_dimensions(f)
    arch = architecture(f)

    sync_device!(arch)

    if any([dim ∈ partition_dims for dim in reduced_dims])
        all_reduce_along!(op, parent(f), arch, reduced_dims)
    end

    return f
end

# Reduce `data` with `op` only across ranks that share the same position along the
# partitioned dimensions that are not reduced.
function all_reduce_along!(op, data, arch, reduced_dims)
    R = ranks(arch)
    unreduced_partition_dims = filter(d -> R[d] > 1 && d ∉ reduced_dims, (1, 2, 3))

    if isempty(unreduced_partition_dims)
        all_reduce!(op, data, arch)
    else
        index = ntuple(d -> d ∈ unreduced_partition_dims ? arch.local_index[d] : 1, 3)
        color = LinearIndices(R)[index...]
        communicator = MPI.Comm_split(arch.communicator, color, arch.local_rank)
        MPI.Allreduce!(data, op, communicator)
        MPI.free(communicator)
    end

    return data
end

# Allocating and in-place reductions
for (reduction, all_reduce_op) in zip((:sum, :maximum, :minimum, :all, :any, :prod),
                                      (:+,   :max,     :min,     :&,   :|,   :*))

    reduction! = Symbol(reduction, '!')

    @eval begin
        # In-place
        function Base.$(reduction!)(f::Function,
                                    r::ReducedAbstractField,
                                    a::DistributedAbstractField;
                                    condition = nothing,
                                    mask = get_neutral_mask(Base.$(reduction!)),
                                    kwargs...)

            operand = condition_operand(f, a, condition, mask)

            Base.$(reduction!)(identity,
                               interior(r),
                               reduction_operand(operand);
                               kwargs...)

            return maybe_all_reduce!($(all_reduce_op), r)
        end

        function Base.$(reduction!)(r::ReducedAbstractField,
                                    a::DistributedAbstractField;
                                    condition = nothing,
                                    mask = get_neutral_mask(Base.$(reduction!)),
                                    kwargs...)

            Base.$(reduction!)(identity,
                               interior(r),
                               reduction_operand(condition_operand(a, condition, mask));
                               kwargs...)

            return maybe_all_reduce!($(all_reduce_op), r)
        end

        # Allocating
        function Base.$(reduction)(f::Function,
                                   c::DistributedAbstractField;
                                   condition = nothing,
                                   mask = get_neutral_mask(Base.$(reduction!)),
                                   dims = :)

            conditioned_c = condition_operand(f, c, condition, mask)
            T = filltype(Base.$(reduction!), c)
            loc = reduced_location(instantiated_location(c); dims)
            r = Field(loc, c.grid, T; indices=indices(c))
            initialize_reduced_field!(Base.$(reduction!), identity, r, conditioned_c)
            Base.$(reduction!)(identity, interior(r), reduction_operand(conditioned_c), init=false)

            maybe_all_reduce!($(all_reduce_op), r)

            if dims isa Colon
                return @allowscalar first(r)
            else
                return r
            end
        end
    end
end

# `conditional_length` normalizes `mean`. For a bare field the generic method returns
# `length(c)`, which on a distributed grid is the per-rank local count, whereas the paired
# `sum` is globally reduced. Reduce the length too so `mean = sum / conditional_length`
# divides by the global count instead of the local one.
@inline Fields.conditional_length(c::DistributedField) = all_reduce(+, length(c), architecture(c))

@inline Fields.conditional_length(c::DistributedField, dims::Int) = conditional_length(c, tuple(dims))

@inline function Fields.conditional_length(c::DistributedField, dims::Tuple)
    arch = architecture(c)
    R = ranks(arch)
    local_length = prod(Base.Fix1(size, c), dims)
    unreduced_ranks = prod(R[d] for d in 1:3 if d ∉ dims; init=1)
    return all_reduce(+, local_length, arch) ÷ unreduced_ranks
end

# A field on a distributed immersed grid matches both `DistributedField` and the immersed
# `AbstractField{…, <:ImmersedBoundaryGrid}` methods; defer to the immersed definitions, which
# exclude inactive cells and are already globally reduced through the distributed `sum`.
const DistributedImmersedField = Field{<:Any, <:Any, <:Any, <:Any, <:DistributedImmersedBoundaryGrid}

@inline Fields.conditional_length(c::DistributedImmersedField) =
    conditional_length(condition_operand(identity, c, NotImmersed(), 0))

@inline Fields.conditional_length(c::DistributedImmersedField, dims::Int) =
    conditional_length(condition_operand(identity, c, NotImmersed(), 0), dims)

@inline Fields.conditional_length(c::DistributedImmersedField, dims::Tuple) =
    conditional_length(condition_operand(identity, c, NotImmersed(), 0), dims)

# Distributed norm
@inline function LinearAlgebra.norm(u::DistributedAbstractField; condition=nothing)
    n² = dot(u, u; condition)
    return sqrt(n²)
end

# The column sums of the fused conjugate-gradient iteration: each rank reduces
# its own, then the ranks' sums are added on the host and copied back into `sums`
function Solvers.reduce_partial_sums!(sums, partial_sums, arch::Distributed)
    reduce_partial_sums!(sums, partial_sums, child_architecture(arch))
    host_sums = Array(sums)
    all_reduce!(+, host_sums, arch)
    return copyto!(sums, host_sums)
end

# Distributed dot product: the local dot products are summed across ranks on the host,
# so the result is copied back into `r`. `LinearAlgebra.dot` is built on `dot!`.
function Fields.dot!(r, u::DistributedAbstractField, v::DistributedAbstractField; condition=nothing)
    local_dot!(r, u, v; condition)
    dot_local = @allowscalar r[1]
    arch = architecture(u)
    return fill!(r, all_reduce(+, dot_local, arch))
end

@inline function _mean(f, c::DistributedAbstractField, ::Colon; condition=nothing, mask=0)
    operand = condition_operand(f, c, condition, mask)

    global_sum = sum(operand)
    global_length = conditional_length(operand)

    return global_sum / global_length
end

@inline function _mean(f, c::DistributedAbstractField, dims; condition=nothing, mask=0)
    operand = condition_operand(f, c, condition, mask)
    r = sum(operand; dims)
    L = conditional_length(operand, dims)

    if L isa Field
        parent(r) ./= parent(L)
    else
        parent(r) ./= L
    end

    return r
end

@inline Statistics.mean(f::Function, c::DistributedAbstractField; condition=nothing, dims=:) =
    _mean(f, c, dims; condition)

@inline Statistics.mean(f::Function, c::DistributedAbstractField, dims; condition=nothing, mask=0) =
    _mean(f, c, dims; condition, mask)

@inline Statistics.mean(c::DistributedAbstractField; condition=nothing, dims=:) = _mean(identity, c, dims; condition)
