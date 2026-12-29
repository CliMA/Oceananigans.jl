using Base: @propagate_inbounds
using Oceananigans.Architectures: Architectures, architecture, on_architecture
using Oceananigans.Fields: OneField, compute_at!, condition_operand, conditional_length, indices, set!

# For conditional reductions such as mean(u * v, condition = u .> 0))
struct ConditionalOperation{LX, LY, LZ, F, C, O, G, M, T} <: AbstractOperation{LX, LY, LZ, G, T}
    operand :: O
    func :: F
    grid :: G
    condition :: C
    mask :: M

    function ConditionalOperation{LX, LY, LZ}(operand::O, func, grid::G,
                                              condition::C, mask::M) where {LX, LY, LZ, O, G, C, M}
        if func === Base.identity
            func = nothing
        end
        T = conditional_eltype(func, eltype(operand), condition, mask)
        F = typeof(func)
        return new{LX, LY, LZ, F, C, O, G, M, T}(operand, func, grid, condition, mask)
    end
end

# The type of the values: `func`'s of the operand's elements, or the mask where the condition doesn't hold
@inline conditional_eltype(::Nothing, T, condition, mask) = T
@inline conditional_eltype(::Nothing, T, ::Nothing, mask) = T
@inline conditional_eltype(func, T, ::Nothing, mask) = concrete_or(Base.promote_op(func, T), T)
@inline conditional_eltype(func, T, condition, mask) = promote_type(conditional_eltype(func, T, nothing, mask), typeof(mask))

@inline concrete_or(T, fallback) = isconcretetype(T) ? T : fallback

# Some special cases
const NoFuncCO = ConditionalOperation{<:Any, <:Any, <:Any, Nothing}
const NoConditionCO = ConditionalOperation{<:Any, <:Any, <:Any, <:Any, Nothing}
const NoFuncNoConditionCO = ConditionalOperation{<:Any, <:Any, <:Any, Nothing, Nothing}

"""
$(SIGNATURES)

Return an abstract representation of a masking procedure applied when `condition` is satisfied on a field
described by `func(operand)`.

Positional arguments
====================

- `operand`: The `AbstractField` to be masked.

Keyword arguments
=================

- `func`: A unary transformation applied element-wise to the field `operand` at locations where
          `condition == true`. Default is `nothing` which applies no transformation.

- `condition`: either a function of `(i, j, k, grid, operand)` returning a Boolean,
               or a 3-dimensional Boolean `AbstractArray`. At locations where `condition == false`,
               operand will be masked by `mask`.

- `mask`: the scalar mask. Default: 0.

`condition_operand` is a convenience function used to construct a `ConditionalOperation`, e.g.,

```julia
Fields.condition_operand(func::Function, operand::AbstractField, condition, mask) =
    ConditionalOperation(operand; func, condition, mask)
```

Example
=======

```jldoctest
julia> using Oceananigans

julia> using Oceananigans.Fields: condition_operand

julia> c = CenterField(RectilinearGrid(size=(2, 1, 1), extent=(1, 1, 1)));

julia> add_2(c) = c + 2
add_2 (generic function with 1 method)

julia> f(i, j, k, grid, c) = i < 2; d = condition_operand(add_2, c, f, 10.0)
ConditionalOperation at (Center, Center, Center)
├── operand: 2×1×1 Field{Center, Center, Center} on RectilinearGrid on CPU
├── grid: 2×1×1 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 2×1×1 halo
├── func: add_2 (generic function with 1 method)
├── condition: f (generic function with 1 method)
└── mask: 10.0

julia> d[1, 1, 1]
2.0

julia> d[2, 1, 1]
10.0
```
"""
function ConditionalOperation(operand::AbstractField;
                              func = nothing,
                              condition = nothing,
                              mask = zero(eltype(operand)))
    condition = validate_condition(condition, operand)
    LX, LY, LZ = location(operand)
    return ConditionalOperation{LX, LY, LZ}(operand, func, operand.grid, condition, mask)
end

# fallbacks
validate_condition(cond, ::AbstractField) = cond
validate_condition(cond::AbstractArray, ::OneField) = cond

function validate_condition(cond::AbstractArray, operand::AbstractField)
    if size(cond) !== size(operand)
        throw(ArgumentError("The keyword argument condition::AbstractArray requires size $(size(operand)) but has size $(size(cond))"))
    end
    return cond
end

function ConditionalOperation(c::ConditionalOperation;
                              func = nothing,
                              condition = c.condition,
                              mask = c.mask)
    condition = validate_condition(condition, c.operand)
    LX, LY, LZ = location(c)
    combined_func = isnothing(func) ? c.func : func ∘ c.func

    return ConditionalOperation{LX, LY, LZ}(c.operand, combined_func, c.grid, condition, mask)
end

function ConditionalOperation(c::NoFuncCO;
                              func = c.func,
                              condition = c.condition,
                              mask = c.mask)
    condition = validate_condition(condition, c.operand)
    LX, LY, LZ = location(c)
    return ConditionalOperation{LX, LY, LZ}(c.operand, func, c.grid, condition, mask)
end

@propagate_inbounds function Base.getindex(co::ConditionalOperation, i, j, k)
    conditioned = evaluate_condition(co.condition, i, j, k, co.grid, co)
    value = getindex(co.operand, i, j, k)
    func_value = co.func(value)
    return ifelse(conditioned, func_value, co.mask)
end

@propagate_inbounds function Base.getindex(co::NoConditionCO, i, j, k)
    value = getindex(co.operand, i, j, k)
    return co.func(value)
end

@propagate_inbounds Base.getindex(co::NoFuncNoConditionCO, i, j, k) = getindex(co.operand, i, j, k)

@propagate_inbounds function Base.getindex(co::NoFuncCO, i, j, k)
    conditioned = evaluate_condition(co.condition, i, j, k, co.grid, co)
    value = getindex(co.operand, i, j, k)
    return ifelse(conditioned, value, co.mask)
end

# Conditions: general, nothing, array
@inline evaluate_condition(condition, i, j, k, grid, args...) = condition(i, j, k, grid, args...)
@inline evaluate_condition(::Nothing, i, j, k, grid, args...) = true
@propagate_inbounds evaluate_condition(condition::AbstractArray, i, j, k, grid, args...) = @inbounds condition[i, j, k]

@inline Fields.condition_operand(func, op, condition, mask) = ConditionalOperation(op; func, condition, mask)

@inline Fields.condition_operand(func, op::ConditionalOperation, ::Nothing, mask) = ConditionalOperation(op; func)
@inline Fields.condition_operand(::typeof(identity), op::ConditionalOperation, ::Nothing, mask) = op
@inline Fields.condition_operand(::Nothing, op::ConditionalOperation, ::Nothing, mask) = op
@inline Fields.condition_operand(op::ConditionalOperation, ::Nothing, mask) = op

@inline Fields.condition_operand(func, op::ConditionalOperation, condition, mask) = error("not supported")
@inline Fields.condition_operand(func, op::ConditionalOperation, condition::AbstractArray, mask) = error("not supported")
@inline Fields.condition_operand(op::ConditionalOperation, condition, mask) = error("not supported")

@inline function Fields.condition_operand(func, operand::AbstractField, condition::AbstractArray, mask)
    condition = validate_condition(condition, operand)
    condition = on_architecture(architecture(operand.grid), condition)
    return ConditionalOperation(operand; func, condition, mask)
end


@inline materialize_condition!(c::ConditionalOperation) = set!(c.operand, c)

function materialize_condition(c::ConditionalOperation)
    f = similar(c.operand)
    set!(f, c)
    return f
end

@inline function conditional_one(c::ConditionalOperation, mask)
    LX, LY, LZ = location(c)
    co_indices = indices(c)
    grid = c.grid

    if co_indices isa Tuple{Colon, Colon, Colon}
        one_field = OneField(Int)
    else
        # for windowed fields we need to pass indices
        # TODO: possible fix is to allow OneField to have indices, or some other fix?
        one_field = Field{LX, LY, LZ}(grid; indices=co_indices)
        set!(one_field, 1)
    end

    return ConditionalOperation{LX, LY, LZ}(one_field, nothing, grid, c.condition, mask)
end

@inline Fields.conditional_length(c::ConditionalOperation) = sum(conditional_one(c, 0))
@inline Fields.conditional_length(c::ConditionalOperation, ::Colon) = conditional_length(c)
@inline Fields.conditional_length(c::ConditionalOperation, dims::Int) = sum(conditional_one(c, 0); dims)
@inline Fields.conditional_length(c::ConditionalOperation, dims::Tuple) = sum(conditional_one(c, 0); dims)

Fields.compute_at!(c::ConditionalOperation, time) = compute_at!(c.operand, time)
Fields.indices(c::ConditionalOperation) = indices(c.operand)

Adapt.adapt_structure(to, c::ConditionalOperation{LX, LY, LZ}) where {LX, LY, LZ} =
    ConditionalOperation{LX, LY, LZ}(adapt(to, c.operand),
                                     adapt(to, c.func),
                                     adapt(to, c.grid),
                                     adapt(to, c.condition),
                                     adapt(to, c.mask))

Architectures.on_architecture(to, c::ConditionalOperation{LX, LY, LZ}) where {LX, LY, LZ} =
    ConditionalOperation{LX, LY, LZ}(on_architecture(to, c.operand),
                                     on_architecture(to, c.func),
                                     on_architecture(to, c.grid),
                                     on_architecture(to, c.condition),
                                     on_architecture(to, c.mask))

Base.summary(c::ConditionalOperation) =
    string("ConditionalOperation of ", summary(c.operand), " with condition ", summary(c.condition))

Base.show(io::IO, operation::ConditionalOperation) =
    print(io, "ConditionalOperation at $(location(operation))", '\n',
              "├── operand: ", summary(operation.operand), '\n',
              "├── grid: ", summary(operation.grid), '\n',
              "├── func: ", summary(operation.func), '\n',
              "├── condition: ", summary(operation.condition), '\n',
              "└── mask: ", operation.mask)

#####
##### Dot products
#####

@inline field_product(i, j, k, grid, a, b) = @inbounds a[i, j, k] * b[i, j, k]

# The condition of `condition_operand(a, condition, 0) * condition_operand(b, condition, 0)`:
# `condition` is evaluated with each conditioned operand, as it is when `a` and `b` are conditioned separately
struct OperandPairCondition{C, A, B} <: Function
    condition :: C
    a :: A
    b :: B
end

@inline evaluate_condition(pc::OperandPairCondition, i, j, k, grid, args...) =
    evaluate_condition(pc.condition, i, j, k, grid, pc.a) & evaluate_condition(pc.condition, i, j, k, grid, pc.b)

Adapt.adapt_structure(to, pc::OperandPairCondition) =
    OperandPairCondition(adapt(to, pc.condition), adapt(to, pc.a), adapt(to, pc.b))

Architectures.on_architecture(to, pc::OperandPairCondition) =
    OperandPairCondition(on_architecture(to, pc.condition), on_architecture(to, pc.a), on_architecture(to, pc.b))

Base.summary(pc::OperandPairCondition) = string("OperandPairCondition(", summary(pc.condition), ")")

# Conditions that do not depend on the operand need not be evaluated per operand
product_condition(::Nothing, a, b) = nothing
product_condition(condition::AbstractArray, a, b) = condition
product_condition(condition, a, b) = OperandPairCondition(condition, condition_operand(a, condition, 0),
                                                                      condition_operand(b, condition, 0))

# For two fields at the same location, the masks of `a` and `b` (immersed and `condition`) hold at
# the same points, so the product is conditioned once rather than each operand: `ifelse(c, a * b, 0)`
# equals `ifelse(c, a, 0) * ifelse(c, b, 0)`. This also avoids building a `BinaryOperation`, whose
# interpolation operators are not inferrable.
function Fields.dot_operand(a::Field, b::Field, condition)
    if instantiated_location(a) != instantiated_location(b) || a.grid !== b.grid
        return condition_operand(a, condition, 0) * condition_operand(b, condition, 0)
    end

    LX, LY, LZ = location(a)
    T = Base.promote_op(*, eltype(a), eltype(b))
    ab = KernelFunctionOperation{LX, LY, LZ}(field_product, a.grid, (a, b), T)

    return condition_operand(ab, product_condition(condition, a, b), zero(T))
end
