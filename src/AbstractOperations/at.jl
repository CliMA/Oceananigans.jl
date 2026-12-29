using Oceananigans: Oceananigans
using Oceananigans.Fields: compute_index_intersection, default_indices

"""
    insert_location(ex::Expr, location)

Insert a symbolic representation of `location` into the arguments of an `expression`.

Used in the `@at` macro for specifying the location of an `AbstractOperation`.
"""
function insert_location!(ex::Expr, location)
    if ex.head === :call && ex.args[1] ∈ operators
        push!(ex.args, ex.args[end])
        ex.args[3:end-1] .= ex.args[2:end-2]
        ex.args[2] = location
    end

    for arg in ex.args
        insert_location!(arg, location)
    end

    return nothing
end

# Transform expressions like :((LX, LY, LZ)) into :((LX(), LY(), LZ()))
# when LX, LY, LZ are Face, Center, or Nothing. Leave eveything else unchanged.
function instantiate_location_expression(exp::Expr)
    new_exp = deepcopy(exp)
    for (i, arg) in enumerate(new_exp.args)
        new_exp.args[i] = instantiate_location_expression(arg)
    end
    return new_exp
end

instantiate_location_expression(arg) = arg == :Center  ? :(Center()) :
                                       arg == :Face    ? :(Face()  ) :
                                       arg == :Nothing ? :(nothing ) : arg

"Fallback for when `insert_location` is called on objects other than expressions."
insert_location!(anything, location) = nothing

# A very special UnaryOperation
@inline interpolate_identity(x) = x
@unary interpolate_identity

interpolate_operation(L, x) = x

# A field without a location has the same value at every location
interpolate_operation(L, x::AbstractField{Nothing, Nothing, Nothing}) = x

function interpolate_operation(L, x::AbstractField)
    if L == instantiated_location(x) || L == location(x)
        return x # Don't interpolate unnecessarily
    end
    return interpolate_identity(L, x)
end

"""
    @at location abstract_operation

Modify the `abstract_operation` so that it returns values at
`location`, where `location` is a 3-tuple of `Face`s and `Center`s.
"""
macro at(location, abstract_operation)
    location = instantiate_location_expression(location)
    insert_location!(abstract_operation, location)

    # We wrap it all in an interpolator to help "stubborn" binary operations
    # arrive in the right place.
    wrapped_operation = quote
        interpolate_operation($(esc(location)), $(esc(abstract_operation)))
    end

    return wrapped_operation
end

# Numbers and functions do not have index restrictions
Fields.indices(::Function) = default_indices(3)
Fields.indices(::Number)   = default_indices(3)

"""
$(TYPEDSIGNATURES)

Utility to compute the intersection of `operands' indices.
"""
intersect_indices(loc, operands...) = compute_operand_intersection((:, :, :), loc, operands...)

compute_operand_intersection(to_idx, to_loc) = to_idx

# Fields adapted for a kernel drop their indices
@inline operand_indices(op) = something(indices(op), default_indices(3))

"""
$(TYPEDSIGNATURES)

Compute the index intersection of all three dimensions at once, recursively over the operands.
"""
function compute_operand_intersection(to_idx, to_loc, op, more_ops...)
    new_to_idx = map(compute_index_intersection, to_idx, operand_indices(op), to_loc, location(op))
    return compute_operand_intersection(new_to_idx, to_loc, more_ops...)
end
