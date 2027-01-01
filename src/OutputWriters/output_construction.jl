using Oceananigans.Fields: validate_indices, Reduction
using Oceananigans.Grids: default_indices, parent_index_range
using Oceananigans.Utils: @apply_regionally

restrict_to_interior(::Colon, loc, topo, N) = interior_indices(loc, topo, N)
restrict_to_interior(::Colon, ::Nothing, topo, N) = UnitRange(1, 1)
restrict_to_interior(index::Base.OneTo, loc, topo, N) = restrict_to_interior(UnitRange(index), loc, topo, N)
restrict_to_interior(::Base.OneTo, ::Nothing, topo, N) = UnitRange(1, 1)
restrict_to_interior(index::AbstractUnitRange, ::Nothing, topo, N) = UnitRange(1, 1)

function restrict_to_interior(index::AbstractUnitRange, loc, topo, N)
    from = max(first(index), 1)
    to = min(last(index), last(interior_indices(loc, topo, N)))
    return UnitRange(from, to)
end

#####
##### Function output fallback
#####

function construct_output(output, indices, with_halos)
    if !(indices isa typeof(default_indices(3)))
        output_type = output isa Function ? "Function" : ""
        @warn "Cannot slice $output_type $output with $indices: output will be unsliced."
    end

    return output
end

#####
##### Support for Field, Reduction, and AbstractOperation outputs
#####

intersect_indices(output, indices) = indices
intersect_indices(output::AbstractField, indices) = map(intersect_index_range, indices, Oceananigans.Fields.indices(output))

intersect_index_range(::Colon, ::Colon) = Colon()
intersect_index_range(range::UnitRange, ::Colon) = range
intersect_index_range(::Colon, range::UnitRange) = range
intersect_index_range(range1::UnitRange, range2::UnitRange) = intersect(range1, range2)

output_indices(output::AbstractField, indices, with_halos) = output_indices(output, output.grid, indices, with_halos)
output_indices(output::Reduction, indices, with_halos) = output_indices(output, output.operand.grid, indices, with_halos)

# Runs once per output at writer construction, so it is not specialized on the output type
Base.@nospecializeinfer function output_indices(@nospecialize(output::Union{AbstractField, Reduction}), @nospecialize(grid), indices, with_halos)
    indices = validate_indices(indices, location(output), grid)

    if !with_halos # Maybe chop those indices
        loc = map(instantiate, location(output))
        topo = map(instantiate, topology(grid))
        @apply_regionally indices = map(restrict_to_interior, indices, loc, topo, size(grid))
    end

    @apply_regionally intersected = intersect_indices(output, indices)

    return intersected
end

Base.@nospecializeinfer function construct_output(@nospecialize(user_output::Union{AbstractField, Reduction}), user_indices, with_halos)
    # Keep the halo regions no matter what `with_halos` is, because computing the output may fill them.
    # They are sliced off by `slice_fetched_output`, right before the output is written.
    indices = output_indices(user_output, user_indices, true)

    # Don't compute AbstractOperations or Reductions
    additional_kw = user_output isa Field ? NamedTuple() : (; compute=false)

    return Field(user_output; indices, additional_kw...)
end

construct_output(user_output::ConstantFields, user_indices, with_halos) = user_output

#####
##### Time-averaging
#####

function construct_output(averaged_output::WindowedTimeAverage{<:Field}, indices, with_halos)
    output = construct_output(averaged_output.operand, indices, with_halos)
    return WindowedTimeAverage(output; schedule=averaged_output.schedule)
end

#####
##### Time differentiation
#####

function construct_output(derivative::TimeDerivative, indices, with_halos)
    output = construct_output(derivative.operand, indices, with_halos)
    return TimeDerivative(output; expected_max_time_step_growth = derivative.expected_max_time_step_growth)
end

#####
##### Slicing off halo regions when output is written
#####

"""
    output_field(output)

Return the `Field` whose `parent` array has the same layout as the array fetched from `output`,
or `nothing` if `output` is not based on a `Field`.
"""
output_field(output) = nothing
output_field(field::Field) = field
output_field(average::WindowedTimeAverage) = output_field(average.operand)
output_field(derivative::TimeDerivative) = output_field(derivative.operand)

"""
    written_output(output, indices, with_halos)

Return a view of `output_field(output)` over the region that is written to disk. This describes the
location, indices, and size of what is written; the values come from `fetch_output`.
Return `output` itself if there is nothing to slice off.
"""
function written_output(output, indices, with_halos)
    field = output_field(output)
    (with_halos || isnothing(field)) && return output
    return view(field, output_indices(field, indices, with_halos)...)
end

"""
    slice_fetched_output(fetched, output, indices, with_halos)

Return a view of the array `fetched` from `output` over the region that is written to disk.
"""
function slice_fetched_output(fetched, output, indices, with_halos)
    field = output_field(output)
    (with_halos || isnothing(field)) && return fetched

    loc = instantiated_location(field)
    topo = map(instantiate, topology(field.grid))
    write_indices = output_indices(field, indices, with_halos)
    parent_indices = map(parent_index_range, field.indices, write_indices, loc, topo, halo_size(field.grid))

    return view(fetched, parent_indices...)
end

#####
##### Restoring output state from checkpoints
#####

# Checkpoints written when halo regions were sliced off before computing hold smaller, halo-free arrays.
# Those are copied into the interior; the halo regions they lack are not written by `with_halos = false` writers.
function restore_output_state!(restored, output, from)
    destination, source = output_state_array(restored), output_state_array(from)

    if isnothing(output_field(output)) || isnothing(destination) || isnothing(source) || size(destination) == size(source)
        return restore_prognostic_state!(restored, from)
    end

    halo_free_destination = slice_fetched_output(destination, output, default_indices(3), false)

    size(halo_free_destination) == size(source) ||
        throw(DimensionMismatch("cannot restore output with size $(size(destination)) from a checkpoint with size $(size(source))"))

    halo_free_destination .= on_architecture(architecture(destination), source)

    return restored
end

output_state_array(state) = nothing
output_state_array(state::AbstractArray) = state
output_state_array(state::Field) = parent(state)
output_state_array(state::NamedTuple) = state.data
