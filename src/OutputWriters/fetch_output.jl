using Oceananigans.Fields: AbstractField, compute_at!

# TODO: figure out how to support this
# using Oceananigans.OutputReaders: FieldTimeSeries
# using Oceananigans.Units: Time
# fetch_output(fts::FieldTimeSeries, model) = fetch_output(fts[Time(model.clock)])

# Needed to support `fetch_output` with `model::Nothing`.
time(model) = model.clock.time
time(::Nothing) = nothing

fetch_output(output, model) = output(model)

Base.@nospecializeinfer function fetch_output(@nospecialize(field::AbstractField), @nospecialize(model))
    compute_at!(field, time(model))
    return parent(field)
end

convert_output(output, writer) = output

function convert_output(output::AbstractArray, array_type)
    if architecture(output) isa GPU
        output_array = array_type(undef, size(output)...)
        copyto!(output_array, output)
    else
        output_array = array_type(output)
    end

    return output_array
end

convert_output(output::AbstractArray, writer::AbstractOutputWriter) = convert_output(output, writer.array_type)

# Need to broadcast manually because of https://github.com/JuliaLang/julia/issues/30836
convert_output(outputs::NamedTuple, writer) =
    NamedTuple(name => convert_output(outputs[name], writer) for name in keys(outputs))

# Converting to a smaller element type before the copy transfers less data
function copy_to_host!(host_array, gpu_array)
    FT = eltype(host_array)

    if sizeof(FT) < sizeof(eltype(gpu_array))
        converted = similar(gpu_array, FT)
        converted .= gpu_array
        copyto!(host_array, converted)
    else
        copyto!(host_array, gpu_array)
    end

    return host_array
end

convert_output(output, fetched, writer) = convert_output(fetched, writer)

convert_output(output, fetched::AbstractArray, writer::AbstractOutputWriter) =
    convert_output(architecture(fetched), output, fetched, writer)

convert_output(arch, output, fetched, writer) = convert_output(fetched, writer)

# Refilling the buffer is safe because `write_output!` first waits for the previous write to finish
function convert_output(::GPU, output, fetched, writer)
    buffer = get(writer.host_buffers, output, nothing)

    if isnothing(buffer) || size(buffer) != size(fetched)
        buffer = writer.array_type(undef, size(fetched)...)
        writer.host_buffers[output] = buffer
    end

    return copy_to_host!(buffer, fetched)
end

function fetch_and_convert_output(output, model, writer)
    fetched = fetch_output(output, model)
    sliced = slice_fetched_output(fetched, output, writer.indices, writer.with_halos)
    return convert_output(output, sliced, writer)
end

fetch_and_convert_output(output::ConstantFields, model, writer) = output[1, 1, 1]
