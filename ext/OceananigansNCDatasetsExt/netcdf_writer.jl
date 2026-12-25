#####
##### NetCDF Output Writer for Oceananigans
#####
#
# This file implements NetCDFWriter, which saves Oceananigans simulation output to
# NetCDF files during simulation runtime. By default, it also saves grid reconstruction
# data and immersed boundary construction parameters to the NetCDF file, as well as
# grid metrics.
#

using Oceananigans.OutputWriters: add_schedule_metadata!, default_output_attributes, ConstantFields

#####
##### Extend defVar to be able to write fields to NetCDF directly
#####

CommonDataModel.defVar(ds::AbstractDataset, name, op::AbstractOperation; kwargs...) = defVar(ds, name, Field(op); kwargs...)
CommonDataModel.defVar(ds::AbstractDataset, name, op::Reduction; kwargs...) = defVar(ds, name, Field(op); kwargs...)

Base.@nospecializeinfer function CommonDataModel.defVar(ds::AbstractDataset, field_name, @nospecialize(fd::AbstractField);
                                                        array_type=Array{eltype(fd)},
                                                        time_dependent=false,
                                                        with_halos=false,
                                                        dimension_name_generator = trilocation_dim_name,
                                                        dimension_type=Float64,
                                                        grid_index=nothing,
                                                        write_data=true,
                                                        kwargs...)

    # effective_dim_names are the dimensions that will be used to write the field data (excludes reduced and dimensions where location is Nothing)
    effective_dim_names = create_field_dimensions!(ds, fd, dimension_name_generator; time_dependent, with_halos, array_type, dimension_type, grid_index)

    # Add location to attributes
    if :attrib ∈ keys(kwargs)
        attrib = add_location_attribute!(kwargs[:attrib], fd)
    else
        attrib = add_location_attribute!(Dict(), fd)
    end

    # CF: for OSSG fields, add `coordinates = "λ_** φ_** z_aac"` so xarray/ncview/Panoply
    # find the 2D auxiliary lat/lon. No-op for grids whose horizontal coordinates are 1D.
    attrib = add_aux_coordinates_attribute!(attrib, fd, dimension_name_generator; grid_index)

    # Add indices to attributes
    attrib = merge(attrib, Dict("indices" => convert_for_netcdf(indices(fd))))
    kwargs = merge(kwargs, pairs((; attrib,)))

    # Write the data to the NetCDF file (or don't, but still create the space for it there)
    if write_data
        # Squeeze the data to remove dimensions where location is Nothing and add a time dimension if the field is time-dependent
        constructed_fd = construct_output(fd, (:, :, :), with_halos)
        squeezed_field_data = squeeze_reduced_dimensions(constructed_fd; array_type)
        squeezed_reshaped_field_data = time_dependent ? reshape(squeezed_field_data, size(squeezed_field_data)..., 1) : squeezed_field_data

        defVar(ds, field_name, squeezed_reshaped_field_data, effective_dim_names; kwargs...)
    else
        defVar(ds, field_name, eltype(array_type), effective_dim_names; kwargs...)
    end
end

# Constant fields are written as scalars, with their type stored as an attribute
function CommonDataModel.defVar(ds::AbstractDataset, field_name, fd::ConstantFields;
                                array_type = Array{eltype(fd)},
                                attrib = Dict(),
                                kwargs...)

    attrib = merge(attrib, Dict("type" => string(nameof(typeof(fd))),
                                "location" => "(Nothing, Nothing, Nothing)"))

    return defVar(ds, field_name, eltype(array_type)(fd[1, 1, 1]), (); attrib)
end

CommonDataModel.defVar(ds::AbstractDataset, field_name::Union{AbstractString, Symbol},
                       data::Array{Bool}, dim_names; kwargs...) =
    defVar(ds, field_name, Int8.(data), dim_names; kwargs...)

Base.@nospecializeinfer function add_location_attribute!(attrib, @nospecialize(fd::AbstractField))
    loc = location(fd) |> convert_for_netcdf
    loc_attrib = Dict("location" => loc)
    return merge(loc_attrib, attrib)
end

Base.@nospecializeinfer function add_aux_coordinates_attribute!(attrib, @nospecialize(fd::AbstractField), dim_name_generator; grid_index=nothing)
    coordinates = field_auxiliary_coordinates(fd, dim_name_generator; grid_index)
    isempty(coordinates) || (attrib["coordinates"] = join(coordinates, " "))
    return attrib
end

#####
##### NetCDFWriter constructor
#####

function OutputWriters.NetCDFWriter(model::AbstractModel, outputs;
                                    filename,
                                    schedule,
                                    dir = ".",
                                    array_type = Array{Float32},
                                    indices = (:, :, :),
                                    global_attributes = Dict(),
                                    output_attributes = Dict(),
                                    dimensions = Dict(),
                                    with_halos = false,
                                    include_grid_metrics = true,
                                    overwrite_files = nothing,
                                    overwrite_snapshots = true,
                                    verbose = false,
                                    deflatelevel = 0,
                                    part = 1,
                                    file_splitting = NoFileSplitting(),
                                    dimension_name_generator = trilocation_dim_name,
                                    dimension_type = Float64,
                                    asynchronous = false)

    if with_halos && indices != (:, :, :)
        throw(ArgumentError("If with_halos=true then you cannot pass indices: $indices"))
    end

    mkpath(dir)
    filename = auto_extension(filename, ".nc")
    filepath = abspath(joinpath(dir, filename))

    initialize!(file_splitting, model)

    schedule = materialize_schedule(schedule)
    update_file_splitting_schedule!(file_splitting, filepath)

    outputs = OrderedDict(string(name) => construct_output(outputs[name], indices, with_halos) for name in output_names(outputs))

    # Extract grids from outputs, falling back to model grid for non-field outputs
    output_grids = OrderedDict(name => something((try grid(output) catch; nothing end), grid(model)) for (name, output) in outputs)
    unique_grids = Tuple(unique(objectid, collect(values(output_grids))))
    output_grid_map = Dict(name => findfirst(gr -> gr === output_grids[name], unique_grids) for name in keys(outputs))

    output_attributes = dictify(output_attributes)
    global_attributes = dictify(global_attributes)
    dimensions = dictify(dimensions)

    # Ensure we can add any kind of metadata to the attributes later by converting to Dict{Any, Any}.
    global_attributes = Dict{Any, Any}(global_attributes)

    add_schedule_metadata!(global_attributes, schedule)

    # Convert schedule to TimeInterval and each output to WindowedTimeAverage if
    # schedule::AveragedTimeInterval
    schedule, outputs = time_average_outputs(schedule, outputs, model)

    return NetCDFWriter(unique_grids,
                        output_grid_map,
                        filepath,
                        outputs,
                        schedule,
                        array_type,
                        indices,
                        global_attributes,
                        output_attributes,
                        dimensions,
                        with_halos,
                        include_grid_metrics,
                        overwrite_files,
                        overwrite_snapshots,
                        verbose,
                        deflatelevel,
                        part,
                        file_splitting,
                        dimension_name_generator,
                        dimension_type,
                        false,
                        asynchronous,
                        nothing,
                        IdDict())
end

"""
    initialize!(writer::NetCDFWriter, model)

Initialize a `NetCDFWriter` by creating its file and writing the dimensions, grid
reconstruction data, and variable definitions to it.
"""
function Oceananigans.initialize!(writer::NetCDFWriter, model)
    writer.initialized && return nothing

    filepath = writer.filepath

    if isnothing(writer.overwrite_files)
        writer.overwrite_files = !isfile(filepath)
    elseif isfile(filepath) && !writer.overwrite_files
        @warn "$filepath already exists and `overwrite_files = false`. Mode will be set to append to existing file. " *
              "You might experience errors when writing output if the existing file belonged to a different simulation!"

    elseif isfile(filepath) && writer.overwrite_files
        @warn "Overwriting existing $filepath."
    end

    initialize_nc_file(writer, model)

    writer.initialized = true

    return nothing
end

#####
##### NetCDF file initialization
#####

# Runs once per file: not specializing on the model saves seconds of inference per model type
Base.@nospecializeinfer function initialize_nc_file(@nospecialize(model),
                                                    @nospecialize(grids),
                                                    output_grid_map,
                                                    filepath,
                                                    @nospecialize(outputs),
                                                    array_type,
                                                    indices,
                                                    global_attributes,
                                                    output_attributes,
                                                    dimensions,
                                                    with_halos,
                                                    include_grid_metrics,
                                                    overwrite_files,
                                                    deflatelevel,
                                                    dimension_name_generator,
                                                    dimension_type)

    mode = (overwrite_files || !isfile(filepath)) ? "c" : "a"

    # Add useful metadata
    useful_attributes = Dict("date" => "This file was generated on $(now()) local time ($(now(UTC)) UTC).",
                             "Julia" => "This file was generated using " * versioninfo_with_gpu(child_architecture(architecture(model))),
                             "Oceananigans" => "This file was generated using " * oceananigans_versioninfo())

    if with_halos
        useful_attributes["output_includes_halos"] =
            "The outputs include data from the halo regions of the grid."
    end

    global_attributes = merge(useful_attributes, global_attributes)

    # Open the NetCDF dataset file
    dataset = NCDataset(filepath, mode, attrib=sort(collect(pairs(global_attributes)), by=first))

    # Only suffix dimension names when there are multiple grids;
    # for a single grid, use nothing so add_grid_suffix is a no-op.
    dim_grid_suffix(idx) = length(grids) == 1 ? nothing : idx

    # Merge default dimension attributes from all unique grids
    all_dim_attributes = Dict()
    for (grid_index, grid) in enumerate(grids)
        merge!(all_dim_attributes, default_dimension_attributes(grid, dimension_name_generator; grid_index=dim_grid_suffix(grid_index)))
    end
    output_attributes = merge(all_dim_attributes, default_output_attributes(model), output_attributes)

    # Define variables for each dimension and attributes if this is a new file.
    if mode == "c"
        # DateTime and TimeDate are both <: AbstractTime
        time_attrib = model.clock.time isa AbstractTime ?
            Dict("long_name" => "Time", "units" => "seconds since 2000-01-01 00:00:00") :
            Dict("long_name" => "Time", "units" => "seconds")

        create_time_dimension!(dataset, attrib=time_attrib, dimension_type=dimension_type)

        # Per-grid: dimensions, reconstruction data, metrics, immersed boundary
        time_independent_vars = Dict()
        time_independent_grid_map = Dict{String, Any}()

        for (grid_index, grid) in enumerate(grids)
            suffix = dim_grid_suffix(grid_index)
            dims = gather_dimensions(outputs, grid, indices, with_halos, dimension_name_generator; grid_index=suffix)
            create_spatial_dimensions!(dataset, dims, output_attributes; deflatelevel=1, dimension_type)

            write_grid_reconstruction_data!(dataset, grid, suffix; array_type, deflatelevel)

            if include_grid_metrics
                metrics = gather_grid_metrics(grid, indices, dimension_name_generator; grid_index=suffix)
                for name in keys(metrics)
                    time_independent_grid_map[name] = suffix
                end
                merge!(time_independent_vars, metrics)
            end

            if grid isa ImmersedBoundaryGrid
                ib_vars = gather_immersed_boundary(grid, indices, dimension_name_generator; grid_index=suffix)
                for name in keys(ib_vars)
                    time_independent_grid_map[name] = suffix
                end
                merge!(time_independent_vars, ib_vars)
            end
        end

        if !isempty(time_independent_vars)
            for (output_name, output) in sort(collect(pairs(time_independent_vars)), by=first)
                grid_index = time_independent_grid_map[output_name]
                output = construct_output(output, indices, with_halos)
                attrib = haskey(output_attributes, output_name) ? output_attributes[output_name] : Dict()
                materialized = materialize_output(output, model)

                define_output_variable!(model,
                                        dataset,
                                        materialized,
                                        output_name;
                                        array_type,
                                        deflatelevel,
                                        attrib,
                                        dimensions,
                                        filepath, # for better error messages
                                        dimension_name_generator,
                                        grid_index,
                                        time_dependent = false,
                                        with_halos,
                                        dimension_type)

                save_output!(dataset, output, model, output_name, array_type)
            end
        end

        for (output_name, output) in sort(collect(pairs(outputs)), by=first)
            grid_index = dim_grid_suffix(output_grid_map[output_name])
            attrib = haskey(output_attributes, output_name) ? output_attributes[output_name] : Dict()
            attrib = merge(attrib, Dict("grid_index" => output_grid_map[output_name]))
            materialized = materialize_output(output, model)

            define_output_variable!(model,
                                    dataset,
                                    materialized,
                                    output_name;
                                    array_type,
                                    deflatelevel,
                                    attrib,
                                    dimensions,
                                    filepath, # for better error messages
                                    dimension_name_generator,
                                    grid_index,
                                    time_dependent = true,
                                    with_halos,
                                    dimension_type)
        end

        sync(dataset)
    end

    close(dataset)

    return nothing
end

initialize_nc_file(ow::NetCDFWriter, model) = initialize_nc_file(model,
                                                                 ow.grids,
                                                                 ow.output_grid_map,
                                                                 ow.filepath,
                                                                 ow.outputs,
                                                                 ow.array_type,
                                                                 ow.indices,
                                                                 ow.global_attributes,
                                                                 ow.output_attributes,
                                                                 ow.dimensions,
                                                                 ow.with_halos,
                                                                 ow.include_grid_metrics,
                                                                 ow.overwrite_files,
                                                                 ow.deflatelevel,
                                                                 ow.dimension_name_generator,
                                                                 ow.dimension_type)

#####
##### Variable definition
#####

materialize_output(func, model) = func(model)
materialize_output(field::AbstractField, model) = field
materialize_output(particles::LagrangianParticles, model) = particles
materialize_output(output::StationColumns, model) = output
materialize_output(output::WindowedTimeAverage{<:AbstractField}, model) = output
materialize_output(output::TimeFilteredOutput, model) = output

""" Defines empty variables for 'custom' user-supplied `output`. """
function define_output_variable!(model, dataset, output, output_name; array_type,
                                 deflatelevel, attrib, dimension_name_generator,
                                 time_dependent, with_halos, grid_index=nothing,
                                 dimensions, filepath, dimension_type=Float64)

    if output_name ∉ keys(dimensions)
        msg = string("dimensions[$output_name] for output $output_name=$(typeof(output)) into $filepath" *
                     " must be provided when constructing NetCDFWriter")
        throw(ArgumentError(msg))
    end

    dims = dimensions[output_name]
    FT = eltype(array_type)
    all_dims = time_dependent ? (dims..., "time") : dims
    defVar(dataset, output_name, FT, all_dims; deflatelevel, attrib)

    return nothing
end

""" Defines empty field variable. """
Base.@nospecializeinfer function define_output_variable!(@nospecialize(model), dataset, @nospecialize(output::AbstractField), output_name; array_type,
                                                         deflatelevel, attrib, dimension_name_generator,
                                                         time_dependent, with_halos, grid_index=nothing,
                                                         dimensions, filepath, dimension_type=Float64)

    # Windowed fields (e.g. the free-surface displacement) are handled generically: their
    # windowed axes get a distinct dimension in `create_field_dimensions!` (see
    # `resolve_windowed_dim_name`), so no special-casing is needed here.
    defVar(dataset, output_name, output; array_type, time_dependent, with_halos, dimension_name_generator, deflatelevel, attrib, dimension_type, grid_index, write_data=false)
    return nothing
end

""" Defines empty field variable for `WindowedTimeAverage`s over fields. """
define_output_variable!(model, dataset, output::WindowedTimeAverage{<:AbstractField}, output_name; kwargs...) =
    define_output_variable!(model, dataset, output.operand, output_name; kwargs...)

""" Defines empty field variable for `TimeDerivative`s of fields. """
define_output_variable!(model, dataset, output::TimeDerivative, output_name; kwargs...) =
    define_output_variable!(model, dataset, output.operand, output_name; kwargs...)

""" Defines empty field variable for `TimeFilteredOutput`s over fields. """
define_output_variable!(model, dataset, output::TimeFilteredOutput, output_name; kwargs...) =
    define_output_variable!(model, dataset, output.operand, output_name; kwargs...)

""" Defines empty variable for particle trackting. """
function define_output_variable!(model, dataset, output::LagrangianParticles, output_name; array_type,
                                 deflatelevel, kwargs...)

    particle_fields = eltype(output.properties) |> fieldnames .|> string
    T = eltype(array_type)

    for particle_field in particle_fields
        defVar(dataset, particle_field, T, ("particle_id", "time"); deflatelevel)
    end

    return nothing
end

""" Defines the `station` dimension, the variables that describe the stations, and an empty variable for each field. """
function define_output_variable!(model, dataset, output::StationColumns, output_name; array_type, deflatelevel, attrib,
                                 dimension_name_generator, dimension_type, grid_index=nothing, kwargs...)

    defDim(dataset, "station", length(output.i))

    for (name, values) in pairs(output.stations)
        defVar(dataset, "station_$name", collect(values), ("station",))
    end

    for (name, field) in pairs(output.fields)
        dims = ("station",)

        if ndims(output.columns[name]) == 2
            k = output.vertical_indices[name]
            z = rnodes(output.grid, instantiated_location(field)...; indices=k)
            z_name = last(field_dimensions(field, dimension_name_generator; grid_index))
            z_name = resolve_windowed_dim_name(dataset, z_name, k, z, dimension_type)
            create_spatial_dimensions!(dataset, Dict(z_name => z), Dict(); dimension_type)
            dims = ("station", z_name)
        end

        defVar(dataset, string(name), eltype(array_type), (dims..., "time"); deflatelevel, attrib=add_location_attribute!(attrib, field))
    end

    return nothing
end

#####
##### Write output
#####

Base.open(nc::NetCDFWriter) = NCDataset(nc.filepath, "a")

# Saving outputs with no time dependence (e.g. grid metrics)
Base.@nospecializeinfer function save_output!(ds, @nospecialize(output), @nospecialize(model), output_name, array_type)
    fetched = fetch_output(output, model)
    data = convert_output(fetched, array_type)
    data = squeeze_reduced_dimensions(output, data)
    colons = Tuple(Colon() for _ in 1:ndims(data))
    ds[output_name][colons...] = data
    return nothing
end

# Writing already-fetched time-dependent output. Split from fetching (see `write_output!`) so
# every output can be fetched before a state-holding schedule like `FilteredTimeInterval` advances.
Base.@nospecializeinfer function write_time_dependent_output!(ds, @nospecialize(output), @nospecialize(data), time_index, output_name)
    data = squeeze_reduced_dimensions(output, data)
    colons = Tuple(Colon() for _ in 1:ndims(data))
    ds[output_name][colons..., time_index:time_index] = data
    return nothing
end

function write_time_dependent_output!(ds, output::LagrangianParticles, data, time_index, name)
    for (particle_field, vals) in pairs(data)
        ds[string(particle_field)][:, time_index] = vals
    end

    return nothing
end

function write_time_dependent_output!(ds, ::StationColumns, data, time_index, output_name)
    for (name, columns) in pairs(data)
        colons = ntuple(_ -> :, ndims(columns))
        ds[string(name)][colons..., time_index] = columns
    end

    return nothing
end

write_time_dependent_output!(ds, ::ConstantFields, data, time_index, output_name) = nothing

# Convert to a base Julia type (a float or DateTime).
float_or_date_time(t) = t
float_or_date_time(t::AbstractTime) = DateTime(t)

"""
    time_index_for_writing(ds, t, ow, filepath)

Return the index along the time dimension of `ds` at which output for time `t` should be
written, or `nothing` if it should not be written at all.

Output normally lands at the end of the time dimension. Picking up from a checkpoint written
before the last output rewinds the clock behind times the file already covers, though, and
appending then would leave the time axis unsorted. `ow.overwrite_snapshots` decides what happens
instead: if `true`, the index of the snapshot `t` belongs at is returned, and if `false`,
`nothing` is returned, keeping what the file already holds.
"""
function time_index_for_writing(ds, t, ow, filepath)
    time_index = length(ds["time"]) + 1

    # The common case: the clock is ahead of every time in the file, so output is appended.
    if time_index == 1 || ds["time"][time_index - 1] < t
        return time_index
    end

    if !ow.overwrite_snapshots
        @warn "Time $t is already covered by $filepath. Skipping output writing."
        return nothing
    end

    return something(findfirst(≥(t), collect(ds["time"])), time_index)
end

"""
    write_output!(ow::NetCDFWriter, model)

Write output to netcdf file `output_writer.filepath` at specified intervals. Increments the `time` dimension
every time an output is written to the file.
"""
function Oceananigans.write_output!(ow::NetCDFWriter, model::AbstractModel)
    wait(ow)
    model.clock.iteration == 0 && !has_initial_output(ow.schedule) && return nothing

    # Ensure the writer is initialized before writing
    initialize!(ow, model)

    # Start a new file if the file_splitting(model) is true
    ow.file_splitting(model) && start_next_file(model, ow)
    update_file_splitting_schedule!(ow.file_splitting, ow.filepath)

    verbose, filepath = ow.verbose, ow.filepath

    if verbose
        @info "Writing to NetCDF: $filepath..."
        # Time and file size before computing any outputs.
        t0, sz0 = time_ns(), filesize(filepath)
    end

    # Every output is fetched before the output time is computed: for a schedule like
    # `FilteredTimeInterval`, computing the output time also advances internal state that fetching
    # still depends on (which frame's accumulated sum is "current").
    fetched = OrderedDict(output_name => fetch_and_convert_output(output, model, ow) for (output_name, output) in ow.outputs)

    t = float_or_date_time(output_time(model.clock, ow.schedule))

    write_to_disk!(ow) do
        ds = open(ow)
        time_index = time_index_for_writing(ds, t, ow, filepath)

        if isnothing(time_index)
            close(ds)
            return nothing
        end

        ds["time"][time_index] = t

        verbose && @info "Writing NetCDF outputs at time index $(time_index): $(keys(ow.outputs))..."

        for (output_name, output) in ow.outputs
            write_time_dependent_output!(ds, output, fetched[output_name], time_index, output_name)
        end

        sync(ds)
        close(ds)

        if verbose
            t1, sz1 = time_ns(), filesize(filepath)
            @info @sprintf("Writing done: time=%s, size=%s, Δsize=%s",
                           prettytime((t1-t0)/1e9), pretty_filesize(sz1), pretty_filesize(sz1-sz0))
        end
    end

    return nothing
end

#####
##### Show
#####

Base.summary(ow::NetCDFWriter) =
    string("NetCDFWriter writing ", prettykeys(ow.outputs), " to ", ow.filepath, " on ", summary(ow.schedule))

"""
    planned_dimensions(ow::NetCDFWriter)

Return the NetCDF dimensions `ow` will declare when it creates its file, mapping each
dimension name to its length, in the order `create_spatial_dimensions!` declares them.
Used to show a writer whose file does not exist yet.
"""
function planned_dimensions(ow::NetCDFWriter)
    planned = OrderedDict{String, Int}("time" => 0)

    for (grid_index, grid) in enumerate(ow.grids)
        suffix = length(ow.grids) == 1 ? nothing : grid_index
        dims = gather_dimensions(ow.outputs, grid, ow.indices, ow.with_halos,
                                 ow.dimension_name_generator; grid_index=suffix)

        for (var_name, entry) in dims
            var_name == "" && continue
            arr, var_dims = entry isa NamedTuple ? (entry.array, entry.dims) : (entry, (var_name,))
            isnothing(arr) && continue

            for (axis, dim_name) in enumerate(var_dims)
                get!(planned, dim_name, size(arr, axis))
            end
        end
    end

    return planned
end

""" Formats `name => length` pairs as, e.g., "time(0), x_caa(16), z_aac(16)". """
show_dimensions(dimensions) = join(("$dim_name($dim_length)" for (dim_name, dim_length) in dimensions), ", ")

function Base.show(io::IO, ow::NetCDFWriter)
    file_exists = isfile(ow.filepath)

    dims = if file_exists
        NCDataset(ow.filepath, "r") do ds
            show_dimensions(ds.dim)
        end
    else
        show_dimensions(planned_dimensions(ow))
    end

    file_size_str = file_exists ? pretty_filesize(filesize(ow.filepath)) : "(file not yet created)"

    averaging_schedule = output_averaging_schedule(ow)
    num_outputs = length(ow.outputs)

    print(io, "NetCDFWriter scheduled on $(summary(ow.schedule)):", "\n",
              "├── filepath: ", relpath(ow.filepath), "\n",
              "├── dimensions: $dims", "\n",
              "├── $num_outputs outputs: ", prettykeys(ow.outputs), show_averaging_schedule(averaging_schedule), "\n",
              "├── array_type: ", show_array_type(ow.array_type), "\n",
              "├── file_splitting: ", summary(ow.file_splitting), "\n",
              "└── file size: ", file_size_str)
end

#####
##### File splitting
#####

function start_next_file(model, ow::NetCDFWriter)
    verbose = ow.verbose

    verbose && @info begin
        schedule_type = summary(ow.file_splitting)
        "Splitting output because $(schedule_type) is activated."
    end

    if ow.part == 1
        part1_path = replace(ow.filepath, r".nc$" => "_part1.nc")
        verbose && @info "Renaming first part: $(ow.filepath) -> $part1_path"
        mv(ow.filepath, part1_path, force=ow.overwrite_files)
        ow.filepath = part1_path
    end

    ow.part += 1
    ow.filepath = replace(ow.filepath, r"part\d+.nc$" => "part" * string(ow.part) * ".nc")
    ow.overwrite_files && isfile(ow.filepath) && rm(ow.filepath, force=true)
    verbose && @info "Now writing to: $(ow.filepath)"

    initialize_nc_file(ow, model)

    return nothing
end
