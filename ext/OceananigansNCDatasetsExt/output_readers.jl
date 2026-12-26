#####
##### Reading FieldTimeSeries from NetCDF Files
#####

using Oceananigans: instantiated_location
using Oceananigans.BoundaryConditions: FieldBoundaryConditions
using Oceananigans.Grids: offset_data
using Oceananigans.Utils: @apply_regionally

#####
##### FieldTimeSeries from NetCDF
#####

function OutputReaders.FieldTimeSeries(typed_path::NetCDFPath, name::String;
                                       backend = InMemory(),
                                       architecture = CPU(),
                                       grid = nothing,
                                       location = nothing,
                                       boundary_conditions = UnspecifiedBoundaryConditions(),
                                       time_indexing = Linear(),
                                       iterations = nothing,
                                       times = nothing,
                                       reader_kw = NamedTuple())

    path = typed_path.path
    file = NCDataset(path; reader_kw...)

    indices = try
        file[name].attrib["indices"] |> materialize_from_netcdf
    catch
        (:, :, :)
    end

    # Read the grid from the file on the correct architecture
    grid_index = try file[name].attrib["grid_index"] catch; 1 end
    isnothing(grid) && (grid = reconstruct_grid(file; grid_index, architecture))

    isnothing(location) && (location = file[name].attrib["location"] |> materialize_from_netcdf)
    LX, LY, LZ = location
    loc = (LX(), LY(), LZ())

    @warn "Reading boundary conditions from NetCDF files is not supported for FieldTimeSeries. Using default FieldBoundaryConditions for `grid` and `location`."
    boundary_conditions = FieldBoundaryConditions(grid, loc)

    isnothing(times) && (times = file["time"] |> collect)

    Nt = time_indices_length(backend, times)
    data = new_data(eltype(grid), grid, loc, indices, Nt)

    runtime_backend = build_runtime_backend(backend, grid, loc, indices, times, path, name, time_indexing, boundary_conditions, reader_kw)
    time_series = FieldTimeSeries{LX, LY, LZ}(data, grid, runtime_backend, boundary_conditions, indices,
                                              times, path, name, time_indexing, reader_kw)

    set!(time_series, path, name)
    close(file)

    return time_series
end

iterations_from_file(file::NCDataset) = 1:length(keys(file["time"][:]))

function find_time_index(t, file_times, Δt)
    # Find the index in file_times that is closest to t
    for (i, file_time) in enumerate(file_times)
        if abs(time_difference_in_seconds(file_time, t)) < Δt / 2
            return i
        end
    end
    return nothing
end

function OutputReaders.set_from_netcdf!(fts::InMemoryFTS, path::String, name; warn_missing_data=true)
    file = NCDataset(path)
    file_iterations = iterations_from_file(file)
    file_times = collect(file["time"])

    # A timescale for comparisons, in seconds so a calendar axis works too
    Δt = length(file_times) > 1 ?
        mean(time_difference_in_seconds(file_times[n + 1], file_times[n]) for n in 1:length(file_times) - 1) : 1.0

    arch = architecture(fts)

    # TODO: a potential optimization here might be to load
    # all of the data into a single array, and then transfer that
    # to parent(fts).

    # Index times on the CPU
    cpu_times = on_architecture(CPU(), fts.times)
    grid = on_architecture(arch, fts.grid)
    for n in time_indices(fts)
        t = cpu_times[n]
        file_index = find_time_index(t, file_times, Δt)

        if isnothing(file_index) # the time does not exist in the file
            if warn_missing_data
                msg = "No data found for time $t and time index $n\n"
                msg *= @sprintf("for field %s at path %s", file.path, name)
                @warn msg
            end
        else
            file_iter = file_iterations[file_index]

            # Load field data on the appropriate architecture
            field_n = Field(instantiated_location(fts), file, name, file_iter;
                            grid,
                            architecture = arch,
                            fts.indices,
                            fts.boundary_conditions)

            set!(fts[n], field_n)
        end
    end
    close(file)

    return nothing
end

"""
    Field(location, file::NCDataset, name::String, iter;
          grid = nothing,
          architecture = nothing,
          indices = (:, :, :),
          boundary_conditions = nothing,
          reader_kw = NamedTuple())

Load a field called `name` saved in a NetCDF file at `path` at `iter`ation.
Unless specified, the `grid` is loaded from `path`.
"""
function Fields.Field(location, file::NCDataset, name::String, iter;
                      grid = nothing,
                      architecture = nothing,
                      indices = (:, :, :),
                      boundary_conditions = nothing,
                      reader_kw = NamedTuple())

    # Default to CPU if neither architecture nor grid is specified
    if isnothing(architecture)
        if isnothing(grid)
            architecture = CPU()
        else
            architecture = Architectures.architecture(grid)
        end
    end

    grid_index = try file[name].attrib["grid_index"] catch; 1 end
    isnothing(grid) && (grid = reconstruct_grid(file; grid_index, architecture))
    variable_dimensions = dimnames(file[name])
    time_slice = (ntuple(_ -> :, length(variable_dimensions)-1)..., iter)
    raw_data = file[name][time_slice...]
    raw_inflated_data = inflate_reduced_dimensions(raw_data, location, grid)

    # Change grid to specified architecture?
    grid = on_architecture(architecture, grid)
    raw_inflated_data = on_architecture(architecture, raw_inflated_data)
    @apply_regionally data = offset_data(raw_inflated_data, grid, location, indices)

    return Field(location, grid; boundary_conditions, indices, data)
end
