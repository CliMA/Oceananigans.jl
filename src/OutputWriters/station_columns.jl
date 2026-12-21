using KernelAbstractions: @kernel, @index
using Oceananigans.Architectures: convert_to_device, device
using Oceananigans.Fields: indices
using Oceananigans.Grids: z_domain, ξnode, ηnode
using Oceananigans.Utils: prettykeys

struct StationColumns{G, F, I, K, C, S}
    grid :: G
    fields :: F
    i :: I
    j :: I
    vertical_indices :: K
    columns :: C
    stations :: S
end

"""
$(SIGNATURES)

Return an output that holds the columns of `fields` at the horizontal indices `(i[n], j[n])`, one for each
station `n`. It can be written by [`NetCDFWriter`](@ref) and [`JLD2Writer`](@ref). The columns span the interior
of the grid, whatever the `indices` and `with_halos` of the writer.

A NetCDF file has one variable for each field, named as in `fields`, with dimensions `(station, z, time)`, or
`(station, time)` for fields with a single vertical level such as the free surface displacement. The variables
`station_i`, `station_j`, `station_bottom_height` and the horizontal coordinates of the cell centers, for example
`station_x` and `station_y`, describe the stations. One NetCDF file can hold one `StationColumns`.

A JLD2 file has a `NamedTuple` with an array for each field at each iteration, and describes the stations
in `timeseries/\$name/serialized/stations`.

Arguments
=========

- `fields`: `NamedTuple` of `Field`s or `AbstractOperation`s on the same grid.

- `i`, `j`: Vectors of the horizontal indices of the stations.

- `attributes`: `NamedTuple` of vectors with one value for each station, which are written once along with the
                description of the stations. For example, `attributes = (; name = ["A", "B"])` is written
                to `station_name` in a NetCDF file. Default: `NamedTuple()`.

Example
=======

```jldoctest
using Oceananigans

grid = RectilinearGrid(size=(8, 8, 4), extent=(1, 1, 1))
model = HydrostaticFreeSurfaceModel(grid; tracers=(:T, :S))
T, S = model.tracers
η = model.free_surface.displacement

StationColumns((; T, S, η), [2, 5], [3, 7]; attributes = (; name = ["A", "B"]))

# output
StationColumns of (T, S, η) at 2 stations
```
"""
function StationColumns(fields::NamedTuple, i, j; attributes = NamedTuple())
    all(values -> length(values) == length(i), (j, attributes...)) ||
        throw(ArgumentError("i, j and each of the attributes must have one value for each station"))

    grid = first(fields).grid
    field_indices = map(field -> output_indices(field, (1:size(grid, 1), 1:size(grid, 2), :), false), fields)

    for (name, (i_range, j_range, _)) in pairs(field_indices)
        all(in(i_range), i) && all(in(j_range), j) ||
            throw(ArgumentError("station indices must lie within ($i_range, $j_range) to output $name"))
    end

    arch = architecture(grid)
    vertical_indices = map(last, field_indices)

    columns = map(fields, vertical_indices) do field, k
        single_level = location(field, 3) === Nothing || topology(grid, 3) === Flat ||
                       (indices(field)[3] isa UnitRange && length(k) == 1)
        return single_level ? zeros(arch, eltype(field), length(i)) : zeros(arch, eltype(field), length(i), length(k))
    end

    stations = merge(station_description(on_architecture(CPU(), grid), i, j), attributes)
    device_i, device_j = on_architecture(arch, (collect(Int, i), collect(Int, j)))

    return StationColumns(grid, fields, device_i, device_j, vertical_indices, columns, stations)
end

function station_description(grid, i, j)
    domain_bottom = topology(grid, 3) === Flat ? nothing : first(z_domain(grid))
    bottom_heights = grid isa PCBorGFBIBG ? bottom_height_field(grid) : fill(domain_bottom, size(grid, 1), size(grid, 2), 1)

    x = [ξnode(iₙ, jₙ, 1, grid, c, c, c) for (iₙ, jₙ) in zip(i, j)]
    y = [ηnode(iₙ, jₙ, 1, grid, c, c, c) for (iₙ, jₙ) in zip(i, j)]
    bottom_height = [bottom_heights[iₙ, jₙ, 1] for (iₙ, jₙ) in zip(i, j)]

    description = (:i => collect(i), :j => collect(j), ξname(grid) => x, ηname(grid) => y, :bottom_height => bottom_height)

    # nodes and heights are `nothing` in `Flat` directions
    return NamedTuple(name => values for (name, values) in description if eltype(values) !== Nothing)
end

Grids.grid(output::StationColumns) = output.grid

Base.summary(output::StationColumns) = string("StationColumns of ", prettykeys(output.fields), " at ", length(output.i), " stations")
Base.show(io::IO, output::StationColumns) = print(io, summary(output))

@kernel function _gather_columns!(columns, field, i, j, k₀)
    n, k = @index(Global, NTuple)
    @inbounds columns[n, k] = field[i[n], j[n], k₀ + k]
end

function fetch_output(output::StationColumns, model)
    arch = architecture(output.grid)
    gather_columns! = _gather_columns!(device(arch))

    for (name, field) in pairs(output.fields)
        compute_at!(field, time(model))
        k = output.vertical_indices[name]
        args = convert_to_device(arch, (output.columns[name], field, output.i, output.j, first(k) - 1))
        # a dynamic ndrange lets any number of stations use the same compiled kernel
        gather_columns!(args...; ndrange = (length(output.i), length(k)))
    end

    return output.columns
end
