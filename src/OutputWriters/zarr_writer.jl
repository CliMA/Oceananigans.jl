#####
##### ZarrWriter functionality is implemented in ext/OceananigansZarrExt
#####

#####
##### ZarrWriter struct definition
#####
mutable struct ZarrWriter{O, T, S, A, FS, C, CH, G, DN, DT} <: AbstractOutputWriter
    filepath :: String
    store :: S
    grids :: G
    output_grid_map :: Dict{String, Union{Int, Nothing}}
    outputs :: O
    schedule :: T
    array_type :: A
    indices :: Tuple
    global_attributes :: Dict{String, Any}
    output_attributes :: Dict{String, Any}
    dimensions :: Dict{String, Any}
    with_halos :: Bool
    include_grid_metrics :: Bool
    overwrite_files :: Bool
    verbose :: Bool
    part :: Int
    file_splitting :: FS
    compressor :: C
    chunks :: CH
    dimension_name_generator :: DN
    dimension_type :: DT
    initialized :: Bool
    asynchronous :: Bool
    task :: Union{Nothing, Task}
    host_buffers :: IdDict{Any, Any}
end

# method in OceananigansZarrExt
"""
    ZarrWriter(model, outputs; filename, schedule,
               dir = ".",
               indices = (:, :, :),
               global_attributes = Dict(),
               output_attributes = Dict(),
               dimensions = Dict(),
               with_halos = false,
               include_grid_metrics = true,
               array_type = Array{Float32},
               file_splitting = NoFileSplitting(),
               dimension_name_generator = trilocation_dim_name,
               dimension_type = Float64,
               overwrite_files = false,
               verbose = false,
               part = 1,
               store = nothing,
               chunks = nothing,
               compressor = nothing,
               asynchronous = false)

Construct a `ZarrWriter` for an Oceananigans `model` that writes `label, output` pairs in
`outputs` to a Zarr store.

!!! note "Zarr required"
    `ZarrWriter` requires Zarr.jl to be loaded: `using Zarr`

The argument `outputs` may be a `Dict` or `NamedTuple`. The keys of `outputs` are symbols
or strings that name output data. The values of `outputs` are `AbstractField`s,
`AbstractOperation`s, `Reduction`s, `WindowedTimeAverage`s, `TimeDerivative`s, or functions
that take a `model` and return data.

Each output is stored as a chunked Zarr array of shape `(field_dims..., time)`, growing
along the time axis. A top-level `time` array tracks simulation time at each step. Grid
reconstruction data is stored under a `grid/` subgroup; multi-grid writers use
`grid_1/`, `grid_2/`, ... .

Keyword arguments
=================

## Filenaming / storage

- `filename` (required unless `store` is provided): Name of the Zarr store. `".zarr"` is
                appended if not present. On distributed architectures the local rank is
                *not* appended — all ranks write into the same store.

- `dir`: Directory to save output to. Default: `"."` (current working directory).

- `store`: Pre-constructed Zarr store (e.g. `Zarr.DictStore()`, `Zarr.S3Store(...)`).
           If provided, `filename` and `dir` are ignored. `Zarr.ZipStore` is *not*
           accepted — it is read-only in Zarr.jl; write to a `DirectoryStore` and finalize
           with `Zarr.writezip(io, writer.store)` if you want a single-file artifact.

## Output frequency and time-averaging

- `schedule` (required): `AbstractSchedule` that determines when output is saved.

## Slicing and type conversion prior to output

- `indices`: Tuple of `Colon`, `UnitRange`, or `Int` specifying the slice of each field to
             write. Default: `(:, :, :)`.

- `with_halos`: Whether to include halo regions. Default: `false`.

- `grid`: A grid onto which every field output is interpolated with [`interpolated_field`](@ref)
          before it is written; `indices` and `with_halos` then refer to `grid`. Fields already on `grid`
          are written as they are. The components of a horizontal vector on a rotated grid must be
          interpolated together with `interpolated_vector((u, v), grid)`. Default: `nothing`, which
          writes each output on its own grid.

- `global_attributes`: Metadata to store on the root Zarr group.

- `output_attributes`: Attributes to add to individual output arrays.

- `dimensions`: Dimension names for non-field outputs.

- `array_type`: The array type. Only `eltype(array_type)` is used — it sets the Zarr
                array's on-disk `dtype`, which is fixed for the array's lifetime. Default:
                `Array{Float32}`.

## Chunking and compression

- `chunks`: Chunk shape of every output array, whose time axis is last. Default `nothing`
            chooses the full local extent on each spatial axis for serial runs, the GCD of
            local extents across ranks for distributed runs, and one output time per chunk.
            Each spatial component must divide every rank's local extent along its axis.
            Accepted forms:
              - a `NamedTuple` keyed by any of `x`, `y`, `z`, `time`, e.g. `(; time = 60)` or
                `(; x = 4, y = 4, time = 60)`. Axes not given take the default; spatial keys
                for axes an output lacks (reduced dimensions) are ignored, as are all spatial
                keys for non-field outputs.
              - a positional tuple whose length is the rank of every output (spatial chunks,
                one output time per chunk), or the rank plus one for every output (the last
                entry is the time chunk).
            The time chunk also applies to the `time` array. A time chunk larger than one
            means fewer, larger objects, at the cost of rewriting the open chunk at every
            write. Applies to new stores only; appending to an existing store keeps its chunks.

- `compressor`: A Zarr compressor (e.g. `Zarr.BloscCompressor()`, `Zarr.ZlibCompressor()`)
                or `nothing` for no compression. Default: `nothing`.

## File management

- `file_splitting`: Schedule for splitting the output store into successive parts. Options
                    include `NoFileSplitting()` (default), `FileSizeLimit(sz)`,
                    `TimeInterval(Δt)`.

- `overwrite_files`: Remove an existing store before writing. Default: `false`. When
                     `false` and the store already exists, the writer appends new
                     timesteps to the existing time axis.

## Miscellaneous

- `verbose`: Log compute/write times and sizes. Default: `false`.

- `part`: Starting part number for file splitting. Default: `1`.

- `include_grid_metrics`: Include grid metrics such as grid spacings, areas, and volumes as
                          additional variables. Default: `true`. Note that even with
                          `include_grid_metrics = false`, core grid coordinates are still saved.

- `dimension_type`: Element type for coordinate and time arrays. Default: `Float64`.

- `asynchronous`: Write to disk on a background task while the simulation continues. Not supported on
                  distributed architectures. Default: `false`.

- `dimension_name_generator`: A function with signature `(var_name, grid, LX, LY, LZ, dim)` where `dim` is
                              either `Val(:x)`, `Val(:y)`, or `Val(:z)` that returns a string corresponding
                              to the name of the dimension `var_name` on `grid` with location `(LX, LY, LZ)`
                              along `dim`. This advanced option can be used to rename dimensions and variables
                              to satisfy certain naming conventions. Default: `trilocation_dim_name`.

Reading output back
===================

A serial reader works on any `ZarrWriter` output, including output produced by a
distributed-MPI run:

Load `Oceananigans` and `Zarr`, then construct a `FieldTimeSeries` from the store path
and output name.

Convert a `DirectoryStore` to a single zip file at the end of a run:

Use `Zarr.writezip` to convert a completed `DirectoryStore` to a zip archive.
"""
function ZarrWriter(model, outputs; kw...)
    error("""
    ZarrWriter is provided via an extension and requires Zarr.

    Fix:
      julia> using Zarr

      julia> ZarrWriter(...)

    If Zarr isn't installed:
      julia> using Pkg; Pkg.add("Zarr")
    """)
end

# Hooks implemented by OceananigansZarrExt.
function initialize_zarr_store! end
function write_zarr_grid_reconstruction! end
function reconstruct_zarr_grid end
