module OceananigansBenchmarks

export
    # Benchmark cases
    earth_ocean,
    nonhydrostatic_box,

    # Benchmark utilities
    many_time_steps!,
    benchmark_time_stepping,
    run_benchmark_simulation,
    run_io_benchmark,
    run_read_benchmark,
    path_size,
    BenchmarkResult,
    SimulationResult,
    IOBenchmarkResult,
    ReadBenchmarkResult,
    BenchmarkMetadata

using Dates
using JLD2
using Printf
using Statistics

using Oceananigans
using Oceananigans.Architectures: architecture, child_architecture
using Oceananigans.Diagnostics: hasnan
using Oceananigans.OrthogonalSphericalShellGrids: RotatedLatitudeLongitudeGrid
using Oceananigans.OutputWriters: write_output!
using Oceananigans.Solvers: ConjugateGradientPoissonSolver, iteration
using Oceananigans.Units
using Oceananigans.Utils: sync_device!

using NCDatasets
using Zarr

using Zarr

using DataDeps

using CUDA: CUDA
# Compatibility for CUDA v5 and v6
if isdefined(CUDA, :CUDACore)
    using CUDA: CUDACore
else
    const CUDACore = CUDA
end

const BATHYMETRY_URL = "https://github.com/simone-silvestri/OceananigansArtifacts.jl/raw/ss/bathymetry-for-benchmarks/bathymetry_for_benchmarks"

function __init__()
    ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"

    register(DataDep("benchmark_bathymetry",
        "Regridded bathymetry for Oceananigans benchmarks",
        ["$BATHYMETRY_URL/bathymetry_tripolar_180x90.jld2",
         "$BATHYMETRY_URL/bathymetry_tripolar_360x180.jld2",
         "$BATHYMETRY_URL/bathymetry_tripolar_720x360.jld2",
         "$BATHYMETRY_URL/bathymetry_latlon_360x180.jld2"],
        "aeeabbb81bde896b0b1c1a9d749039d564fe5e7b8870853397b9ed0ebad39667"
    ))
end

# Base functionalities
include("metadata.jl")
include("result.jl")
include("timestepping.jl")
include("utils.jl")

# Benchmark cases
include("earth_ocean.jl")
include("nonhydrostatic_box.jl")

end # module
