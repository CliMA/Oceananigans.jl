#####
##### Oceananigans Benchmark Script
#####
##### This script runs benchmark cases with configurable parameters
##### via command-line arguments. Default device is GPU.
#####
##### Modes:
#####   - benchmark: Quick performance benchmarks (default)
#####   - simulate: Full runs with output for validation
#####   - io: IO-heavy benchmarks measuring 3D output performance
#####   - read: Benchmark reading a previously-written store (across jld2 / netcdf / zarr)
#####
##### Usage (benchmark mode):
#####   julia --project run_benchmarks.jl                                    # Default: 360x180x50, GPU, Float32
#####   julia --project run_benchmarks.jl --size=180x90x25                   # Smaller grid on GPU
#####   julia --project run_benchmarks.jl --size="180x90x25, 360x180x50"     # Multiple sizes
#####   julia --project run_benchmarks.jl --device=CPU --size=90x45x10       # CPU benchmark
#####
##### Usage (nonhydrostatic case):
#####   julia --project run_benchmarks.jl --case=nonhydrostatic --size=64x64x64 --pressure_solver="FFT, FourierTridiagonal, ConjugateGradient"
#####
##### Usage (simulate mode):
#####   julia --project run_benchmarks.jl --mode=simulate --size=360x180x50 --stop_time=24.0
#####
##### Usage (io mode):
#####   julia --project run_benchmarks.jl --mode=io --size=360x180x50 --output_iteration_interval=1
#####   julia --project run_benchmarks.jl --mode=io --device=CPU --size=90x45x10 --time_steps=10 --output_iteration_interval=2
#####   julia --project run_benchmarks.jl --mode=io --output_format=zarr --zarr_chunks=auto
#####   julia --project run_benchmarks.jl --mode=io --output_format=zarr --zarr_chunks=45x45x10
#####
##### Usage (read mode):
#####   julia --project run_benchmarks.jl --mode=read --format=zarr --size=90x45x10 --time_steps=10
#####   julia --project run_benchmarks.jl --mode=read --format=jld2
#####

using ArgParse: @add_arg_table!, ArgParseSettings, parse_args
using OceananigansBenchmarks: earth_ocean, nonhydrostatic_box, benchmark_time_stepping, run_benchmark_simulation,
    run_io_benchmark, run_read_benchmark,
    BenchmarkResult, SimulationResult, IOBenchmarkResult, ReadBenchmarkResult
using JSON: JSON
using Oceananigans
using Oceananigans.DistributedComputations: Distributed, Partition, @root, @onrank, @handshake, mpi_rank, mpi_size

using CUDA

using Oceananigans.TurbulenceClosures: CATKEVerticalDiffusivity, SmagorinskyLilly,
    IsopycnalSkewSymmetricDiffusivity, HorizontalScalarBiharmonicDiffusivity

using Printf: @printf, @sprintf
using Dates: DateTime, now, UTC

#####
##### Argument parsing
#####

function parse_commandline()
    s = ArgParseSettings(
        description = "Run Oceananigans benchmarks with configurable parameters.",
        version = "0.1.0",
        add_version = true
    )

    @add_arg_table! s begin
        "--mode"
            help = "Mode: 'benchmark' for quick performance tests, 'simulate' for full runs with output, 'io' for IO-heavy benchmarks, 'read' for read-performance benchmarks"
            arg_type = String
            default = "benchmark"

        "--size"
            help = "Grid size as NxxNyxNz (e.g., 360x180x50). " *
                   "Multiple sizes can be specified as comma-separated list."
            arg_type = String
            default = "360x180x50"

        "--device"
            help = "Device to run on: CPU or GPU"
            arg_type = String
            default = "GPU"

        "--distributed"
            help = "Use distributed architecture."
            action = :store_true

        "--no_load_balancing"
            help = "Run the distributed benchmark withought automatic load balancing of partitions"
            action = :store_true

        "--partition"
            help = "Partition for distributed architecture as Rx x Ry x Rz (e.g., 2x2x1). Ignored unless --distributed is set."
            arg_type = String
            default = "2x2x1"

        "--case"
            help = "Benchmark case: earth_ocean or nonhydrostatic"
            arg_type = String
            default = "earth_ocean"

        "--pressure_solver"
            help = "Pressure solver (nonhydrostatic case only): FFT (uniform grid), " *
                   "FourierTridiagonal (grid stretched in z), or ConjugateGradient (immersed seamount). " *
                   "Multiple solvers can be specified as comma-separated list."
            arg_type = String
            default = "FFT"

        "--grid_type"
            help = "Grid type: tripolar, lat_lon (no bathymetry), or immersed_lat_lon (with bathymetry)"
            arg_type = String
            default = "tripolar"

        "--float_type"
            help = "Floating point type: Float32 or Float64. " *
                   "Multiple types can be specified as comma-separated list."
            arg_type = String
            default = "Float64"

        "--zstar_coordinate"
            help = "Using ZStarCoordinate: true or false. " *
                   "Multiple values can be specified as comma-separated list."
            arg_type = String
            default = "false"

        "--momentum_advection"
            help = "Momentum advection scheme: WENOVectorInvariant5, WENOVectorInvariant9. " *
                   "Multiple schemes can be specified as comma-separated list."
            arg_type = String
            default = "WENOVectorInvariantDefault"

        "--tracer_advection"
            help = "Tracer advection scheme: WENO5, WENO7, WENO9, Centered2. " *
                   "Multiple schemes can be specified as comma-separated list."
            arg_type = String
            default = "WENO7"

        "--closure"
            help = "Turbulence closure: nothing, CATKE, SmagorinskyLilly, " *
                   "CATKE+Biharmonic, CATKE+GM+Biharmonic. " *
                   "Multiple closures can be specified as comma-separated list " *
                   "(use semicolons to separate multiple compound closures)."
            arg_type = String
            default = "CATKE"

        "--timestepper"
            help = "Time stepping scheme: SplitRungeKutta3, QuasiAdamsBashforth2"
            arg_type = String
            default = "SplitRungeKutta3"

        "--time_steps"
            help = "Number of time steps (benchmark mode only)"
            arg_type = Int
            default = 100

        "--warmup_steps"
            help = "Number of warmup time steps (benchmark mode only)"
            arg_type = Int
            default = 5

        "--samples"
            help = "Number of timing windows of `time_steps` steps each; the minimum is reported (benchmark mode only)"
            arg_type = Int
            default = 1

        "--dt"
            help = "Time step size in seconds"
            arg_type = Float64
            default = 60.0

        "--stop_time"
            help = "Simulation stop time in hours (simulate mode only)"
            arg_type = Float64
            default = 24.0

        "--output_interval"
            help = "Output interval in hours (simulate mode only)"
            arg_type = Float64
            default = 1.0

        "--output"
            help = "Output JSON filename for benchmark results"
            arg_type = String
            default = "benchmark_results.json"

        "--output_dir"
            help = "Directory for simulation output files (simulate and io modes)"
            arg_type = String
            default = "."

        "--output_iteration_interval"
            help = "Output iteration interval for IO benchmark mode (e.g., 1, 2, 6, 144)"
            arg_type = Int
            default = 1

        "--output_format"
            help = "Output file format for IO benchmark mode: jld2, netcdf, or zarr"
            arg_type = String
            default = "jld2"

        "--format"
            help = "File format for read benchmark mode: jld2, netcdf, or zarr"
            arg_type = String
            default = "zarr"

        "--zarr_chunks"
            help = "Spatial chunk shape for ZarrWriter when output_format=zarr. " *
                   "Either 'auto' (default; let the writer choose) or 'NxxNyxNz' (e.g. '64x64x16')."
            arg_type = String
            default = "auto"

        "--read_variable"
            help = "Variable name to construct as FieldTimeSeries in read mode"
            arg_type = String
            default = "T"

        "--tracers"
            help = "Tracer names as comma-separated list (e.g., T,S or T,S,C1,C2,C3)"
            arg_type = String
            default = "T,S"

        "--group"
            help = "Benchmark group name for chart organization (e.g., 'Resolution Sweep')"
            arg_type = String
            default = ""

        "--clear"
            help = "Clear existing results file before writing"
            action = :store_true
    end

    return parse_args(s)
end

#####
##### Parsing utilities for comma-separated lists
#####

"""
    parse_list(str)

Parse a comma-separated string into a vector of trimmed strings.
"""
function parse_list(str::AbstractString)
    return [strip(s) for s in split(str, ",")]
end

"""
    parse_size(size_str)

Parse a size string into a tuple (Nx, Ny, Nz).
Format: "NxxNyxNz" (e.g., "360x180x50").
"""
function parse_size(size_str)
    parts = split(size_str, "x")
    length(parts) == 3 || error("Invalid size: $size_str. Use NxxNyxNz (e.g., 360x180x50).")
    return Tuple(parse(Int, p) for p in parts)
end

"""
    parse_zarr_chunks(chunks_str)

Parse a Zarr chunk-shape string into either `nothing` (auto) or a tuple `(Nx, Ny, Nz)`.
Accepts `"auto"` or `"NxxNyxNz"` (e.g., `"64x64x16"`).
"""
function parse_zarr_chunks(chunks_str::AbstractString)
    lowercase(strip(chunks_str)) == "auto" && return nothing
    return parse_size(chunks_str)
end

#####
##### Factory functions to create schemes from names
#####

make_architecture(name) = (@eval $(Symbol(name)))()
make_float_type(name) = @eval $(Symbol(name))

function make_momentum_advection(name, FT)
    name == "nothing" && return nothing

    if name == "WENOVectorInvariantDefault"
        return WENOVectorInvariant(FT)
    end

    m = match(r"^WENOVectorInvariant(\d+)$", name)
    if !isnothing(m)
        order = parse(Int, m[1])
        return WENOVectorInvariant(FT; order)
    end

    error("Unknown momentum advection: $name. Use WENOVectorInvariantDefault, WENOVectorInvariant5, WENOVectorInvariant9.")
end

function make_tracer_advection(name, FT)
    name == "nothing" && return nothing

    m = match(r"^([A-Za-z]+)(\d+)$", name)
    isnothing(m) && error("Unknown tracer advection: $name. Use WENO5, WENO7, WENO9, Centered2.")
    scheme = @eval $(Symbol(m[1]))
    order = parse(Int, m[2])
    return scheme(FT; order)
end

function make_closure(name, FT)
    name == "nothing" && return nothing
    name == "CATKE" && return CATKEVerticalDiffusivity(FT)
    name == "SmagorinskyLilly" && return SmagorinskyLilly(FT)
    name == "CATKE+Biharmonic" && return (CATKEVerticalDiffusivity(FT),
                                          HorizontalScalarBiharmonicDiffusivity(FT; ν=1e12))
    name == "CATKE+GM+Biharmonic" && return (CATKEVerticalDiffusivity(FT),
                                             IsopycnalSkewSymmetricDiffusivity(FT; κ_skew=1e3, κ_symmetric=1e3),
                                             HorizontalScalarBiharmonicDiffusivity(FT; ν=1e12))
    error("Unknown closure: $name. Use nothing, CATKE, SmagorinskyLilly, CATKE+Biharmonic, CATKE+GM+Biharmonic.")
end

make_timestepper(name) = Symbol(name)

#####
##### Main benchmarking logic
#####

function run_benchmarks(args)
    mode = args["mode"]


    distributed_enabled = args["distributed"]
    load_balancing_enabled = distributed_enabled && !args["no_load_balancing"]
    partition_ranks = parse_size(args["partition"])

    if distributed_enabled
        arch = Distributed(make_architecture(args["device"]), partition = Partition(partition_ranks...))
        ranks = mpi_size(arch.communicator)
        @root @info "Distributed run: $ranks ranks (x=$(partition_ranks[1]), y=$(partition_ranks[2]), z=$(partition_ranks[3]))"
    else
        arch = make_architecture(args["device"])
    end

    case = args["case"]

    # Parse lists from arguments
    sizes = [parse_size(s) for s in parse_list(args["size"])]
    float_types = [make_float_type(s) for s in parse_list(args["float_type"])]
    momentum_advections = parse_list(args["momentum_advection"])
    tracer_advections = parse_list(args["tracer_advection"])
    closures = parse_list(args["closure"])

    # Zip advection lists when they have the same length (paired sweeps),
    # otherwise fall back to full product
    advection_pairs = if length(momentum_advections) == length(tracer_advections)
        collect(zip(momentum_advections, tracer_advections))
    else
        [(m, t) for (m, t) in Iterators.product(momentum_advections, tracer_advections)]
    end
    grid_types = [s for s in parse_list(args["grid_type"])]
    zstar_coordinates = [lowercase(s) == "true" for s in parse_list(args["zstar_coordinate"])]
    timestepper = make_timestepper(args["timestepper"])
    tracers = Tuple(Symbol(strip(s)) for s in split(args["tracers"], ","))
    pressure_solvers = case == "nonhydrostatic" ? parse_list(args["pressure_solver"]) : [nothing]

    group = args["group"]

    # Mode-specific parameters
    Δt = args["dt"]
    time_steps = args["time_steps"]
    warmup_steps = args["warmup_steps"]
    samples = args["samples"]
    stop_time = args["stop_time"] * 3600  # Convert hours to seconds
    output_interval = args["output_interval"] * 3600  # Convert hours to seconds
    output_dir = args["output_dir"]
    output_iteration_interval = args["output_iteration_interval"]
    output_format = args["output_format"]
    read_format = args["format"]
    zarr_chunks = parse_zarr_chunks(args["zarr_chunks"])
    read_variable = args["read_variable"]

    # Default to 1440 time steps for IO mode when the user hasn't explicitly set it
    if mode == "io" && time_steps == 100
        time_steps = 1440
    end

    results = []

    @root begin
        println("=" ^ 95)
        println("Oceananigans Benchmark Suite")
        println("=" ^ 95)
        println("Date: ", now(UTC))
        println("Mode: ", mode)
        println("Case: ", case)
        if case == "nonhydrostatic"
            println("Pressure solvers: ", pressure_solvers)
        end
        println("Grid types: ", grid_types)
        println("Architecture: ", arch)
        println("Distributed: ", distributed_enabled ? "true" : "false")
        if distributed_enabled
            println("Partition: ", partition_ranks, " (", ranks, " ranks)")
        end
        println("Sizes: ", sizes)
        println("Float types: ", float_types)
        println("Momentum advection: ", momentum_advections)
        println("Tracer advection: ", tracer_advections)
        println("Closures: ", closures)
        println("Tracers: ", tracers)
        println("Timestepper: ", timestepper)
        if mode == "benchmark"
            println("Time steps: ", time_steps, " × ", samples, " windows (warmup: ", warmup_steps, ")")
        elseif mode == "io"
            println("Time steps: ", time_steps, " (warmup: ", warmup_steps, ")")
            println("Output format: ", output_format)
            println("Output iteration interval: ", output_iteration_interval)
            println("Output fields: u, v, w, T, S (full 3D)")
            if output_format == "zarr"
                println("Zarr chunks: ", isnothing(zarr_chunks) ? "auto" : string(zarr_chunks))
            end
        elseif mode == "read"
            println("Time steps to write: ", time_steps, " (warmup: ", warmup_steps, ")")
            println("Read format: ", read_format)
            println("Output iteration interval: ", output_iteration_interval)
            println("Read variable: ", read_variable)
            if read_format == "zarr"
                println("Zarr chunks: ", isnothing(zarr_chunks) ? "auto" : string(zarr_chunks))
            end
        else
            println("Stop time: ", args["stop_time"], " hours")
            println("Output interval: ", args["output_interval"], " hours")
        end
        println("Δt: ", Δt, " s")
        println("=" ^ 95)
        println()
    end

    # Loop over all combinations using Iterators.product
    # Advection pairs are zipped (not crossed) when both lists have the same length
    for ((Nx, Ny, Nz), FT, grid_type, zstar_coordinate, (mom_adv_name, trc_adv_name), cls_name, pressure_solver) in
            Iterators.product(sizes, float_types, grid_types, zstar_coordinates, advection_pairs, closures, pressure_solvers)

        # Build benchmark name
        size_str = "$(Nx)x$(Ny)x$(Nz)"
        ft_str = FT == Float32 ? "F32" : "F64"
        zst_str = zstar_coordinate ? "_zstar" : ""
        n_tracers = length(tracers)
        name = if case == "nonhydrostatic"
            "Nonhydrostatic_$(pressure_solver)_$(size_str)_$(ft_str)_WENO5"
        else
            "EarthOcean_$(grid_type)$(zst_str)_$(size_str)_$(ft_str)_$(mom_adv_name)_$(trc_adv_name)_$(cls_name)_$(n_tracers)tr"
        end

        if distributed_enabled
            name *= "_" * join(partition_ranks, "x") * "ranks"
        end

        @root begin
            println("\n", "-" ^ 70)
            println("Running: $name")
            println("-" ^ 70)
        end

        # Create schemes
        momentum_advection = make_momentum_advection(mom_adv_name, FT)
        tracer_advection = make_tracer_advection(trc_adv_name, FT)
        closure = make_closure(cls_name, FT)

        # Create model
        construction_start = time()
        if case == "earth_ocean"
            model = earth_ocean(arch;
                Nx, Ny, Nz,
                grid_type,
                float_type = FT,
                zstar_coordinate,
                momentum_advection,
                tracer_advection,
                closure,
                tracers,
                timestepper,
                load_balanced_partition=load_balancing_enabled
            )
        elseif case == "nonhydrostatic"
            model = nonhydrostatic_box(arch; Nx, Ny, Nz, float_type = FT, pressure_solver)
        else
            error("Unknown case: $case. Use earth_ocean or nonhydrostatic.")
        end
        @root println("Model construction: ", round(time() - construction_start, digits=1), " s")

        # Verbose only for root/rank 0
        is_rank_0 = false
        @root is_rank_0 = true
        # Run based on mode
        result = if mode == "benchmark"
            benchmark_time_stepping(model; time_steps, Δt, warmup_steps, samples, name, group, verbose=is_rank_0)
        elseif mode == "simulate"
            run_benchmark_simulation(model;
                stop_time, Δt, output_interval, output_dir, name, group, verbose=is_rank_0)
        elseif mode == "io"
            run_io_benchmark(model;
                time_steps, Δt, warmup_steps, output_iteration_interval, output_format,
                output_dir, name, group, zarr_chunks, verbose=is_rank_0)
        elseif mode == "read"
            run_read_benchmark(model;
                time_steps, Δt, warmup_steps, output_iteration_interval, format=read_format,
                output_dir, name, group, zarr_chunks, read_variable, verbose=is_rank_0)
        else
            error("Unknown mode: $mode. Use 'benchmark', 'simulate', 'io', or 'read'.")
        end

        push!(results, result)
    end

    return results, arch
end

#####
##### Main entry point
#####

function main()
    args = parse_commandline()
    results, arch = run_benchmarks(args)
    distributed_enabled = args["distributed"]

    #####
    ##### Summary table
    #####

    @root begin
        println("\n", "=" ^ 135)
        println("BENCHMARK SUMMARY")
        println("=" ^ 135)
        println()

        @printf("%-55s %8s %12s %14s %10s %15s %10s %16s\n",
                "Benchmark", "Float", "Grid", "Time/unit (ms)", "Units/s", "Points/s", "Size", "Chunks")
        println("-" ^ 135)

        for r in results
            grid_str = "$(r.grid_size[1])×$(r.grid_size[2])×$(r.grid_size[3])"
            time_per_unit, units_per_second, grid_points_per_second, size_bytes, chunks =
                if r isa ReadBenchmarkResult
                    (r.time_per_snapshot_seconds, r.snapshots_per_second, r.grid_points_per_second,
                     r.file_size_bytes, r.chunk_shape)
                elseif r isa IOBenchmarkResult
                    (r.time_per_step_seconds, r.steps_per_second, r.grid_points_per_second,
                     r.total_output_size_bytes, r.chunk_shape)
                else
                    (r.time_per_step_seconds, r.steps_per_second, r.grid_points_per_second,
                     0, nothing)
                end

            size_str   = size_bytes > 0 ? Base.format_bytes(size_bytes) : "—"
            chunks_str = isnothing(chunks) ? "—" : string(Tuple(chunks))

            @printf("%-55s %8s %12s %14.4f %10.2f %15.2e %10s %16s\n",
                r.name,
                r.float_type,
                grid_str,
                time_per_unit * 1000,
                units_per_second,
                grid_points_per_second,
                size_str,
                chunks_str,
            )
        end

        println("=" ^ 135)
    end

    #####
    ##### Save results to JSON
    #####

    if !isempty(results)
        output_file = args["output"]
        clear_file = args["clear"]
        json_entries = JSON.parse(JSON.json(results))

        if distributed_enabled
            comm = arch.communicator
            ranks = mpi_size(comm)

            # Tag each entry with its MPI rank
            for entry in json_entries
                entry["rank"] = mpi_rank(comm)
            end
        end

        # Rank 0 clears the file before anyone writes
        @root begin
            if clear_file && isfile(output_file)
                rm(output_file)
                println("\nCleared existing results file: $output_file")
            end
        end

        # Rank-ordered sequential writes: each rank reads, appends, and writes back
        @handshake begin
            all_entries = if isfile(output_file)
                              vcat(JSON.parse(read(output_file)), json_entries)
                          else
                              json_entries
                          end
            open(output_file, "w") do io
                JSON.json(io, all_entries; pretty=true)
            end
        end

        # Rank 0 generates the markdown report once all ranks have written
        @root begin
            println("Results saved to: $output_file")
            stem, _ = splitext(output_file)
            md_file = "$(stem).md"
            generate_markdown_report(md_file, JSON.parse(read(output_file)))
            println("Markdown report saved to: $md_file")
        end
    end

    @root println("Benchmarks completed at ", now(UTC), "Z")
end

"""
Generate a markdown report from benchmark results.
"""
function generate_markdown_report(filename, entries)
    open(filename, "w") do io
        println(io, "# Oceananigans Benchmark Results")
        println(io)

        if !isempty(entries)
            metadata = entries[end]["metadata"]

            println(io, "## System Information")
            println(io)
            println(io, "| Property | Value |")
            println(io, "|----------|-------|")
            println(io, "| Julia | ", metadata["julia_version"], " |")
            println(io, "| Oceananigans | ", metadata["oceananigans_version"], " |")
            println(io, "| Architecture | ", metadata["architecture"], " |")
            println(io, "| CPU | ", metadata["cpu_model"], " |")
            println(io, "| Threads | ", metadata["num_threads"], " |")
            if !isnothing(metadata["gpu_name"])
                println(io, "| GPU | ", metadata["gpu_name"], " |")
                println(io, "| CUDA | ", metadata["cuda_version"], " |")
            end
            println(io, "| Hostname | ", metadata["hostname"], " |")
            for (name, version) in sort!(collect(get(metadata, "package_versions", Dict{String, Any}())))
                println(io, "| ", name, " | ", version, " |")
            end
            println(io)
        end

        println(io, "## Results")
        println(io)
        println(io, "| Benchmark | Distributed | Float | Grid | Time/unit (ms) | Spread | Host time/step (ms) | Host allocations/step | GC (ms) | Units/s | Points/s | Size | Chunks | Timestamp |")
        println(io, "|-----------|-------------|-------|------|----------------|--------|---------------------|-----------------------|---------|---------|----------|------|--------|-----------|")

        for entry in entries
            grid = entry["grid_size"]
            grid_str = "$(grid[1])×$(grid[2])×$(grid[3])"
            timestamp = entry["metadata"]["timestamp"]
            distributed_str = haskey(entry, "rank") ? "rank $(entry["rank"])" : "false"

            time_per_unit_seconds, units_per_second = if haskey(entry, "time_per_snapshot_seconds")
                (entry["time_per_snapshot_seconds"], entry["snapshots_per_second"])
            else
                (entry["time_per_step_seconds"], entry["steps_per_second"])
            end

            size_bytes = get(entry, "total_output_size_bytes", get(entry, "file_size_bytes", 0))
            size_str   = size_bytes > 0 ? Base.format_bytes(size_bytes) : "—"

            chunks_raw = get(entry, "chunk_shape", nothing)
            chunks_str = isnothing(chunks_raw) ? "—" : string(Tuple(Int.(chunks_raw)))

            # Spread of the timing windows relative to the reported minimum
            spread_str = if haskey(entry, "time_per_step_max_seconds")
                @sprintf("+%.1f%%", 100 * (entry["time_per_step_max_seconds"] / entry["time_per_step_seconds"] - 1))
            else
                "—"
            end

            # Host-side cost of a time step: when the host time is close to the time per step,
            # the benchmark measures the host rather than the device
            host_time_str, host_allocations_str, gc_str = if haskey(entry, "host_time_per_step_seconds")
                (@sprintf("%.2f", 1000 * entry["host_time_per_step_seconds"]),
                 Base.format_bytes(round(Int, entry["allocated_bytes_per_step"])),
                 @sprintf("%.1f", 1000 * entry["gc_time_seconds"]))
            else
                ("—", "—", "—")
            end

            @printf(io, "| `%s` | %s | %s | %s | %.2f | %s | %s | %s | %s | %.2f | %.2e | %s | %s | %s |\n",
                    entry["name"],
                    distributed_str,
                    entry["float_type"],
                    grid_str,
                    time_per_unit_seconds * 1000,
                    spread_str,
                    host_time_str,
                    host_allocations_str,
                    gc_str,
                    units_per_second,
                    entry["grid_points_per_second"],
                    size_str,
                    chunks_str,
                    timestamp)
        end
    end
end

# Run when invoked as script
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
