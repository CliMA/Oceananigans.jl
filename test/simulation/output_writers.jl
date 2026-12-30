include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Statistics
using NCDatasets

using Dates: Millisecond
using OrderedCollections: OrderedDict
using Oceananigans: write_output!
using Oceananigans.OutputWriters: time_average_outputs, advance_time_average!
using Oceananigans.BoundaryConditions: PBC, FBC, ZFBC, ContinuousBoundaryFunction
using Oceananigans.TimeSteppers: update_state!

initialization_logs = ((:info, "Initializing simulation..."),
                       (:info, r"^    \.\.\. simulation initialization complete \("))

initial_time_step_logs = ((:info, "Executing initial time step..."),
                          (:info, r"^    \.\.\. initial time step complete \("))

stop_logs(reason) = ((:info, r"^Simulation is stopping after running for "), (:info, reason))

writing_done_log = (:info, r"^Writing done: time=.+, size=.+, Δsize=.+$")

# Messages logged by a verbose `writer` writing at time index `n`
writing_logs(writer::NetCDFWriter, n::Integer) =
    ((:info, "Writing to NetCDF: $(writer.filepath)..."),
     (:info, "Writing NetCDF outputs at time index $n: $(keys(writer.outputs))..."),
     writing_done_log)

writing_logs(writer::JLD2Writer, n::Integer) =
    ((:info, "Fetching JLD2 output $(keys(writer.outputs))..."),
     (:info, r"^Fetching time: "),
     (:info, "Writing JLD2 output $(keys(writer.outputs)) to $(writer.filepath)..."),
     writing_done_log)

writing_logs(writer, time_indices) = [log for n in time_indices for log in writing_logs(writer, n)]

#####
##### WindowedTimeAverage tests
#####

function run_instantiate_windowed_time_average_tests(model)

    set!(model, u = (x, y, z) -> rand())
    u, v, w = model.velocities
    Nx, Ny, Nz = size(u)

    for test_u in (u, view(u, 1:Nx, 1:Ny, 1:Nz))
        u₀ = deepcopy(parent(test_u))
        wta = WindowedTimeAverage(test_u, schedule=AveragedTimeInterval(10, window=1))
        @test all(wta(model) .== u₀)
    end

    return nothing
end

function time_step_with_windowed_time_average(model)

    model.clock.iteration = 0
    model.clock.time = 0.0

    set!(model, u=0, v=0, w=0, T=0, S=0)

    wta = WindowedTimeAverage(model.velocities.u, schedule=AveragedTimeInterval(4, window=2))

    simulation = Simulation(model; Δt=1.0, stop_time=4.0, verbose=false)
    simulation.diagnostics[:u_avg] = wta
    run!(simulation)

    return all(wta(model) .== parent(model.velocities.u))
end

# The largest error of the average of `N` samples `sample(n)` in `FT`, in spacings of `FT` at the amplitude of the samples
function windowed_time_average_error(arch, FT, sample; N=240)
    samples = [FT.(sample(n)) for n in 1:N]
    operand = on_architecture(arch, copy(samples[1]))
    wta = WindowedTimeAverage(operand; schedule=AveragedTimeInterval(N, window=N), fetch_operand=false)
    clock = Clock(time=0)

    for n in 1:N
        copyto!(operand, samples[n])
        clock.iteration = n
        clock.time = n
        advance_time_average!(wta, (; clock))
    end

    exact = sum(big.(s) for s in samples) / N
    return maximum(abs, Array(wta.result) .- exact) / eps(maximum(maximum(abs, s) for s in samples))
end

function test_windowed_time_average_accuracy(arch)
    salinity = collect(range(34.0, 36.0, length=64))
    velocity = collect(range(0.5, 1.0, length=64))

    samples = (steady = n -> salinity,
               drifting = n -> salinity .+ 1e-6 * n,
               oscillating = n -> salinity .* (1 + sinpi(n / 60) / 2),
               zero_mean = n -> velocity .* sinpi(n / 60),
               small_mean = n -> velocity .* (1e-3 + sinpi(n / 60)))

    for FT in (Float32, Float64), sample in samples, N in (240, 4000)
        @test windowed_time_average_error(arch, FT, sample; N) < 1
    end

    return nothing
end

#####
##### Dependency adding tests
#####

function dependencies_added_correctly!(model, windowed_time_average, output_writer)

    model.clock.iteration = 0
    model.clock.time = 0.0

    simulation = Simulation(model; Δt=1.0, stop_iteration=1, verbose=false)
    simulation.output_writers[:ow1] = output_writer
    run!(simulation)

    return windowed_time_average ∈ values(simulation.diagnostics)
end

function test_dependency_adding(model)

    windowed_time_average = WindowedTimeAverage(model.velocities.u, schedule=AveragedTimeInterval(4, window=2))

    output = Dict("time_average" => windowed_time_average)
    attributes = Dict("time_average" => Dict("longname" => "A time average",  "units" => "arbitrary"))
    dimensions = Dict("time_average" => ("xF", "yC", "zC"))

    # JLD2 dependencies test
    jld2_output_writer = JLD2Writer(model, output,
                                    schedule = TimeInterval(4),
                                    dir = ".",
                                    filename = "test.jld2",
                                    overwrite_files = true)

    windowed_time_average = jld2_output_writer.outputs.time_average
    @test dependencies_added_correctly!(model, windowed_time_average, jld2_output_writer)

    rm("test.jld2")

    # NetCDF dependency test
    netcdf_output_writer = NetCDFWriter(model, output,
                                        schedule = TimeInterval(4),
                                        filename = "test.nc",
                                        output_attributes = attributes,
                                        dimensions = dimensions)

    windowed_time_average = netcdf_output_writer.outputs["time_average"]
    @test dependencies_added_correctly!(model, windowed_time_average, netcdf_output_writer)

    rm("test.nc")

    return nothing
end

function test_creating_and_appending(model, output_writer)

    simulation = Simulation(model, Δt=1, stop_iteration=5)
    output = fields(model)
    filename = "test_creating_and_appending"

    simulation.output_writers[:writer] = writer = output_writer(model, output,
                                                                filename = filename,
                                                                schedule = IterationInterval(1),
                                                                overwrite_files = true, verbose=true)

    # Output is written during initialization, and once more after the stop criterion is met
    @test_logs(initialization_logs[1], writing_logs(writer, 1)..., initialization_logs[2],
               initial_time_step_logs[1], writing_logs(writer, 2)..., initial_time_step_logs[2],
               writing_logs(writer, 3:5)...,
               stop_logs("Model iteration 5 equals or exceeds stop iteration 5.")...,
               writing_logs(writer, 6)...,
               run!(simulation))

    # Test if file was crated
    filepath = writer.filepath
    @test isfile(filepath)

    # Extend simulation and run it with `overwrite_files = false`
    simulation.stop_iteration = 10
    simulation.output_writers[:writer].overwrite_files = false

    # The writer is already initialized, so it appends without warning
    @test_logs(initialization_logs...,
               initial_time_step_logs[1], writing_logs(writer, 7)..., initial_time_step_logs[2],
               writing_logs(writer, 8:10)...,
               stop_logs("Model iteration 10 equals or exceeds stop iteration 10.")...,
               writing_logs(writer, 11)...,
               run!(simulation))

    # Test that length is what we expected
    if output_writer === NetCDFWriter
        ds = NCDataset(filepath)
        time_length = length(ds["time"])
    elseif output_writer === JLD2Writer
        ds = jldopen(filepath)
        time_length = length(keys(ds["timeseries/t"]))
    end
    close(ds)
    @test time_length == 11

    rm(filepath)

    return nothing
end

#####
##### Test time averaging of output
#####

function test_windowed_time_averaging_simulation(model)

    jld_filename1 = "test_windowed_time_averaging1.jld2"
    jld_filename2 = "test_windowed_time_averaging2.jld2"

    model.clock.iteration = model.clock.time = 0
    simulation = Simulation(model; Δt=1.0, stop_iteration=0, verbose=false)

    jld2_output_writer = JLD2Writer(model, model.velocities,
                                    schedule = AveragedTimeInterval(π, window=1),
                                    filename = jld_filename1,
                                    overwrite_files = true)

    # https://github.com/JuliaGeo/NCDatasets.jl/issues/105
    nc_filepath1 = "windowed_time_average_test1.nc"
    nc_outputs = Dict(string(name) => field for (name, field) in pairs(model.velocities))
    nc_output_writer = NetCDFWriter(model, nc_outputs,
                                    filename = nc_filepath1,
                                    schedule = AveragedTimeInterval(π, window=1))

    jld2_outputs_are_time_averaged = Tuple(typeof(out) <: WindowedTimeAverage for out in jld2_output_writer.outputs)
      nc_outputs_are_time_averaged = Tuple(typeof(out) <: WindowedTimeAverage for out in values(nc_output_writer.outputs))

    @test all(jld2_outputs_are_time_averaged)
    @test all(nc_outputs_are_time_averaged)

    # Test that the collection does *not* start when a simulation is initialized
    # when time_interval ≠ time_averaging_window
    simulation.output_writers[:jld2] = jld2_output_writer
    simulation.output_writers[:nc] = nc_output_writer

    run!(simulation)

    jld2_u_windowed_time_average = simulation.output_writers[:jld2].outputs.u
    nc_w_windowed_time_average = simulation.output_writers[:nc].outputs["w"]

    @test !(jld2_u_windowed_time_average.schedule.collecting)
    @test !(nc_w_windowed_time_average.schedule.collecting)

    # Test that time-averaging is finalized prior to output even when averaging over
    # time_window is not fully realized. For this, step forward to a time at which
    # collection should start. Note that time_interval = π and time_window = 1.0.
    simulation.Δt = 1.5
    simulation.stop_iteration = 2
    run!(simulation) # model.clock.time = 3.0, just before output but after average-collection.

    @test jld2_u_windowed_time_average.schedule.collecting
    @test nc_w_windowed_time_average.schedule.collecting

    # Step forward such that time_window is not reached, but output will occur.
    simulation.Δt = π - 3 + 0.01 # ≈ 0.15 < 1.0
    simulation.stop_iteration = 3
    run!(simulation) # model.clock.time ≈ 3.15, after output

    # Test that collection does start when a simulation is initialized and
    # time_interval == time_averaging_window
    model.clock.iteration = model.clock.time = 0

    simulation.output_writers[:jld2] = JLD2Writer(model, model.velocities,
                                                  schedule = AveragedTimeInterval(π, window=π),
                                                  filename = jld_filename2,
                                                  overwrite_files = true)

    nc_filepath2 = "windowed_time_average_test2.nc"
    nc_outputs = Dict(string(name) => field for (name, field) in pairs(model.velocities))
    simulation.output_writers[:nc] = NetCDFWriter(model, nc_outputs,
                                                  filename = nc_filepath2,
                                                  schedule = AveragedTimeInterval(π, window=π))

    run!(simulation)

    @test simulation.output_writers[:jld2].outputs.u.schedule.collecting
    @test simulation.output_writers[:nc].outputs["w"].schedule.collecting

    rm(nc_filepath1)
    rm(nc_filepath2)
    rm(jld_filename1)
    rm(jld_filename2)

    return nothing
end

function test_time_average_outputs_containers(model)
    u, v, w = model.velocities
    schedule = AveragedTimeInterval(4, window=2)

    named_tuple_outputs = (; w, u)
    dict_outputs = Dict("w" => w, "u" => u)
    ordered_outputs = OrderedDict("w" => w, "u" => u)

    for outputs in (named_tuple_outputs, dict_outputs, ordered_outputs)
        averaged_schedule, averaged_outputs = time_average_outputs(schedule, outputs, model)
        @test averaged_schedule isa TimeInterval
        @test averaged_schedule.interval == 4
        @test Set(keys(averaged_outputs)) == Set(keys(outputs))
        @test all(output isa WindowedTimeAverage for output in values(averaged_outputs))
    end

    _, averaged_ordered_outputs = time_average_outputs(schedule, ordered_outputs, model)
    @test collect(keys(averaged_ordered_outputs)) == ["w", "u"]

    ordered_writer = NetCDFWriter(model, ordered_outputs,
                                  filename = "ordered_time_average_test.nc",
                                  schedule = AveragedTimeInterval(4, window=2))

    @test ordered_writer.schedule isa TimeInterval
    @test collect(keys(ordered_writer.outputs)) == ["w", "u"]
    @test all(output isa WindowedTimeAverage for output in values(ordered_writer.outputs))

    return nothing
end

#####
##### Run output writer tests!
#####

@testset "Output writers" begin
    topo = (Periodic, Periodic, Bounded)
    for arch in archs

        @testset "Creating and appending with $output_writer [$(typeof(arch))]" for output_writer in (NetCDFWriter, JLD2Writer)
            grid = RectilinearGrid(arch, topology=topo, size=(1, 1, 1), extent=(1, 1, 1))
            model = NonhydrostaticModel(grid)
            test_creating_and_appending(model, output_writer)
        end

        # Some tests can reuse this same grid and model.
        grid = RectilinearGrid(arch, topology=topo, size=(4, 4, 4), extent=(1, 1, 1))
        model = NonhydrostaticModel(grid;
                                    buoyancy = SeawaterBuoyancy(),
                                    tracers = (:T, :S))

        @testset "WindowedTimeAverage [$(typeof(arch))]" begin
            run_instantiate_windowed_time_average_tests(model)
            @test time_step_with_windowed_time_average(model)
            test_windowed_time_average_accuracy(arch)
            @test_throws ArgumentError AveragedTimeInterval(1.0, window=1.1)
        end
    end


    for arch in archs
        topo =(Periodic, Periodic, Bounded)
        grid = RectilinearGrid(arch, topology=topo, size=(4, 4, 4), extent=(1, 1, 1))
        model = NonhydrostaticModel(grid;
                                    buoyancy = SeawaterBuoyancy(),
                                    tracers = (:T, :S))

        @testset "Dependency adding [$(typeof(arch))]" begin
            test_dependency_adding(model)
        end

        @testset "Time averaging of output [$(typeof(arch))]" begin
            test_windowed_time_averaging_simulation(model)
            test_time_average_outputs_containers(model)
        end
    end
end
