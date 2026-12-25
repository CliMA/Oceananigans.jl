include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using NCDatasets

using Oceananigans.Grids: ξname, ηname, ξnodes, ηnodes
using Oceananigans.OutputWriters: fetch_output

const station_i = [1, 4, 3]
const station_j = [2, 1, 4]
const station_name = ["A", "B", "C"]

function hydrostatic_station_model(underlying_grid)
    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom((x, y) -> -80 + 5x))
    model = HydrostaticFreeSurfaceModel(grid; tracers=:c, buoyancy=nothing)
    set!(model, u=(x, y, z) -> 1e-2 * x * y, c=(x, y, z) -> x + 10y + z)
    return model
end

station_fields(model) = (; model.velocities.u,
                           model.velocities.w,
                           model.tracers.c,
                           η = model.free_surface.displacement,
                           c² = model.tracers.c^2)

# Columns written as separate outputs with `indices = (i, j, :)`, stacked along the first dimension
function separate_columns(field)
    columns = [vec(Array(interior(compute!(Field(field; indices=(i, j, :)))))) for (i, j) in zip(station_i, station_j)]
    return stack(columns, dims=1)
end

function run_with_station_columns(Writer, model; kw...)
    stations = StationColumns(station_fields(model), station_i, station_j; attributes=(; name=station_name))
    simulation = Simulation(model, Δt=1, stop_iteration=2, verbose=false)
    expected = []
    collect_columns(sim) = push!(expected, map(separate_columns, station_fields(sim.model)))
    add_callback!(simulation, collect_columns, IterationInterval(1))
    writer = Writer(model, (; stations); schedule=IterationInterval(1), array_type=Array{Float64}, kw...)
    simulation.output_writers[:stations] = writer
    run!(simulation)
    wait(writer)
    return writer.filepath, expected
end

function test_netcdf_station_columns(underlying_grid, asynchronous)
    dir = mktempdir()
    model = hydrostatic_station_model(underlying_grid)
    grid = model.grid
    filepath, expected = run_with_station_columns(NetCDFWriter, model; dir, filename="stations", asynchronous)

    NCDataset(filepath) do ds
        @test dimnames(ds["c"]) == ("station", "z_aac", "time")
        @test dimnames(ds["w"]) == ("station", "z_aaf", "time")
        @test dimnames(ds["η"]) == ("station", "time")

        for name in keys(first(expected)), n in 1:3
            data = Array(ds[string(name)])
            @test selectdim(data, ndims(data), n) == (ndims(data) == 2 ? vec(expected[n][name]) : expected[n][name])
        end

        bottom_height = Array(interior(bottom_height_field(grid)))
        x, y = ξnodes(grid, Center()), ηnodes(grid, Center())
        @test ds["station_i"][:] == station_i
        @test ds["station_j"][:] == station_j
        @test ds["station_$(ξname(grid))"][:] ≈ Array(x)[station_i]
        @test ds["station_$(ηname(grid))"][:] ≈ Array(y)[station_j]
        @test ds["station_bottom_height"][:] == [bottom_height[i, j, 1] for (i, j) in zip(station_i, station_j)]
        @test ds["station_name"][:] == station_name
    end

    rm(dir; recursive=true)
    return nothing
end

function test_jld2_station_columns(underlying_grid, asynchronous)
    dir = mktempdir()
    model = hydrostatic_station_model(underlying_grid)
    filepath, expected = run_with_station_columns(JLD2Writer, model; dir, filename="stations", asynchronous)

    jldopen(filepath) do file
        for n in 1:3
            data = file["timeseries/stations/$(n - 1)"]
            @test all(data[name] == (name == :η ? vec(expected[n][name]) : expected[n][name]) for name in keys(data))
        end

        @test file["timeseries/stations/serialized/stations/i"] == station_i
        @test file["timeseries/stations/serialized/stations/name"] == station_name
    end

    rm(dir; recursive=true)
    return nothing
end

function test_station_columns_compilation(grid)
    fields = (; c=CenterField(grid))
    fetch_output(StationColumns(fields, [1, 2], [1, 2]), nothing)
    output = StationColumns(fields, [4, 1, 3, 2, 2], [1, 1, 2, 3, 4])

    Base.cumulative_compile_timing(true)
    compile_time = first(Base.cumulative_compile_time_ns())
    fetch_output(output, nothing)
    compile_time = first(Base.cumulative_compile_time_ns()) - compile_time
    Base.cumulative_compile_timing(false)

    @test compile_time == 0
    return nothing
end

@testset "StationColumns" begin
    for arch in archs
        size, halo, z = (4, 4, 5), (3, 3, 3), (-100, 0)
        grids = (RectilinearGrid(arch; size, halo, z, x=(0, 4), y=(0, 4), topology=(Periodic, Bounded, Bounded)),
                 LatitudeLongitudeGrid(arch; size, halo, z, longitude=(0, 4), latitude=(0, 4)))

        for grid in grids, asynchronous in (false, true)
            @testset "Writing station columns [$(summary(arch)), $(nameof(typeof(grid))), asynchronous=$asynchronous]" begin
                test_netcdf_station_columns(grid, asynchronous)
                test_jld2_station_columns(grid, asynchronous)
            end
        end

        @testset "Indices of station columns [$(summary(arch))]" begin
            c = CenterField(first(grids))
            @test_throws ArgumentError StationColumns((; c), [1, 5], [1, 1])
            @test_throws ArgumentError StationColumns((; c), [1, 1], [0, 1])
            @test_throws ArgumentError StationColumns((; c), [1, 2], [1])
        end

        @testset "Compilation of station columns [$(summary(arch))]" begin
            test_station_columns_compilation(first(grids))
        end
    end
end
