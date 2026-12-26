include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Units: Time
using Oceananigans.Utils: getvalue
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: indices, interpolate, interpolate!
using Oceananigans.OutputReaders: Cyclical, Clamp, Linear, SplitFilePath, cpu_interpolating_time_indices,
                                  extract_field_time_series, has_field_time_series,
                                  update_field_time_series!, time_indices

using Random
using NCDatasets

# A boundary condition that stores a `FieldTimeSeries` rather than being one.
struct SeriesHoldingCondition{S}
    series :: S
end

@inline (c::SeriesHoldingCondition)(args...) = @inbounds c.series[1, 1, 1, 1]

function generate_nonzero_simulation_data(Lx, Δt, FT; architecture=CPU())
    grid = RectilinearGrid(architecture, size=10, x=(0, Lx), topology=(Periodic, Flat, Flat))
    model = NonhydrostaticModel(grid; tracers = (:T, :S), advection = nothing)
    set!(model, T=30, S=35)
    simulation = Simulation(model; Δt, stop_iteration=100, verbose=false)

    simulation.output_writers[:constant_fields] = JLD2Writer(model, model.tracers;
                                                             dir = mktempdir(),
                                                             filename = "constant_fields",
                                                             schedule = IterationInterval(10),
                                                             array_type = Array{FT},
                                                             overwrite_files = true)

    run!(simulation)

    return simulation.output_writers[:constant_fields].filepath
end

function generate_some_interesting_simulation_data(Nx, Ny, Nz; architecture=CPU(), output_writer=JLD2Writer)
    grid = RectilinearGrid(architecture, size=(Nx, Ny, Nz), extent=(64, 64, 32))

    T_bcs = FieldBoundaryConditions(top = FluxBoundaryCondition(5e-5), bottom = GradientBoundaryCondition(0.01))
    u_bcs = FieldBoundaryConditions(top = FluxBoundaryCondition(-3e-4))

    @inline Qˢ(x, y, t, S, evaporation_rate) = - evaporation_rate * S
    evaporation_bc = FluxBoundaryCondition(Qˢ, field_dependencies=:S, parameters=3e-7)
    S_bcs = FieldBoundaryConditions(top=evaporation_bc)

    model = NonhydrostaticModel(grid; tracers = (:T, :S),
                                buoyancy = SeawaterBuoyancy(),
                                boundary_conditions = (u=u_bcs, T=T_bcs, S=S_bcs))

    dTdz = 0.01
    Tᵢ(x, y, z) = 20 + dTdz * z + 1e-6 * randn()
    uᵢ(x, y, z) = 1e-3 * randn()
    set!(model, u=uᵢ, w=uᵢ, T=Tᵢ, S=35)

    simulation = Simulation(model, Δt=10.0, stop_time=2minutes, verbose=false)
    wizard = TimeStepWizard(cfl=1.0, max_change=1.1, max_Δt=1minute)
    simulation.callbacks[:wizard] = Callback(wizard)

    u, v, w = model.velocities

    computed_fields = (
        b = buoyancy_field(model),
        ζ = Field(∂x(v) - ∂y(u)),
        ke = Field(√(u^2 + v^2))
    )

    fields_to_output = merge(model.velocities, model.tracers, computed_fields)

    # Determine file extension based on output writer type
    file_ext = output_writer == JLD2Writer ? ".jld2" : ".nc"
    dir = mktempdir()

    filepath3d = joinpath(dir, "test_3d_output_with_halos" * file_ext)
    simulation.output_writers[:writer_3d_with_halos] = output_writer(model, fields_to_output,
                                                                     filename = filepath3d,
                                                                     with_halos = true,
                                                                     schedule = TimeInterval(30seconds),
                                                                     overwrite_files = true)

    filepath2d = joinpath(dir, "test_2d_output_with_halos" * file_ext)
    # NetCDFWriter does not support non-default indices with `with_halos = true`
    if output_writer == JLD2Writer
        simulation.output_writers[:writer_2d_with_halos] = output_writer(model, fields_to_output,
                                                                         filename = filepath2d,
                                                                         indices = (:, :, grid.Nz),
                                                                         with_halos = true,
                                                                         schedule = TimeInterval(30seconds),
                                                                         overwrite_files = true)
    end

    profiles = NamedTuple{keys(fields_to_output)}(Field(Average(f, dims=(1, 2))) for f in fields_to_output)

    filepath1d = joinpath(dir, "test_1d_output_with_halos" * file_ext)
    simulation.output_writers[:writer_1d_with_halos] = output_writer(model, profiles,
                                                                     filename = filepath1d,
                                                                     with_halos = true,
                                                                     schedule = TimeInterval(30seconds),
                                                                     overwrite_files = true)

    unsplit_filepath = joinpath(dir, "test_unsplit_output" * file_ext)
    simulation.output_writers[:unsplit_writer] = output_writer(model, profiles,
                                                               filename = unsplit_filepath,
                                                               with_halos = true,
                                                               schedule = TimeInterval(10seconds),
                                                               overwrite_files = true)

    split_filepath = joinpath(dir, "test_split_output" * file_ext)
    simulation.output_writers[:split_writer] = output_writer(model, profiles,
                                                             filename = split_filepath,
                                                             with_halos = true,
                                                             schedule = TimeInterval(10seconds),
                                                             file_splitting = TimeInterval(30seconds),
                                                             overwrite_files = true)

    run!(simulation)

    return filepath1d, filepath2d, filepath3d, unsplit_filepath, split_filepath
end

function test_pickup_with_inaccurate_times()
    # Testing pickup using example that was failing in https://github.com/CliMA/Oceananigans.jl/issues/4077
    grid = RectilinearGrid(size=(2, 2, 2), extent=(1, 1, 1))
    times = collect(0:0.1:3)
    filename = joinpath(mktempdir(), "fts_inaccurate_times_test.jld2")
    f_tmp = Field{Center,Center,Center}(grid)
    f = FieldTimeSeries{Center, Center, Center}(grid, times; backend=OnDisk(), path=filename, name="f")

    for (it, time) in enumerate(f.times)
        set!(f_tmp,   30)
        set!(f,f_tmp, it)
    end

    # Create another time array that is slightly different at t=0
    times_mod = copy(times)
    times_mod[1] = 1e-16

    # Now we load the FTS partly in memory
    f_fts = FieldTimeSeries(filename, "f"; backend = InMemory(5), times = times_mod)
    Nt = length(f_fts.times)

    for t in eachindex(times)
        @test all(interior(f_fts[t]) .== 30)
    end

    rm(filename, force=true)

    return nothing
end

function test_field_time_series_in_memory_3d(arch, filepath3d, Nx, Ny, Nz, Nt)
    # 3D Fields
    u3 = FieldTimeSeries(filepath3d, "u", architecture=arch)
    v3 = FieldTimeSeries(filepath3d, "v", architecture=arch)
    w3 = FieldTimeSeries(filepath3d, "w", architecture=arch)
    T3 = FieldTimeSeries(filepath3d, "T", architecture=arch)
    b3 = FieldTimeSeries(filepath3d, "b", architecture=arch)
    ζ3 = FieldTimeSeries(filepath3d, "ζ", architecture=arch)

    # This behavior ensures that set! works
    # but perhaps should be changed in the future
    @test size(parent(u3[1])) == size(parent(u3))[1:3]
    @test size(parent(v3[1])) == size(parent(v3))[1:3]
    @test size(parent(w3[1])) == size(parent(w3))[1:3]
    @test size(parent(T3[1])) == size(parent(T3))[1:3]
    @test size(parent(b3[1])) == size(parent(b3))[1:3]
    @test size(parent(ζ3[1])) == size(parent(ζ3))[1:3]

    @test location(u3) == (Face, Center, Center)
    @test location(v3) == (Center, Face, Center)
    @test location(w3) == (Center, Center, Face)
    @test location(T3) == (Center, Center, Center)
    @test location(b3) == (Center, Center, Center)
    @test location(ζ3) == (Face, Face, Center)

    @test size(u3) == (Nx, Ny, Nz,   Nt)
    @test size(v3) == (Nx, Ny, Nz,   Nt)
    @test size(w3) == (Nx, Ny, Nz+1, Nt)
    @test size(T3) == (Nx, Ny, Nz,   Nt)
    @test size(b3) == (Nx, Ny, Nz,   Nt)
    @test size(ζ3) == (Nx, Ny, Nz,   Nt)

    ArrayType = array_type(arch)
    for fts in (u3, v3, w3, T3, b3, ζ3)
        @test parent(fts) isa ArrayType
        @test (fts.times isa StepRangeLen) | (fts.times isa ArrayType)
    end

    if arch isa CPU
        @test u3[1, 2, 3, 4] isa Number
        @test u3[1] isa Field
        @test v3[2] isa Field
    end

    # Tests construction + that we can interpolate
    u3i = FieldTimeSeries{Face, Center, Center}(u3.grid, u3.times)
    @test !isnothing(u3i.boundary_conditions)
    @test u3i.boundary_conditions isa FieldBoundaryConditions

    interpolate!(u3i, u3)
    @test all(interior(u3i) .≈ interior(u3))

    # Interpolation to a _located_ single column grid
    grid3 = RectilinearGrid(arch, size=(3, 3, 3), x=(0.5, 3.5), y=(0.5, 3.5), z=(0.5, 3.5),
                            topology = (Periodic, Periodic, Bounded))

    grid1 = RectilinearGrid(arch, size=3, x=1.3, y=2.7, z=(0.5, 3.5),
                            topology=(Flat, Flat, Bounded))

    times = [1, 2]
    c3 = FieldTimeSeries{Center, Center, Center}(grid3, times)
    c1 = FieldTimeSeries{Center, Center, Center}(grid1, times)

    for n in 1:length(times)
        tn = times[n]
        c₀(x, y, z) = (x + y + z) * tn
        set!(c3[n], c₀)
    end

    interpolate!(c1, c3)

    # Convert to CPU for testing
    c11 = interior(c1[1], 1, 1, :) |> Array
    c12 = interior(c1[2], 1, 1, :) |> Array

    @test c11 ≈ [5.0, 6.0, 7.0]
    @test c12 ≈ [10.0, 12.0, 14.0]

    return nothing
end

function test_field_time_series_in_memory_2d(arch, filepath2d, Nx, Ny, Nt)
    ## 2D sliced Fields
    u2 = FieldTimeSeries(filepath2d, "u", architecture=arch)
    v2 = FieldTimeSeries(filepath2d, "v", architecture=arch)
    w2 = FieldTimeSeries(filepath2d, "w", architecture=arch)
    T2 = FieldTimeSeries(filepath2d, "T", architecture=arch)
    b2 = FieldTimeSeries(filepath2d, "b", architecture=arch)
    ζ2 = FieldTimeSeries(filepath2d, "ζ", architecture=arch)

    @test location(u2) == (Face, Center, Center)
    @test location(v2) == (Center, Face, Center)
    @test location(w2) == (Center, Center, Face)
    @test location(T2) == (Center, Center, Center)
    @test location(b2) == (Center, Center, Center)
    @test location(ζ2) == (Face, Face, Center)

    @test size(u2) == (Nx, Ny, 1, Nt)
    @test size(v2) == (Nx, Ny, 1, Nt)
    @test size(w2) == (Nx, Ny, 1, Nt)
    @test size(T2) == (Nx, Ny, 1, Nt)
    @test size(b2) == (Nx, Ny, 1, Nt)
    @test size(ζ2) == (Nx, Ny, 1, Nt)

    ArrayType = array_type(arch)
    for fts in (u2, v2, w2, T2, b2, ζ2)
        @test parent(fts) isa ArrayType
    end

    if arch isa CPU
        @test u2[1, 2, 5, 4] isa Number
        @test u2[1] isa Field
        @test v2[2] isa Field
    end

    return nothing
end

function test_field_time_series_in_memory_1d(arch, filepath1d, Nz, Nt)
    ## 1D AveragedFields
    u1 = FieldTimeSeries(filepath1d, "u", architecture=arch)
    v1 = FieldTimeSeries(filepath1d, "v", architecture=arch)
    w1 = FieldTimeSeries(filepath1d, "w", architecture=arch)
    T1 = FieldTimeSeries(filepath1d, "T", architecture=arch)
    b1 = FieldTimeSeries(filepath1d, "b", architecture=arch)
    ζ1 = FieldTimeSeries(filepath1d, "ζ", architecture=arch)

    @test location(u1) == (Nothing, Nothing, Center)
    @test location(v1) == (Nothing, Nothing, Center)
    @test location(w1) == (Nothing, Nothing, Face)
    @test location(T1) == (Nothing, Nothing, Center)
    @test location(b1) == (Nothing, Nothing, Center)
    @test location(ζ1) == (Nothing, Nothing, Center)

    @test size(u1) == (1, 1, Nz,   Nt)
    @test size(v1) == (1, 1, Nz,   Nt)
    @test size(w1) == (1, 1, Nz+1, Nt)
    @test size(T1) == (1, 1, Nz,   Nt)
    @test size(b1) == (1, 1, Nz,   Nt)
    @test size(ζ1) == (1, 1, Nz,   Nt)

    ArrayType = array_type(arch)
    for fts in (u1, v1, w1, T1, b1, ζ1)
        @test parent(fts) isa ArrayType
    end

    if arch isa CPU
        @test u1[1, 1, 3, 4] isa Number
        @test u1[1] isa Field
        @test v1[2] isa Field
    end

    return nothing
end

function test_field_time_series_in_memory_split(arch, split_filepath, unsplit_filepath)
    us = FieldTimeSeries(split_filepath, "u", architecture=arch)
    vs = FieldTimeSeries(split_filepath, "v", architecture=arch)
    ws = FieldTimeSeries(split_filepath, "w", architecture=arch)
    Ts = FieldTimeSeries(split_filepath, "T", architecture=arch)
    bs = FieldTimeSeries(split_filepath, "b", architecture=arch)
    ζs = FieldTimeSeries(split_filepath, "ζ", architecture=arch)

    uu = FieldTimeSeries(unsplit_filepath, "u", architecture=arch)
    vu = FieldTimeSeries(unsplit_filepath, "v", architecture=arch)
    wu = FieldTimeSeries(unsplit_filepath, "w", architecture=arch)
    Tu = FieldTimeSeries(unsplit_filepath, "T", architecture=arch)
    bu = FieldTimeSeries(unsplit_filepath, "b", architecture=arch)
    ζu = FieldTimeSeries(unsplit_filepath, "ζ", architecture=arch)

    split = (us, vs, ws, Ts, bs, ζs)
    unsplit = (uu, vu, wu, Tu, bu, ζu)
    for pair in zip(split, unsplit)
        s, u = pair
        @test s.times == u.times
        @test parent(s) == parent(u)
    end

    return nothing
end

function test_field_time_series_split_files(arch)
    dir = mktempdir()
    grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
    model = NonhydrostaticModel(grid, tracers=:c)
    simulation = Simulation(model; Δt=1, stop_time=10, verbose=false)

    set_tracer_to_iteration!(sim) = fill!(parent(sim.model.tracers.c), sim.model.clock.iteration)
    add_callback!(simulation, set_tracer_to_iteration!, IterationInterval(1))

    simulation.output_writers[:fields] = JLD2Writer(model, model.tracers;
                                                     filename = "split_test",
                                                     dir = dir,
                                                     schedule = IterationInterval(1),
                                                     file_splitting = TimeInterval(3),
                                                     overwrite_files = true)
    run!(simulation)

    # Use absolute path (tests glob fix)
    abs_path = joinpath(dir, "split_test.jld2")

    # Test InMemory backend with split files
    fts_mem = FieldTimeSeries(abs_path, "c", architecture=arch)
    @test length(fts_mem.times) == 11
    @test fts_mem[1] isa Field
    @test fts_mem[11] isa Field
    @test fts_mem.path isa SplitFilePath

    # Test OnDisk backend with split files
    fts_disk = FieldTimeSeries(abs_path, "c"; backend=OnDisk(), architecture=arch)
    @test length(fts_disk.times) == 11

    # Access from each part file
    for n in 1:length(fts_disk.times)
        @test fts_disk[n] isa Field
    end

    fts_partly = FieldTimeSeries(abs_path, "c"; backend=InMemory(2), architecture=arch)
    @test fts_partly.path isa SplitFilePath
    for n in 1:length(fts_partly.times)
        @test Array(interior(fts_partly[n])) == Array(interior(fts_mem[n]))
    end

    rm(dir, recursive=true, force=true)
    return nothing
end

function test_field_time_series_pickup(arch)
    Random.seed!(1234)
    for n in -4:4
        Δt = (1.1 + rand()) * 10.0^n
        Lx = 10 * Δt
        for FT in (Float32, Float64)
            filename = generate_nonzero_simulation_data(Lx, Δt, FT)
            Tfts = FieldTimeSeries(filename, "T")
            Sfts = FieldTimeSeries(filename, "S")

            for t in eachindex(Tfts.times)
                @test all(interior(Tfts[t]) .== 30)
                @test all(interior(Sfts[t]) .== 35)
            end

            rm(dirname(filename); recursive=true)
        end
    end

    @testset "FieldTimeSeries pickup with slightly inaccurate times" begin
        test_pickup_with_inaccurate_times()
    end

    return nothing
end

function test_field_time_series_array_boundary_conditions(arch)
    x = y = z = (0, 1)
    grid = RectilinearGrid(arch; size=(1, 1, 1), x, y, z)

    τx = on_architecture(arch, zeros(size(grid)...))
    τy = Field{Center, Face, Nothing}(grid)
    u_bcs = FieldBoundaryConditions(top = FluxBoundaryCondition(τx))
    v_bcs = FieldBoundaryConditions(top = FluxBoundaryCondition(τy))
    model = NonhydrostaticModel(grid; boundary_conditions = (; u=u_bcs, v=v_bcs))
    simulation = Simulation(model; Δt=1, stop_iteration=1, verbose=false)

    dir = mktempdir()
    filename = arch isa GPU ? "test_cuarray_bc.jld2" : "test_array_bc.jld2"

    simulation.output_writers[:jld2] = JLD2Writer(model, model.velocities;
                                                  dir,
                                                  filename,
                                                  schedule=IterationInterval(1),
                                                  overwrite_files = true)
    run!(simulation)

    filepath = simulation.output_writers[:jld2].filepath
    ut = FieldTimeSeries(filepath, "u")
    vt = FieldTimeSeries(filepath, "v")
    @test ut.boundary_conditions.top.classification isa Flux
    @test ut.boundary_conditions.top.condition isa Array

    τy_ow = vt.boundary_conditions.top.condition
    @test τy_ow isa Field{Center, Face, Nothing}
    @test architecture(τy_ow) isa CPU
    @test parent(τy_ow) isa Array
    rm(dir; recursive=true)

    return nothing
end

function test_field_time_series_function_boundary_conditions(arch)
    grid = RectilinearGrid(arch; topology=(Open, Periodic, Bounded), size=(1, 1, 1), x=(0, 1), y=(0, 1), z=(0, 1))

    u_west(x, y, t) = 0
    u_east(x, y, t) = 0
    u_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(u_west), east = NormalFlowBoundaryCondition(u_east, scheme=PerturbationAdvection()))
    model = NonhydrostaticModel(grid; boundary_conditions = (; u=u_bcs))
    simulation = Simulation(model; Δt=1, stop_iteration=1, verbose=false)

    dir = mktempdir()
    simulation.output_writers[:jld2] = JLD2Writer(model, model.velocities;
                                                  dir,
                                                  filename = "test_function_bc.jld2",
                                                  schedule=IterationInterval(1),
                                                  overwrite_files = true)
    run!(simulation)

    @test FieldTimeSeries(simulation.output_writers[:jld2].filepath, "u") isa FieldTimeSeries
    rm(dir; recursive=true)

    return nothing
end

function test_field_time_series_on_disk(arch, filepath3d, filepath1d, Nx, Ny, Nz, Nt)
    ArrayType = array_type(arch)

    ζ = FieldTimeSeries(filepath3d, "ζ", backend=OnDisk(), architecture=arch)
    @test location(ζ) == (Face, Face, Center)
    @test size(ζ) == (Nx, Ny, Nz, Nt)
    @test ζ[1] isa Field
    @test ζ[2] isa Field
    @test ζ[1].data.parent isa ArrayType

    b = FieldTimeSeries(filepath1d, "b", backend=OnDisk(), architecture=arch)
    @test location(b) == (Nothing, Nothing, Center)
    @test size(b) == (1, 1, Nz, Nt)
    @test b[1] isa Field
    @test b[2] isa Field

    return nothing
end

function test_field_time_series_reductions(filepath3d, Nt)
    for name in ("u", "v", "w", "T", "b", "ζ")
        f = FieldTimeSeries(filepath3d, name, architecture=CPU())
        ε = eps(maximum(abs, f.data.parent))

        for fun in (sum, mean, maximum, minimum)
            val1 = fun(f)
            val2 = fun([fun(f[n]) for n in 1:Nt])

            @test val1 ≈ val2 atol=4ε
        end
    end

    return nothing
end

function test_field_time_series_reductions_with_dims()
    grid = RectilinearGrid(size=(4, 5, 6), extent=(1, 1, 1))
    times = [1.0, 2.0, 3.0]
    fts = FieldTimeSeries{Center, Center, Center}(grid, times)

    # Fill with known data: value = i + j + k + 10*n
    for n in 1:length(times)
        set!(fts[n], (x, y, z) -> x + y + z + 10 * n)
    end

    # Test dims=1 (reduce over x)
    fts1 = sum(fts; dims=1)
    @test fts1 isa FieldTimeSeries
    @test location(fts1) == (Nothing, Center, Center)
    @test size(fts1) == (1, 5, 6, 3)
    @test length(fts1.times) == 3

    # Test dims=2 (reduce over y)
    fts2 = sum(fts; dims=2)
    @test fts2 isa FieldTimeSeries
    @test location(fts2) == (Center, Nothing, Center)
    @test size(fts2) == (4, 1, 6, 3)
    @test length(fts2.times) == 3

    # Test dims=3 (reduce over z)
    fts3 = sum(fts; dims=3)
    @test fts3 isa FieldTimeSeries
    @test location(fts3) == (Center, Center, Nothing)
    @test size(fts3) == (4, 5, 1, 3)
    @test length(fts3.times) == 3

    # Test dims=4 (reduce over time)
    fts4 = sum(fts; dims=4)
    @test fts4 isa FieldTimeSeries
    @test location(fts4) == (Center, Center, Center)
    @test size(fts4) == (4, 5, 6, 1)
    @test length(fts4.times) == 1
    @test fts4.times[1] ≈ mean(times)

    # Test correctness of dims=4 sum
    expected_sum = zeros(4, 5, 6)
    for n in 1:length(times)
        expected_sum .+= interior(fts[n])
    end
    @test interior(fts4[1]) ≈ expected_sum

    # Test mean with dims=4
    fts4_mean = mean(fts; dims=4)
    @test fts4_mean isa FieldTimeSeries
    @test size(fts4_mean) == (4, 5, 6, 1)
    @test interior(fts4_mean[1]) ≈ expected_sum ./ length(times)

    # Test combined dims=(1, 4) (reduce over x and time)
    fts14 = sum(fts; dims=(1, 4))
    @test fts14 isa FieldTimeSeries
    @test location(fts14) == (Nothing, Center, Center)
    @test size(fts14) == (1, 5, 6, 1)
    @test length(fts14.times) == 1

    # Test combined dims=(1, 2, 4) (reduce over x, y, and time)
    fts124 = sum(fts; dims=(1, 2, 4))
    @test fts124 isa FieldTimeSeries
    @test location(fts124) == (Nothing, Nothing, Center)
    @test size(fts124) == (1, 1, 6, 1)

    # Test dims=: (reduce over all dimensions, returns a scalar)
    total_sum = sum(fts; dims=:)
    expected_total = sum(sum(fts[n]) for n in 1:length(times))
    @test total_sum ≈ expected_total

    total_mean = mean(fts; dims=:)
    expected_mean = expected_total / (4 * 5 * 6 * 3)
    @test total_mean ≈ expected_mean

    # The reducing function is applied for every choice of `dims`
    set!(fts, (x, y, z, t) -> x - 0.5 - t)
    data = interior(fts)

    for dims in (1, 4, (1, 4), (1, 2, 3)), reduction in (sum, mean, maximum, minimum, prod)
        @test interior(reduction(abs, fts; dims)) ≈ reduction(abs, data; dims)
    end

    @test mean(abs2, fts) ≈ mean(abs2, data)

    # On immersed and tripolar grids, means count the same cells as the means of the snapshots
    immersed_grid = ImmersedBoundaryGrid(grid, GridFittedBottom((x, y) -> x - 1))
    tripolar_grid = TripolarGrid(size=(20, 20, 2), z=(0, 1))

    for grid in (immersed_grid, tripolar_grid)
        fts = FieldTimeSeries{Center, Center, Center}(grid, [0.0, 1.0])
        set!(fts[1], (x, y, z) -> x + z)
        set!(fts[2], (x, y, z) -> 3x - z)
        m₁, m₂ = (interior(mean(fts[n]; dims=(1, 2))) for n in 1:2)

        @test mean(fts) ≈ (mean(fts[1]) + mean(fts[2])) / 2
        @test interior(mean(fts; dims=(1, 2))[1]) ≈ m₁ nans=true
        @test interior(mean(fts; dims=(1, 2, 4))[1]) ≈ (m₁ + m₂) / 2 nans=true
        @test interior(mean(fts; dims=4)[1]) ≈ (interior(fts[1]) + interior(fts[2])) / 2
    end

    return nothing
end

function test_chunked_abstraction(filepath, name)
    fts = FieldTimeSeries(filepath, name)
    fts_chunked = FieldTimeSeries(filepath, name; backend=InMemory(2), time_indexing=Cyclical())

    for t in eachindex(fts.times)
        fts_chunked[t] == fts[t]
    end

    min_fts, max_fts = extrema(fts)

    # Test cyclic time interpolation with update_field_time_series!
    times = map(Time, 0:0.1:300)
    for time in times
        @test minimum(fts_chunked[time]) ≥ min_fts
        @test maximum(fts_chunked[time]) ≤ max_fts
    end

    return nothing
end

function test_time_interpolation()
    times = rand(100) * 100
    times = sort(times) # random times between 0 and 100

    min_t, max_t = extrema(times)

    grid = RectilinearGrid(size = (1, 1, 1), extent = (1, 1, 1))

    fts_cyclic = FieldTimeSeries{Nothing, Nothing, Nothing}(grid, times; time_indexing = Cyclical())
    fts_clamp  = FieldTimeSeries{Nothing, Nothing, Nothing}(grid, times; time_indexing = Clamp())

    for t in eachindex(times)
        fill!(fts_cyclic[t], t / 2) # value of the field between 0.5 and 50
        fill!(fts_clamp[t], t / 2)  # value of the field between 0.5 and 50
    end

    # Let's test that the field remains bounded between 0.5 and 50
    for time in Time.(collect(0:0.1:100))
        @test fts_cyclic[1, 1, 1, time] ≤ 50
        @test fts_cyclic[1, 1, 1, time] ≥ 0.5

        if time.time > max_t
            @test fts_clamp[1, 1, 1, time] == 50
        elseif time.time < min_t
            @test fts_clamp[1, 1, 1, time] == 0.5
        else
            @test fts_clamp[1, 1, 1, time] ≈ fts_cyclic[1, 1, 1, time]
        end
    end

    return nothing
end

function test_field_dataset_indexing(Backend, filepath3d)
    ds = FieldDataset(filepath3d, backend=Backend())

    @test ds isa FieldDataset
    @test length(keys(ds)) == 8

    for var_str in ("u", "v", "w", "T", "S", "b", "ζ", "ke")
        @test var_str in keys(ds)
        @test ds[var_str] isa FieldTimeSeries
        @test ds[var_str][1] isa Field
    end

    for var_sym in (:u, :v, :w, :T, :S, :b, :ζ, :ke)
        @test ds[var_sym] isa FieldTimeSeries
        @test ds[var_sym][2] isa Field
    end

    @test ds.u isa FieldTimeSeries
    @test ds.v isa FieldTimeSeries
    @test ds.w isa FieldTimeSeries
    @test ds.T isa FieldTimeSeries
    @test ds.S isa FieldTimeSeries
    @test ds.b isa FieldTimeSeries
    @test ds.ζ isa FieldTimeSeries
    @test ds.ke isa FieldTimeSeries

    return nothing
end

function test_field_time_series_parallel_reading(Backend, filepath3d)
    reader_kw = Dict(:parallel_read => true)
    u3 = FieldTimeSeries(filepath3d, "u"; backend=Backend(), reader_kw)
    b3 = FieldTimeSeries(filepath3d, "b"; backend=Backend(), reader_kw)

    @test u3 isa FieldTimeSeries
    @test b3 isa FieldTimeSeries
    @test u3[1] isa Field
    @test b3[1] isa Field

    return nothing
end

function test_field_dataset_parallel_reading(Backend, filepath3d)
    reader_kw = (; parallel_read = true)
    ds = FieldDataset(filepath3d; backend=Backend(), reader_kw)

    @test ds isa FieldDataset
    @test ds.u isa FieldTimeSeries
    @test ds.b isa FieldTimeSeries
    @test ds.u[1] isa Field
    @test ds.b[1] isa Field

    return nothing
end

function test_interpolation_with_in_memory_backends(filepath_sine)
    grid = RectilinearGrid(size=(1, 1, 1), extent=(1, 1, 1))
    times = 0:0.1:3

    sinf(t) = sin(2π * t / 3)

    fts = FieldTimeSeries{Center, Center, Center}(grid, times; backend=OnDisk(), path=filepath_sine, name="f")

    f = CenterField(grid)
    for (i, time) in enumerate(fts.times)
        set!(f, (x, y, z) -> sinf(time))
        set!(fts, f, i)
    end

    # Now we load the FTS partly in memory
    # using different time indexing strategies
    M = 5
    fts_lin = FieldTimeSeries(filepath_sine, "f"; backend = InMemory(M), time_indexing = Linear())
    fts_cyc = FieldTimeSeries(filepath_sine, "f"; backend = InMemory(M), time_indexing = Cyclical())
    fts_clp = FieldTimeSeries(filepath_sine, "f"; backend = InMemory(M), time_indexing = Clamp())

    # Test that linear interpolation is correct within the time domain
    for time in 0:0.01:last(fts.times)
        tidx = findfirst(fts.times .> time)
        if !isnothing(tidx)
            t⁻ = fts.times[tidx - 1]
            t⁺ = fts.times[tidx]

            Δt⁺ = (time - t⁻) / (t⁺ - t⁻)

            @test fts_lin[Time(time)][1, 1, 1] ≈ (sinf(t⁻) * (1 - Δt⁺) + sinf(t⁺) * Δt⁺)
            @test fts_cyc[Time(time)][1, 1, 1] ≈ (sinf(t⁻) * (1 - Δt⁺) + sinf(t⁺) * Δt⁺)
            @test fts_clp[Time(time)][1, 1, 1] ≈ (sinf(t⁻) * (1 - Δt⁺) + sinf(t⁺) * Δt⁺)
        end
    end

    # Test that the time interpolation is correct outside the time domain
    Δt = fts.times[end] - fts.times[end-1]
    Tf = last(fts.times)
    from = Tf+1
    to = 2Tf

    for t in from:0.01:to
        dfdt = (fts_lin[end][1, 1, 1] - fts_lin[end-1][1, 1, 1]) / Δt
        extrapolated = (t - Tf) * dfdt
        @test fts_lin[Time(t)][1, 1, 1] ≈ extrapolated
        @test fts_clp[Time(t)][1, 1, 1] ≈ fts_clp[end][1, 1, 1]
    end

    return nothing
end

function test_time_interpolation_keeps_boundary_conditions(arch)
    grid = RectilinearGrid(arch, size=(4, 1, 1), extent=(1, 1, 1), topology=(Bounded, Periodic, Bounded))
    boundary_conditions = FieldBoundaryConditions(grid, (Center(), Center(), Center()); west = ValueBoundaryCondition(0))
    fts = FieldTimeSeries{Center, Center, Center}(grid, [0.0, 1.0]; boundary_conditions)
    set!(fts[1], 1)
    set!(fts[2], 3)

    interpolated = fts[Time(0.5)]
    Hx, Hy, Hz = halo_size(grid)
    west_halo = Array(parent(interpolated))[Hx, Hy + 1, Hz + 1]

    @test west_halo == -2

    return nothing
end

function test_field_time_series_with_subsetted_times(backend)
    grid = RectilinearGrid(size = (4, 4, 4), extent = (1, 1, 1))
    output_times = 0:0.1:1
    dir = mktempdir()
    path = joinpath(dir, "test_fts_subsetted_times.jld2")
    name = "c"

    field_time_series = FieldTimeSeries{Center, Center, Center}(
        grid, output_times;  backend = OnDisk(), path, name
    )

    for (i, t) in enumerate(output_times)
        field= CenterField(grid)
        set!(field, Returns(t))
        set!(field_time_series, field, i)
    end

    subset_times = output_times[end-5:end]

    field_time_series_subset = FieldTimeSeries(path, name; backend, times=subset_times)

    @test field_time_series_subset.times == subset_times

    for (i, t) in enumerate(subset_times)
        @test field_time_series_subset[i][1, 1, 1] == t
        @test field_time_series_subset[i] == field_time_series[Time(subset_times[i])]
    end

    rm(dir; recursive=true, force=true)
end

function test_field_time_series_time_average(arch)
    grid = RectilinearGrid(arch, size=(2, 1, 4), extent=(1, 1, 1))
    times = 0:7
    bounds = 0:8:64

    ramp = FieldTimeSeries{Center, Center, Center}(grid, times)
    for n in 1:8
        set!(ramp[n], n)
    end

    # Windows of 31, 31, and the 2 units left over, so samples 4 and 8 straddle an edge.
    last_window_log = (:warn, "The last window spans 2 rather than 31")
    averaged = @test_logs last_window_log time_average(ramp, bounds, 31)
    values = Array(interior(averaged))

    @test Array(averaged.times) == [15.5, 46.5, 63]
    @test values[1, 1, 1, 1] ≈ (8 * 1 + 8 * 2 + 8 * 3 + 7 * 4) / 31
    @test values[1, 1, 1, 2] ≈ (1 * 4 + 8 * 5 + 8 * 6 + 8 * 7 + 6 * 8) / 31
    @test values[1, 1, 1, 3] ≈ 8

    whole_record = @test_logs (:warn, "The last window spans 64 rather than 100") time_average(ramp, bounds, 100)
    @test Array(whole_record.times) == [32]
    @test Array(interior(whole_record))[1, 1, 1, 1] ≈ mean(1:8)

    @test_throws ArgumentError time_average(ramp, times, 31)

    # A NaN sample drops out of the cell that carries it and the rest renormalize.
    gap = Array(interior(ramp[2]))
    gap[1, 1, :] .= NaN
    copyto!(interior(ramp[2]), gap)
    gappy = Array(interior(@test_logs last_window_log time_average(ramp, bounds, 31)))
    @test gappy[1, 1, 1, 1] ≈ (8 * 1 + 8 * 3 + 7 * 4) / 23
    @test gappy[2, 1, 1, 1] ≈ (8 * 1 + 8 * 2 + 8 * 3 + 7 * 4) / 31

    for n in 1:8
        set!(ramp[n], NaN)
    end
    @test all(isnan, Array(interior(@test_logs last_window_log time_average(ramp, bounds, 31))))

    # A partly resident series streamed from disk averages to the same numbers.
    path = joinpath(mktempdir(), "ramp.jld2")
    ondisk = FieldTimeSeries{Center, Center, Center}(grid, times; backend=OnDisk(), path, name="ramp")
    sample = CenterField(grid)
    for n in 1:8
        set!(sample, n)
        set!(ondisk, sample, n)
    end
    windowed = FieldTimeSeries(path, "ramp"; architecture=arch, backend=InMemory(2))
    @test Array(interior(@test_logs last_window_log time_average(windowed, bounds, 31))) == values

    surface = FieldTimeSeries{Center, Center, Center}(grid, times; indices=(:, :, 4))
    for n in 1:8
        set!(surface[n], n)
    end
    sliced = @test_logs last_window_log time_average(surface, bounds, 31)
    @test sliced.indices == surface.indices
    @test size(interior(sliced)) == (2, 1, 1, 3)
    @test Array(interior(sliced))[1, 1, 1, 3] ≈ 8

    cyclic = FieldTimeSeries{Center, Center, Center}(grid, times; time_indexing=Cyclical())
    @test (@test_logs last_window_log time_average(cyclic, bounds, 31)).time_indexing isa Cyclical

    return nothing
end

#####
##### Run tests
#####

function test_precomputed_time_interpolator(arch)
    grid = RectilinearGrid(arch, size=(2, 2, 2), extent=(1, 1, 1))
    times = [0, 1, 3]

    for time_indexing in (Linear(), Clamp(), Cyclical())
        fts = FieldTimeSeries{Center, Center, Center}(grid, times; time_indexing)
        for n in 1:length(times)
            set!(fts[n], (x, y, z) -> n * x)
        end

        # A `TimeInterpolator` built on the host reads the same value as `Time(t)`, which
        # searches `times` at the point of use.
        for t in (-1, 0, 0.5, 1, 2.25, 3, 4)
            time_interpolator = cpu_interpolating_time_indices(arch, fts.times, fts.time_indexing, t)
            for (i, j, k) in ((1, 1, 1), (2, 1, 2))
                @test @allowscalar fts[i, j, k, time_interpolator] == fts[i, j, k, Time(t)]
            end
        end
    end

    return nothing
end

@kernel function _read_with_getvalue!(value, series, grid, time)
    i, j, k = @index(Global, NTuple)
    @inbounds value[i, j, k] = getvalue(series, i, j, k, grid, time)
end

@kernel function _read_named_tuple_with_getvalue!(value, series, grid, time)
    i, j, k = @index(Global, NTuple)
    v = getvalue((; series, offset=1), i, j, k, grid, time)
    @inbounds value[i, j, k] = v.series + v.offset
end

function test_getvalue_field_time_series(arch)
    grid = RectilinearGrid(arch, size=(2, 2, 2), extent=(1, 1, 1))
    fts = FieldTimeSeries{Center, Center, Center}(grid, [0, 1, 3])
    for n in 1:3
        set!(fts[n], (x, y, z) -> n * x + z)
    end

    value = CenterField(grid)
    t = 2.25
    expected = 0.375 * Array(interior(fts[2])) + 0.625 * Array(interior(fts[3]))
    time_interpolator = cpu_interpolating_time_indices(arch, fts.times, fts.time_indexing, t)

    for time in (Clock(time=t), Time(t), time_interpolator)
        launch!(arch, grid, :xyz, _read_with_getvalue!, value, fts, grid, time)
        @test Array(interior(value)) ≈ expected

        launch!(arch, grid, :xyz, _read_named_tuple_with_getvalue!, value, fts, grid, time)
        @test Array(interior(value)) ≈ expected .+ 1
    end

    return nothing
end

# `Float32` data with `Float64` times: an exact hit and an interpolated read have one type
function test_type_stable_time_interpolation()
    grid = RectilinearGrid(Float32; size = (2, 2, 2), extent = (1, 1, 1))
    fts = FieldTimeSeries{Center, Center, Center}(grid, [0.0, 1.0])
    set!(fts[1], 1)
    set!(fts[2], 3)
    fill_halo_regions!(fts)

    for t in (0.0, 0.5)
        @test @inferred(getindex(fts, 1, 1, 1, Time(t))) == 1 + 2t
        @test @inferred(interpolate((0.25, 0.25, 0.25), Time(t), fts, (Center(), Center(), Center()), grid)) == 1 + 2t
    end

    return nothing
end

netcdf_reader_log = (:warn, "Reading boundary conditions from NetCDF files is not supported for FieldTimeSeries. " *
                            "Using default FieldBoundaryConditions for `grid` and `location`.")

function test_in_memory_window_covers_time_span(arch)
    grid = RectilinearGrid(arch, size=(2, 2, 2), extent=(1, 1, 1))
    times = collect(0:1.0:6)
    filename = "fts_window_span_test.jld2"
    f_tmp = Field{Center, Center, Center}(grid)
    f = FieldTimeSeries{Center, Center, Center}(grid, times; backend=OnDisk(), path=filename, name="f")

    for n in eachindex(times)
        set!(f_tmp, n)
        set!(f, f_tmp, n)
    end

    fts = FieldTimeSeries(filename, "f"; architecture=arch, backend=InMemory(3))

    # A window loaded for t = 1.9 holds times 1, 2, 3 and so cannot serve t = 2.1
    update_field_time_series!(fts, Time(0.0))
    update_field_time_series!(fts, Time(1.9))
    @test time_indices(fts) == (1, 2, 3)

    update_field_time_series!(fts, Time(1.9), Time(2.1))
    @test time_indices(fts) == (2, 3, 4)
    @test all(on_architecture(CPU(), interior(fts[2])) .== 2)
    @test all(on_architecture(CPU(), interior(fts[4])) .== 4)

    @test_throws ArgumentError update_field_time_series!(fts, Time(1.9), Time(4.1))

    rm(filename, force=true)

    return nothing
end

@testset "OutputReaders" begin
    Nt = 5
    Nx, Ny, Nz = 16, 10, 5

    for arch in archs
        @testset "FieldTimeSeries rejects AbstractOperations [$(typeof(arch))]" begin
            grid = RectilinearGrid(arch, size=(2, 2, 2), extent=(1, 1, 1))
            times = 0:1.0:3
            a = FieldTimeSeries{Center, Center, Center}(grid, times)
            b = FieldTimeSeries{Center, Center, Center}(grid, times)
            [set!(a[n], n) for n in 1:length(times)]
            [set!(b[n], 2n) for n in 1:length(times)]

            # Operations with FieldTimeSeries operands would silently drop
            # the time dimension (issue #5758), so they throw instead.
            @test_throws ArgumentError a * b
            @test_throws ArgumentError a + b
            @test_throws ArgumentError a * 2
            @test_throws ArgumentError 2 * a
            @test_throws ArgumentError sqrt(a)
            @test_throws ArgumentError -a
            @test_throws ArgumentError +(a, b, b)
            @test_throws ArgumentError ∂x(a)

            # Slicing a snapshot out of the series still supports operations
            c = compute!(Field(a[2] * b[2]))
            @test CUDA.@allowscalar c[1, 1, 1] == 8
        end
    end

    for arch in archs
        if arch isa CPU
            @testset "FieldTimeSeries pickup" begin
                test_field_time_series_pickup(arch)
            end
        end

        @testset "FieldTimeSeries with Array boundary conditions [$(typeof(arch))]" begin
            test_field_time_series_array_boundary_conditions(arch)
        end
    end

    for output_writer in (JLD2Writer, NetCDFWriter)
        filepath1d, filepath2d, filepath3d, unsplit_filepath, split_filepath = generate_some_interesting_simulation_data(Nx, Ny, Nz; output_writer)

        # Each test reads six series
        reader_logs = output_writer == NetCDFWriter ? ntuple(_ -> netcdf_reader_log, 6) : ()

        for arch in archs
            @testset "FieldTimeSeries{InMemory} [$(typeof(arch))] with $output_writer" begin
                @test_logs reader_logs... test_field_time_series_in_memory_3d(arch, filepath3d, Nx, Ny, Nz, Nt)

                if output_writer == JLD2Writer
                    test_field_time_series_in_memory_2d(arch, filepath2d, Nx, Ny, Nt) # NetCDFWriter does not support 2D sliced fields with halos yet
                    test_field_time_series_in_memory_1d(arch, filepath1d, Nz, Nt) # FieldTimeSeries with NetCDF does not support 1D fields yet
                    test_field_time_series_in_memory_split(arch, split_filepath, unsplit_filepath) # FieldTimeSeries with NetCDF does not support split fields yet
                end
            end

            if output_writer == JLD2Writer
                @testset "FieldTimeSeries with Function boundary conditions [$(typeof(arch))] with $output_writer" begin
                    test_field_time_series_function_boundary_conditions(arch)
                end
            end

            if output_writer == JLD2Writer
                @testset "FieldTimeSeries with split files [$(typeof(arch))]" begin
                    test_field_time_series_split_files(arch)
                end
            end

            # TODO: Make FieldTimeSeries{OnDisk} work with NetCDFWriter
            if output_writer == JLD2Writer
                @testset "FieldTimeSeries{OnDisk} [$(typeof(arch))] with $output_writer" begin
                    test_field_time_series_on_disk(arch, filepath3d, filepath1d, Nx, Ny, Nz, Nt)
                end
            end

            @testset "FieldTimeSeries{InMemory} reductions with $output_writer" begin
                @test_logs reader_logs... test_field_time_series_reductions(filepath3d, Nt)
            end
        end

        # TODO: Make all of these features work with NetCDFWriter
        if output_writer == JLD2Writer
            @testset "Test chunked abstraction with $output_writer" begin
                test_chunked_abstraction(filepath3d, "T")
            end

            for Backend in [InMemory, OnDisk]
                @testset "FieldTimeSeries{$Backend} parallel reading with $output_writer" begin
                    test_field_time_series_parallel_reading(Backend, filepath3d)
                end
            end

            for Backend in [InMemory, OnDisk]
                @testset "FieldDataset{$Backend} indexing with $output_writer" begin
                    test_field_dataset_indexing(Backend, filepath3d)
                end
            end

            for Backend in [InMemory, OnDisk]
                @testset "FieldDataset{$Backend} parallel reading with $output_writer" begin
                    test_field_dataset_parallel_reading(Backend, filepath3d)
                end
            end
        end

        rm(dirname(filepath3d); recursive=true)
    end

    @testset "FieldTimeSeries reductions with dims" begin
        test_field_time_series_reductions_with_dims()
    end

    @testset "FieldTimeSeries with singleton integer indices" begin
        grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1))
        times = [0.0, 1.0]

        # Integer indices should work the same as UnitRange indices
        fts_int = FieldTimeSeries{Center, Center, Center}(grid, times; indices=(:, :, 4))
        fts_range = FieldTimeSeries{Center, Center, Center}(grid, times; indices=(:, :, 4:4))
        @test size(fts_int) == size(fts_range)
        @test indices(fts_int) == indices(fts_range)

        # Also test integer indices in other dimensions
        fts_i = FieldTimeSeries{Center, Center, Center}(grid, times; indices=(2, :, :))
        @test size(fts_i) == (1, 4, 4, 2)

        fts_j = FieldTimeSeries{Center, Center, Center}(grid, times; indices=(:, 3, :))
        @test size(fts_j) == (4, 1, 4, 2)

        # Test with loc/grid constructor directly
        fts_loc = FieldTimeSeries((Center(), Center(), Center()), grid, times; indices=(:, :, 4))
        @test size(fts_loc) == (4, 4, 1, 2)
    end

    @testset "Time Interpolation" begin
        test_time_interpolation()
    end

    @testset "Type-stable time interpolation" begin
        test_type_stable_time_interpolation()
    end

    for arch in archs
        @testset "Time interpolation keeps the series boundary conditions [$(typeof(arch))]" begin
            test_time_interpolation_keeps_boundary_conditions(arch)
        end
    end

    for arch in archs
        @testset "Precomputed TimeInterpolator [$(typeof(arch))]" begin
            test_precomputed_time_interpolator(arch)
        end

        @testset "getvalue reads a FieldTimeSeries at a clock's time [$(typeof(arch))]" begin
            test_getvalue_field_time_series(arch)
        end
    end

    for arch in archs
        @testset "FieldTimeSeries time_average [$(typeof(arch))]" begin
            test_field_time_series_time_average(arch)
        end
    end

    filepath_sine = joinpath(mktempdir(), "one_dimensional_sine.jld2")
    @testset "Test interpolation using `InMemory` backend" begin
        test_interpolation_with_in_memory_backends(filepath_sine)
    end
    rm(filepath_sine)

    @testset "Test indexing of FieldTimeSeries with specified times and backend $backend" for backend in (OnDisk(), InMemory(), InMemory(2))
        test_field_time_series_with_subsetted_times(backend)
    end

    # A series reachable only through a boundary condition must still be found, so that
    # `update_field_time_series!` advances its in-memory window.
    for arch in archs
    @testset "Series held by a boundary condition are extracted [$(typeof(arch))]" begin
        grid  = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1), topology=(Bounded, Bounded, Bounded))
        times = [0.0, 1.0, 2.0, 3.0]
        fts   = FieldTimeSeries{Center, Center, Center}(grid, times)

        plain(v) = ValueBoundaryCondition(v)
        west_driven(bc) = CenterField(grid; boundary_conditions =
            FieldBoundaryConditions(west = bc, east = plain(0.0), south = plain(0.0),
                                    north = plain(0.0), bottom = plain(0.0), top = plain(0.0)))

        @inline read_series(y, z, t, p) = @inbounds p.series[1, 1, 1, 1]

        conditions = (plain(fts),                                                        # the series itself
                      ValueBoundaryCondition(read_series; parameters = (; series = fts)), # a boundary function
                      plain(SeriesHoldingCondition(fts)))                                 # a condition storing it

        for bc in conditions
            c = west_driven(bc)
            @test has_field_time_series(typeof(c.boundary_conditions))
            @test length(extract_field_time_series(c)) == 1
            @test first(extract_field_time_series(c)) === fts
            # Reaching the series through the field must agree with reaching it directly.
            @test length(extract_field_time_series(c)) ==
                  length(extract_field_time_series(c.boundary_conditions))
        end

        @test extract_field_time_series(CenterField(grid)) == ()
        @test Base.return_types(extract_field_time_series, (typeof(CenterField(grid)),))[1] === Tuple{}
    end

    @testset "A clocked halo fill moves the window of a series held by a boundary condition [$(typeof(arch))]" begin
        grid  = RectilinearGrid(arch, size=(4, 4, 2), extent=(1, 1, 1))
        times = [0.5, 1.5, 2.5, 3.5]
        path  = joinpath(mktempdir(), "top_value.jld2")

        ondisk = FieldTimeSeries{Center, Center, Nothing}(grid, times; backend=OnDisk(), path, name="b")
        sample = Field{Center, Center, Nothing}(grid)
        for n in 1:4
            set!(sample, n)
            set!(ondisk, sample, n)
        end

        fts = FieldTimeSeries(path, "b"; architecture=arch, backend=InMemory(2), time_indexing=Cyclical())
        c_bcs = FieldBoundaryConditions(top=ValueBoundaryCondition(fts))
        model = HydrostaticFreeSurfaceModel(grid; tracers=:c, buoyancy=nothing, boundary_conditions=(; c=c_bcs))

        fts[3] # holds snapshots 3 and 4 in memory
        set!(model, c=0)

        # At t = 0 the cyclical series is halfway between snapshots 4 and 1
        @test @allowscalar model.tracers.c[1, 1, 3] ≈ 2 * 2.5
    end
    end

    # A series captured only as a `KernelFunctionOperation` argument (eg forcing built from a
    # prescribed atmosphere) must still be found, so that `update_field_time_series!` advances
    # its in-memory window even though it never appears in the field's boundary conditions.
    @testset "Series held by a computed field's operand are extracted [$(summary(arch))]" for arch in archs
        grid  = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1), topology=(Bounded, Bounded, Bounded))
        times = [0.0, 1.0, 2.0, 3.0]
        fts   = FieldTimeSeries{Center, Center, Center}(grid, times)

        @inline read_series(i, j, k, grid, clock, series) = @inbounds series[i, j, k, Time(clock.time)]

        clock = Clock{Float64}(time = 0)
        operation = KernelFunctionOperation{Center, Center, Center}(read_series, grid, clock, fts)
        computed_field = Field(operation)

        @test length(extract_field_time_series(computed_field)) == 1
        @test first(extract_field_time_series(computed_field)) === fts
    end

    for arch in archs
        @testset "Partly-in-memory window covers a time span [$(typeof(arch))]" begin
            test_in_memory_window_covers_time_span(arch)
        end
    end

end
