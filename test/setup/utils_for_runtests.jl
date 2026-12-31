using Oceananigans.TimeSteppers: QuasiAdamsBashforth2TimeStepper, RungeKutta3TimeStepper, update_state!
using Oceananigans.DistributedComputations: Distributed, Partition, child_architecture, Fractional, Equal
using Oceananigans.OutputWriters: fetch_and_convert_output
using Statistics: mean, std

# Are the test running on the GPUs?
# Are the test running in parallel?
child_arch = get(ENV, "TEST_ARCHITECTURE", "CPU") == "GPU" ? GPU() : CPU()
mpi_test   = get(ENV, "MPI_TEST", nothing) == "true"

# Sometimes when running tests in parallel, the CUDA.jl package is not loaded correctly.
# This function is a failsafe to re-load CUDA.jl using the suggested cach compilation from
# https://github.com/JuliaGPU/CUDA.jl/blob/a085bbb3d7856dfa929e6cdae04a146a259a2044/src/initialization.jl#L105
# To make sure Julia restarts, an error is thrown.
function reset_cuda_if_necessary()

    # Do nothing if we are on the CPU
    if child_arch isa CPU
        return
    end

    try
        c = CUDA.zeros(10) # This will fail if CUDA is not available
    catch err

        # Avoid race conditions and precompile on rank 0 only
        if MPI.Comm_rank(MPI.COMM_WORLD) == 0
            pkg = Base.PkgId(Base.UUID("76a88914-d11a-5bdc-97e0-2f5a05c973a2"), "CUDA_Runtime_jll")
            Base.compilecache(pkg)
            @info "CUDA.jl was not correctly loaded. Re-loading CUDA.jl and re-starting Julia."
        end

        MPI.Barrier(MPI.COMM_WORLD)

        # re-start Julia and re-load CUDA.jl
        throw(err)
    end
end

function test_architectures()
    # If MPI is initialized with MPI.Comm_size > 0, we are running in parallel.
    # We test several different configurations: `Partition(x = 4)`, `Partition(y = 4)`,
    # `Partition(x = 2, y = 2)`, and different fractional subdivisions in x, y and xy
    if mpi_test
        if MPI.Initialized() && MPI.Comm_size(MPI.COMM_WORLD) == 4
            return (Distributed(child_arch; synchronized_communication=false, partition=Partition(4)),
                    Distributed(child_arch; synchronized_communication=false, partition=Partition(1, 4)),
                    Distributed(child_arch; synchronized_communication=false, partition=Partition(2, 2)),
                    Distributed(child_arch; synchronized_communication=false, partition=Partition(x = Fractional(1, 2, 3, 4))),
                    Distributed(child_arch; synchronized_communication=false, partition=Partition(y = Fractional(1, 2, 3, 4))),
                    Distributed(child_arch; synchronized_communication=false, partition=Partition(x = Fractional(1, 2), y = Equal())))
                    Distributed(child_arch; synchronized_communication=false, partition=Partition(x = Fractional(1, 2), y = Fractional(1, 2)))
        else
            return throw("The MPI partitioning is not correctly configured.")
        end
    else
        return tuple(child_arch)
    end
end

# GPUArraysCore has a scoped helper for allowing scalar indexing, but not for
# disallowing it. Preserve the task-local setting so strict GPU tests do not affect
# testsets that run afterwards.
function with_scalar_indexing_disallowed(f)
    scalar_indexing = get(task_local_storage(), :ScalarIndexing, nothing)
    task_local_storage(:ScalarIndexing, GPUArraysCore.ScalarDisallowed)

    try
        return f()
    finally
        if isnothing(scalar_indexing)
            delete!(task_local_storage(), :ScalarIndexing)
        else
            task_local_storage(:ScalarIndexing, scalar_indexing)
        end
    end
end

# For nonhydrostatic simulations we cannot use `Fractional` at the moment (requirements
# for the tranpose are more stringent than for hydrostatic simulations).
function nonhydrostatic_regression_test_architectures()
    # If MPI is initialized with MPI.Comm_size > 0, we are running in parallel.
    # We test 3 different configurations: `Partition(x = 4)`, `Partition(y = 4)`
    # and `Partition(x = 2, y = 2)`
    if mpi_test
        if MPI.Initialized() && MPI.Comm_size(MPI.COMM_WORLD) == 4
            return (Distributed(child_arch; partition = Partition(4)),
                    Distributed(child_arch; partition = Partition(1, 4)),
                    Distributed(child_arch; partition = Partition(2, 2)))
        else
            return throw("The MPI partitioning is not correctly configured.")
        end
    else
        return tuple(child_arch)
    end
end

#####
##### Grid utils
#####

# TODO: docstring?
function center_clustered_coord(N, L, x₀)
    Δz(k)   = k < N / 2 + 1 ? 2 / (N - 1) * (k - 1) + 1 : - 2 / (N - 1) * (k - N) + 1
    z_faces = zeros(N+1)
    for k = 2:N+1
        z_faces[k] = z_faces[k-1] + 3 - Δz(k-1)
    end
    z_faces = z_faces ./ z_faces[end] .* L .+ x₀
    return z_faces
end

# TODO: docstring?
function boundary_clustered_coord(N, L, x₀)
    Δz(k)   = k < N / 2 + 1 ? 2 / (N - 1) * (k - 1) + 1 : - 2 / (N - 1) * (k - N) + 1
    z_faces = zeros(N+1)
    for k = 2:N+1
        z_faces[k] = z_faces[k-1] + Δz(k-1)
    end
    z_faces = z_faces ./ z_faces[end] .* L .+ x₀
    return z_faces
end

#####
##### Useful kernels
#####

@kernel function ∇²!(∇²f, grid, f)
    i, j, k = @index(Global, NTuple)
    @inbounds ∇²f[i, j, k] = ∇²ᶜᶜᶜ(i, j, k, grid, f)
end

@kernel function divergence!(grid, u, v, w, div)
    i, j, k = @index(Global, NTuple)
    @inbounds div[i, j, k] = divᶜᶜᶜ(i, j, k, grid, u, v, w)
end

function compute_∇²!(∇²ϕ, ϕ, arch, grid)
    fill_halo_regions!(ϕ)
    launch!(arch, grid, :xyz, ∇²!, ∇²ϕ, grid, ϕ)
    fill_halo_regions!(∇²ϕ)
    return nothing
end

#####
##### Useful utilities
#####

function get_output_tuple(output, iter, tuplename)
    file = jldopen(output.filepath, "r")
    output_tuple = file["timeseries/$tuplename/$iter"]
    close(file)
    return output_tuple
end

function run_script(replace_strings, script_name, script_filepath, module_suffix="")
    file_content = read(script_filepath, String)
    test_script_filepath = joinpath(mktempdir(), script_name * "_test.jl")

    for strs in replace_strings
        new_file_content = replace(file_content, strs[1] => strs[2])
        if new_file_content == file_content
            error("$(strs[1]) => $(strs[2]) replacement not found in $script_filepath. " *
                  "Make sure the script has not changed, otherwise the test might take a long time.")
            return false
        else
            file_content = new_file_content
        end
    end

    open(test_script_filepath, "w") do f
        # Wrap test script inside module to avoid polluting namespaces
        write(f, "module _Test_$script_name" * "_$module_suffix\n")
        write(f, file_content)
        write(f, "\nend # module")
    end

    try
        include(test_script_filepath)
    catch err
        @error sprint(showerror, err)

        # Print the content of the file to the test log, with line numbers, for debugging
        test_file_content = read(test_script_filepath, String)
        delineated_file_content = split(test_file_content, "\n")
        for (number, line) in enumerate(delineated_file_content)
            @printf("% 3d %s\n", number, line)
        end

        return false
    end

    return true
end

#####
##### Boundary condition utils
#####

@inline parameterized_discrete_func(i, j, grid, clock, model_fields, p) = - p.μ * model_fields.u[i, j, grid.Nz]
@inline discrete_func(i, j, grid, clock, model_fields) = - model_fields.u[i, j, grid.Nz]
@inline parameterized_fun(ξ, η, t, p) = p.μ * cos(p.ω * t)
@inline field_dependent_fun(ξ, η, t, u, v, w) = - w * sqrt(u^2 + v^2)
@inline exploding_fun(ξ, η, t, T, S, p) = - p.μ * cosh(S - p.S0) * exp((T - p.T0) / p.λ)

# Many bc. Very many
                 integer_bc(C, FT=Float64, ArrayType=Array) = BoundaryCondition(C, 1)
                   float_bc(C, FT=Float64, ArrayType=Array) = BoundaryCondition(C, FT(π))
              irrational_bc(C, FT=Float64, ArrayType=Array) = BoundaryCondition(C, π)
                   array_bc(C, FT=Float64, ArrayType=Array) = BoundaryCondition(C, ArrayType(rand(FT, 1, 1)))
         simple_function_bc(C, FT=Float64, ArrayType=Array) = BoundaryCondition(C, (ξ, η, t) -> exp(ξ) * cos(η) * sin(t))
  parameterized_function_bc(C, FT=Float64, ArrayType=Array) = BoundaryCondition(C, parameterized_fun, parameters=(μ=0.1, ω=2π))
field_dependent_function_bc(C, FT=Float64, ArrayType=Array) = BoundaryCondition(C, field_dependent_fun, field_dependencies=(:u, :v, :w))
       discrete_function_bc(C, FT=Float64, ArrayType=Array) = BoundaryCondition(C, discrete_func, discrete_form=true)

       parameterized_discrete_function_bc(C, FT=Float64, ArrayType=Array) = BoundaryCondition(C, parameterized_discrete_func, discrete_form=true, parameters=(μ=0.1,))
parameterized_field_dependent_function_bc(C, FT=Float64, ArrayType=Array) = BoundaryCondition(C, exploding_fun, field_dependencies=(:T, :S), parameters=(S0=35, T0=100, μ=2π, λ=FT(2)))

# Create a 2D (x-y) FieldTimeSeries for use as a top/bottom boundary condition
function field_time_series_bc(C, FT=Float64, ArrayType=Array)
    arch = architecture(ArrayType)
    grid = RectilinearGrid(arch, size=(1, 1), x=(0, 1), y=(0, 1), topology=(Periodic, Periodic, Flat))
    times = [0.0, 1.0]
    fts = FieldTimeSeries{Center, Center, Nothing}(grid, times)
    set!(fts, (x, y, t) -> FT(π))
    return BoundaryCondition(C, fts)
end

function test_output_buffer_reuse(Writer, arch, FT)
    dir = mktempdir()
    grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
    model = NonhydrostaticModel(grid; tracers=(:c, :b))
    c, b = model.tracers
    writer = Writer(model, model.tracers; dir, filename="buffer_reuse", schedule=IterationInterval(1),
                    array_type=Array{FT}, with_halos=true)

    set!(model, c=1/3, b=2)
    first_c = fetch_and_convert_output(c, model, writer)
    first_b = fetch_and_convert_output(b, model, writer)
    @test first_c isa Array{FT, 3}
    @test first_c == Array{FT}(Array(parent(c)))
    @test first_b == Array{FT}(Array(parent(b)))

    set!(model, c=2/3)
    second_c = fetch_and_convert_output(c, model, writer)
    @test second_c == Array{FT}(Array(parent(c)))
    @test (second_c === first_c) == (arch isa GPU)
    @test first_b == Array{FT}(Array(parent(b)))

    rm(dir; recursive=true)
    return nothing
end

function test_asynchronous_output(Writer, arch)
    dir = mktempdir()

    filepaths = map((false, true)) do asynchronous
        grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
        model = NonhydrostaticModel(grid; tracers=:c)
        set!(model, u=(x, y, z) -> sin(2π * x) * cos(2π * y), v=(x, y, z) -> -cos(2π * x) * sin(2π * y), c=(x, y, z) -> sin(2π * x))
        simulation = Simulation(model, Δt=0.01, stop_iteration=5, verbose=false)

        # Output with the model eltype, so that only a copy of the model state keeps earlier iterations intact
        writer = Writer(model, merge(model.velocities, model.tracers); dir, filename="asynchronous_$asynchronous",
                        schedule=IterationInterval(1), array_type=Array{Float64}, asynchronous)

        simulation.output_writers[:writer] = writer
        run!(simulation)
        return writer.filepath
    end

    for name in ("u", "c")
        synchronous_series, asynchronous_series = (@test_logs(min_level=Logging.Error, FieldTimeSeries(filepath, name)) for filepath in filepaths)
        @test synchronous_series.times == asynchronous_series.times
        @test parent(synchronous_series) == parent(asynchronous_series)
    end

    rm(dir; recursive=true)
    return nothing
end

# ParallelTestRunner.jl spawns new jobs with `@async` (via Malt.jl), which uses a smaller task
# stack.  Provide a utility to run some code with a larger task stack, borrowed from Breeze.jl.
macro with_stack_size(stack_size, expr)
    return quote
        local _size = $(esc(stack_size))
        _size isa Integer || error("Stack size must be an integer")
        local task = Task(() -> $(esc(expr)), _size)
        schedule(task)
        wait(task)
        fetch(task)
    end
end

macro with_stack_size(expr)
    return :(@with_stack_size 16 << 20 $(esc(expr)))
end
