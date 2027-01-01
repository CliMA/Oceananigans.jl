include(joinpath(@__DIR__, "dependencies_for_runtests.jl"))

using Reactant

using Test
using OffsetArrays
using Oceananigans
using Oceananigans.Architectures
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.TurbulenceClosures: CATKEVerticalDiffusivity
using Oceananigans.OrthogonalSphericalShellGrids: RotatedLatitudeLongitudeGrid
using Oceananigans.Utils: launch!
using SeawaterPolynomials: TEOS10EquationOfState
using KernelAbstractions: @kernel, @index
using Random

if get(ENV, "TEST_ARCHITECTURE", "CPU") == "GPU"
    Reactant.set_default_backend("gpu")
else
    Reactant.set_default_backend("cpu")
end

const OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)
const reactant_compile_options = OceananigansReactantExt.reactant_compile_options

bottom_height(x, y) = - 0.5

function r_run!(sim, r_time_step!, r_first_time_step!)
    # A device number on a Reactant Simulation: this eager loop bounds its range on the host
    stop_iteration = Int(sim.stop_iteration)
    start_iteration = iteration(sim) + 1
    for n = start_iteration:stop_iteration
        if n == 1
            r_first_time_step!(sim.model, sim.Δt)
        else
            r_time_step!(sim.model, sim.Δt)
        end
    end
    return nothing
end

function test_reactant_model_correctness(GridType, ModelType, grid_kw, model_kw; immersed_boundary_grid=true, active_cells_map=false)
    r_arch = ReactantState()
    r_grid = GridType(r_arch; grid_kw...)
    grid = GridType(CPU(); grid_kw...)

    if immersed_boundary_grid
        grid = ImmersedBoundaryGrid(grid, GridFittedBottom(bottom_height); active_cells_map)
        r_grid = ImmersedBoundaryGrid(r_grid, GridFittedBottom(bottom_height); active_cells_map)
        @test isnothing(r_grid.interior_active_cells) == !active_cells_map
        @test isnothing(r_grid.active_z_columns) == !active_cells_map
        @test isnothing(grid.interior_active_cells) == !active_cells_map
        @test isnothing(grid.active_z_columns) == !active_cells_map
    end

    r_model = ModelType(r_grid; model_kw...)
    model = ModelType(grid; model_kw...)

    ui = randn(size(model.velocities.u)...)
    vi = randn(size(model.velocities.v)...)

    set!(model, u=ui, v=vi)
    set!(r_model, u=ui, v=vi)

    u, v, w = model.velocities
    ru, rv, rw = r_model.velocities

    # Note that r_model halos are not filled during set!
    # It's complicated to test this currently because the halo
    # regions have different paddings, so we don't do it.

    @jit compile_options=reactant_compile_options(raise=false, raise_first=false) Oceananigans.TimeSteppers.update_state!(r_model)

    # Test that fields were set correctly
    @info "  After setting an initial condition:"
    rui = Array(interior(ru))
    rvi = Array(interior(rv))
    rwi = Array(interior(rw))

    ui = Array(interior(u))
    vi = Array(interior(v))
    wi = Array(interior(w))

    @show maximum(abs.(ui .- rui))
    @show maximum(abs.(vi .- rvi))
    @show maximum(abs.(wi .- rwi))

    @test ui ≈ rui
    @test vi ≈ rvi
    @test wi ≈ rwi

    Oceananigans.TimeSteppers.update_state!(model)
    Oceananigans.Models.HydrostaticFreeSurfaceModels.compute_hydrostatic_momentum_tendencies!(model, model.velocities, :xyz)
    @jit compile_options=reactant_compile_options(raise=false, raise_first=false) Oceananigans.TimeSteppers.update_state!(r_model)

    mod = @code_hlo optimize=:before_jit Oceananigans.Models.HydrostaticFreeSurfaceModels.compute_hydrostatic_momentum_tendencies!(r_model, r_model.velocities, :xyz)
    @jit compile_options=reactant_compile_options(raise=false, raise_first=false) Oceananigans.Models.HydrostaticFreeSurfaceModels.compute_hydrostatic_momentum_tendencies!(r_model, r_model.velocities, :xyz)

    Gu = model.timestepper.Gⁿ.u
    Gv = model.timestepper.Gⁿ.v
    rGu = r_model.timestepper.Gⁿ.u
    rGv = r_model.timestepper.Gⁿ.v

    # Test whether there are NaN in the tendencies
    @info "  Momentum tendencies after calling compute_hydrostatic_momentum_tendencies:"
    rGui = Array(interior(rGu))
    rGvi = Array(interior(rGv))

    Gui = Array(interior(Gu))
    Gvi = Array(interior(Gv))

    @show maximum(abs.(Gui .- rGui))
    @show maximum(abs.(Gvi .- rGvi))

    @test Gui ≈ rGui
    @test Gvi ≈ rGvi

    # Deduce a stable time-step
    Δx = minimum_xspacing(grid)
    Δt = 1e-6 * Δx

    # Stop iteration for both simulations
    stop_iteration = 3

    # What we normally do:
    simulation = Simulation(model; Δt, stop_iteration, verbose=false)
    run!(simulation)

    @info "  After running 3 time steps, the non-reactant model:"
    @test iteration(simulation) == stop_iteration
    @test time(simulation) == 3Δt

    # Reactant time now:
    r_simulation = Simulation(r_model; Δt, stop_iteration, verbose=false)

    Nsteps = ConcreteRNumber(3)
    @time "  Compiling r_run!" begin
        r_first_time_step! = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) Oceananigans.TimeSteppers.first_time_step!(r_model, Δt)
        r_time_step! = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) Oceananigans.TimeSteppers.time_step!(r_model, Δt)
        r_time_step_sim! = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) Oceananigans.TimeSteppers.time_step!(r_simulation)
    end

    @time "  Executing r_run!" begin
        r_run!(r_simulation, r_time_step!, r_first_time_step!)
    end

    @info "  After running 3 time steps, the reactant model:"
    @test iteration(r_simulation) == stop_iteration
    @test time(r_simulation) == 3Δt

    # Some tests
    # Things ran normally:
    @test iteration(r_simulation) == iteration(simulation)
    @test time(r_simulation) == time(simulation)

    rui = Array(interior(ru))
    rvi = Array(interior(rv))
    rwi = Array(interior(rw))

    ui = Array(interior(u))
    vi = Array(interior(v))
    wi = Array(interior(w))

    @show maximum(abs, ui)
    @show maximum(abs, vi)
    @show maximum(abs, wi)

    @show maximum(abs.(ui .- rui))
    @show maximum(abs.(vi .- rvi))
    @show maximum(abs.(wi .- rwi))

    @test ui ≈ rui
    @test vi ≈ rvi
    @test wi ≈ rwi

    # Running a few more time-steps works too:
    r_simulation.stop_iteration += 2
    r_run!(r_simulation, r_time_step!, r_first_time_step!)
    #r_time_step_for!(r_simulation, 2)
    @test iteration(r_simulation) == 5
    @test time(r_simulation) == 5Δt

    @test try
        r_time_step_sim!(r_simulation)
        true
    catch err
        false
        throw(err)
    end

    return r_simulation
end

function add_one!(f)
    arch = architecture(f)
    launch!(arch, f.grid, :xyz, _add_one!, f)
    return f
end

@kernel function _add_one!(f)
    i, j, k = @index(Global, NTuple)
    @inbounds f[i, j, k] += 1
end

double(i, j, k, grid, c) = @inbounds 2 * c[i, j, k]

# Builds the operation inside the traced function and passes it to the kernel within a NamedTuple
function compute_doubled!(out, c)
    operations = (; doubled = KernelFunctionOperation{Center, Center, Center}(double, c.grid, c))
    launch!(architecture(out), out.grid, :xyz, _compute_doubled!, out, operations)
    return out
end

@kernel function _compute_doubled!(out, operations)
    i, j, k = @index(Global, NTuple)
    @inbounds out[i, j, k] = operations.doubled[i, j, k]
end
