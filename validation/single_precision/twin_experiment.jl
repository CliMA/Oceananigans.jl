# Float32 / Float64 twin experiment: baroclinic adjustment of a thermohaline front in a reentrant
# β-plane channel (adapted from examples/baroclinic_adjustment.jl), with z-star coordinates,
# TEOS-10, a split-explicit free surface and vertically implicit diffusion. One Float32 run,
# one Float64 control and a Float64 ensemble whose initial temperature is perturbed with
# independent noise of the same size as the control's seed noise.
#
# Every member runs in its own process so that wall time and peak memory are per member:
#
#     julia --project=validation/single_precision validation/single_precision/twin_experiment.jl
#
# runs the 7 members and writes baselines/twin_experiment.toml. A single member is
#
#     julia --project=validation/single_precision validation/single_precision/twin_experiment.jl member Float32 0
#
# A Stage 4 member, with the standard (`teos10`) or re-centered (`recentered`) equation of state and a
# rounding treatment (a key of `twin_rounding_treatments`), optionally with another time stepper, is
#
#     julia --project=validation/single_precision validation/single_precision/twin_experiment.jl option Float32 recentered compensated
#     julia --project=validation/single_precision validation/single_precision/twin_experiment.jl option Float32 recentered compensated SplitRungeKutta3
#
# and the comparison of every Stage 4 member with the Float64 control and ensemble is
#
#     julia --project=validation/single_precision validation/single_precision/twin_experiment.jl options
#
# Later stages can call `run_twin_member(FT; label, model_kwargs...)` with extra model keyword
# arguments and pass the labels to `compare_twins`.

using Oceananigans
using Oceananigans.Units
using Oceananigans.Grids: MutableVerticalDiscretization
using Oceananigans.Operators: Vᶜᶜᶜ, Vᶠᶜᶜ, Vᶜᶠᶜ
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState, RecenteredTEOS10EquationOfState
using Printf
using Random
using Statistics
using TOML

include("single_precision_utils.jl")

const Nx = 48
const Ny = 48
const Nz = 20
const Lx = 1000kilometers
const Ly = 1000kilometers
const Lz = 4000
const Δt = 20minutes
const stop_time = 730days
const output_interval = 10days
const ensemble_size = 5
const output_directory = joinpath(@__DIR__, "output", "twin_experiment")

const reference_density = 1020
const heat_capacity = 3991.86795711963

#####
##### Initial condition: a surface-intensified front, as in baroclinic_adjustment.jl, in T and S
#####

ramp(y, Δy) = clamp(y / Δy + 1/2, 0, 1)

const thermocline_depth = 1000
const front_width = 100kilometers
const front_temperature_difference = 4
const front_salinity_difference = 1//2
const noise_amplitude = front_temperature_difference / 100

surface_profile(z) = exp(z / thermocline_depth)
initial_temperature(y, z) = 2 + (10 + front_temperature_difference * ramp(y, front_width)) * surface_profile(z)
initial_salinity(y, z) = 35 + (front_salinity_difference * ramp(y, front_width) - 1//2) * surface_profile(z)

# Generated in Float64, independently of the model float type, so all members share one state
function initial_tracers(grid; ensemble_member)
    y = Float64.(ynodes(grid, Center()))
    z = Float64.(znodes(grid, Center()))
    T = [initial_temperature(y[j], z[k]) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
    S = [initial_salinity(y[j], z[k]) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
    noise_profile = reshape(surface_profile.(z), 1, 1, Nz)
    T .+= noise_amplitude .* randn(Xoshiro(8675309), Nx, Ny, Nz) .* noise_profile

    if ensemble_member > 0
        T .+= noise_amplitude .* randn(Xoshiro(ensemble_member), Nx, Ny, Nz) .* noise_profile
    end

    return T, S
end

#####
##### Model
#####

# The re-centered equation of state takes its reference profiles from the member's own initial state
twin_equation_of_state(FT, grid, T, S, ::Val{:teos10}) = TEOS10EquationOfState(FT)
twin_equation_of_state(FT, grid, T, S, ::Val{:recentered}) = RecenteredTEOS10EquationOfState(grid, T, S)

function twin_model(FT; ensemble_member=0, equation_of_state=:teos10, model_kwargs...)
    return with_default_float_type(FT) do
        grid = RectilinearGrid(CPU(), FT;
                               size = (Nx, Ny, Nz),
                               x = (0, Lx),
                               y = (-Ly/2, Ly/2),
                               z = MutableVerticalDiscretization((-Lz, 0)),
                               halo = (4, 4, 4),
                               topology = (Periodic, Bounded, Bounded))

        T, S = initial_tracers(grid; ensemble_member)
        eos = twin_equation_of_state(FT, grid, T, S, Val(equation_of_state))

        default_kwargs = (coriolis = BetaPlane(latitude = -45),
                          buoyancy = SeawaterBuoyancy(equation_of_state = eos),
                          tracers = (:T, :S),
                          momentum_advection = WENO(),
                          tracer_advection = WENO(),
                          free_surface = SplitExplicitFreeSurface(grid; substeps = 40),
                          closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν = 1e-4, κ = 1e-5))

        model = HydrostaticFreeSurfaceModel(grid; merge(default_kwargs, model_kwargs)...)
        set!(model; T, S)
        model
    end
end

#####
##### Diagnostics, all reduced in Float64 on the CPU
#####

cell_volumes(grid, LX, LY, LZ, V) = Float64.(Array(interior(compute!(Field(KernelFunctionOperation{LX, LY, LZ}(V, grid))))))

function twin_diagnostics(model)
    grid = model.grid
    Vᶜ = cell_volumes(grid, Center, Center, Center, Vᶜᶜᶜ)
    Vᵘ = cell_volumes(grid, Face, Center, Center, Vᶠᶜᶜ)
    Vᵛ = cell_volumes(grid, Center, Face, Center, Vᶜᶠᶜ)

    T = Float64.(Array(interior(model.tracers.T)))
    S = Float64.(Array(interior(model.tracers.S)))
    u = Float64.(Array(interior(model.velocities.u)))
    v = Float64.(Array(interior(model.velocities.v)))
    η = Float64.(Array(interior(model.free_surface.displacement)))

    level_volume = vec(sum(Vᶜ, dims=(1, 2)))

    return Dict("mean_temperature_by_level" => vec(sum(T .* Vᶜ, dims=(1, 2))) ./ level_volume,
                "mean_salinity_by_level" => vec(sum(S .* Vᶜ, dims=(1, 2))) ./ level_volume,
                "heat_content" => reference_density * heat_capacity * sum(T .* Vᶜ),
                "salt_content" => reference_density * sum(S .* Vᶜ) / 1000,
                "mean_sea_level" => mean(η),
                "kinetic_energy" => reference_density * (sum(u.^2 .* Vᵘ) + sum(v.^2 .* Vᵛ)) / 2)
end

#####
##### One member
#####

member_label(FT, ensemble_member) = ensemble_member == 0 ? lowercase(string(FT)) : @sprintf("float64_member_%d", ensemble_member)

# `StochasticRounding()` sums in the working precision (`TwoSum`); `WidenedSum` sums in Float64
const twin_rounding_treatments = (nothing = nothing,
                                  compensated = Compensated(),
                                  stochastic_rounding = StochasticRounding(),
                                  stochastic_rounding_widened_sum = StochasticRounding(UInt32(0), WidenedSum()))

function option_label(FT, equation_of_state, rounding_key, timestepper)
    parts = [lowercase(string(FT)), string(equation_of_state), string(rounding_key)]
    timestepper === :QuasiAdamsBashforth2 || push!(parts, lowercase(string(timestepper)))
    return join(parts, "_")
end

function run_twin_member(FT; ensemble_member=0, label=member_label(FT, ensemble_member), stop_time=stop_time, model_kwargs...)
    model = twin_model(FT; ensemble_member, model_kwargs...)
    simulation = Simulation(model; Δt, stop_time, verbose=false)

    records = [twin_diagnostics(model)]
    times = [time(simulation)]
    record!(sim) = (push!(records, twin_diagnostics(sim.model)); push!(times, time(sim)))
    add_callback!(simulation, record!, IterationInterval(round(Int, output_interval / Δt)))

    first_step_wall_time = @elapsed time_step!(model, Δt)
    run_wall_time = @elapsed run!(simulation)

    steps = iteration(simulation)
    diagnostics = Dict(name => [record[name] for record in records] for name in keys(first(records)))

    result = Dict("label" => label,
                  "float_type" => string(FT),
                  "ensemble_member" => ensemble_member,
                  "times" => times,
                  "diagnostics" => diagnostics,
                  "steps" => steps,
                  "first_step_wall_time_seconds" => first_step_wall_time,
                  "wall_time_seconds" => run_wall_time,
                  "wall_time_per_step_seconds" => run_wall_time / (steps - 1),
                  "model_memory_bytes" => Base.summarysize(model),
                  "peak_resident_memory_bytes" => Int(Sys.maxrss()))

    mkpath(output_directory)
    open(io -> TOML.print(io, result), joinpath(output_directory, label * ".toml"), "w")

    @printf("%s: %d steps in %.1f s (%.3f s/step), model %.1f MiB, peak RSS %.1f MiB, max|u| %.2e m/s\n",
            label, steps, run_wall_time, run_wall_time / (steps - 1), result["model_memory_bytes"] / 2^20,
            result["peak_resident_memory_bytes"] / 2^20, maximum(abs, model.velocities.u))

    return result
end

#####
##### Comparison: Float32 minus Float64 against the Float64 ensemble spread
#####

load_member(label) = TOML.parsefile(joinpath(output_directory, label * ".toml"))

# Every diagnostic is compared as its change since t = 0, so that rounding the initial state
# to Float32 does not count as error
drift(series) = [x .- first(series) for x in series]

function compare_diagnostic(test_series, control_series, ensemble_series)
    test = drift(test_series)
    control = drift(control_series)
    members = [drift(series) for series in ensemble_series]

    difference = test .- control
    spread = [std([member[n] for member in [members; [control]]]) for n in eachindex(control)]
    lower = [min.(control[n], minimum(member[n] for member in members)) for n in eachindex(control)]
    upper = [max.(control[n], maximum(member[n] for member in members)) for n in eachindex(control)]
    inside = [all(lower[n] .<= test[n] .<= upper[n]) for n in eachindex(control)]

    ratio = [maximum(abs.(difference[n]) ./ max.(spread[n], floatmin())) for n in eachindex(control)]

    # Distance from the control relative to the largest distance of a Float64 member from the control;
    # at most 1 means the test is no farther from the control than some member is
    largest_departure = [maximum(abs.(member[n] .- control[n]) for member in members) for n in eachindex(control)]
    departure_ratio = [maximum(abs.(difference[n]) ./ max.(largest_departure[n], floatmin())) for n in eachindex(control)]

    comparison = Dict("final_test_drift" => last(test),
                      "final_control_drift" => last(control),
                      "final_test_minus_control" => last(difference),
                      "final_ensemble_standard_deviation" => last(spread),
                      "final_ensemble_minimum" => last(lower),
                      "final_ensemble_maximum" => last(upper),
                      "final_ratio_to_ensemble_standard_deviation" => last(ratio),
                      "ratio_to_ensemble_standard_deviation" => ratio,
                      "final_ratio_to_largest_member_departure" => last(departure_ratio),
                      "ratio_to_largest_member_departure" => departure_ratio,
                      "inside_ensemble_envelope" => inside,
                      "fraction_of_times_inside_envelope" => mean(inside[2:end]))

    # Full time series only for scalar diagnostics, to keep the committed baseline small
    if first(control) isa Number
        merge!(comparison, Dict("test_drift" => test,
                                "control_drift" => control,
                                "test_minus_control" => difference,
                                "ensemble_standard_deviation" => spread,
                                "ensemble_minimum" => lower,
                                "ensemble_maximum" => upper))
    end

    return comparison
end

function compare_twins(; test = "float32", control = "float64",
                         ensemble = [member_label(Float64, m) for m in 1:ensemble_size])
    test_run = load_member(test)
    control_run = load_member(control)
    ensemble_runs = load_member.(ensemble)

    comparison = Dict{String, Any}()
    for name in keys(control_run["diagnostics"])
        comparison[name] = compare_diagnostic(test_run["diagnostics"][name],
                                              control_run["diagnostics"][name],
                                              [run["diagnostics"][name] for run in ensemble_runs])
    end

    performance = Dict(run["label"] => Dict(key => run[key] for key in ("wall_time_seconds", "wall_time_per_step_seconds",
                                                                        "first_step_wall_time_seconds", "model_memory_bytes",
                                                                        "peak_resident_memory_bytes", "steps"))
                       for run in [test_run; control_run; ensemble_runs])

    configuration = Dict("size" => [Nx, Ny, Nz], "extent" => [Lx, Ly, Lz], "time_step" => Δt,
                         "stop_time" => stop_time, "output_interval" => output_interval,
                         "ensemble_size" => ensemble_size, "perturbation" => "T += 0.04 K randn × exp(z / 1000 m), seed = member index",
                         "times" => control_run["times"])

    return Dict("test" => test, "control" => control, "ensemble" => ensemble,
                "configuration" => configuration, "comparison" => comparison, "performance" => performance)
end

function print_comparison(results)
    for (name, comparison) in sort(collect(results["comparison"]), by=first)
        @printf("%-26s |F32 - F64| / ensemble std = %9.2e, inside envelope %5.1f%% of times\n", name,
                comparison["final_ratio_to_ensemble_standard_deviation"],
                100 * comparison["fraction_of_times_inside_envelope"])
    end
    return nothing
end

#####
##### Command line
#####

# Stage 4 members: (float type, equation of state, rounding, time stepper)
const option_members = (A = ("Float32", "teos10", "nothing", "QuasiAdamsBashforth2"),
                        B = ("Float32", "recentered", "nothing", "QuasiAdamsBashforth2"),
                        C = ("Float32", "recentered", "compensated", "QuasiAdamsBashforth2"),
                        D = ("Float32", "recentered", "stochastic_rounding", "QuasiAdamsBashforth2"),
                        E = ("Float32", "teos10", "compensated", "QuasiAdamsBashforth2"),
                        F = ("Float64", "recentered", "compensated", "QuasiAdamsBashforth2"),
                        D_widened_sum = ("Float32", "recentered", "stochastic_rounding_widened_sum", "QuasiAdamsBashforth2"))

option_member_label((FT, equation_of_state, rounding_key, timestepper)) =
    option_label(FT == "Float32" ? Float32 : Float64, equation_of_state, rounding_key, Symbol(timestepper))

function run_option_member(FT, equation_of_state, rounding_key, timestepper=:QuasiAdamsBashforth2)
    label = option_label(FT, equation_of_state, rounding_key, timestepper)
    rounding = twin_rounding_treatments[rounding_key]
    return run_twin_member(FT; label, equation_of_state, timestepper = rounded_timestepper(timestepper, rounding))
end

# Members whose output is missing are skipped. The control and ensemble series, which every member
# shares, are kept once under "float64"
const shared_series = ("control_drift", "ensemble_standard_deviation", "ensemble_minimum", "ensemble_maximum")

function compare_options(; control = "float64", ensemble = [member_label(Float64, m) for m in 1:ensemble_size])
    results = Dict{String, Any}()
    for (name, member) in pairs(option_members)
        label = option_member_label(member)
        isfile(joinpath(output_directory, label * ".toml")) || continue
        result = compare_twins(; test = label, control, ensemble)

        results["float64"] = Dict("configuration" => result["configuration"],
                                  "performance" => filter(p -> first(p) != label, result["performance"]),
                                  "comparison" => Dict(diagnostic => Dict(key => comparison[key] for key in shared_series if haskey(comparison, key))
                                                       for (diagnostic, comparison) in result["comparison"]))

        for comparison in values(result["comparison"]), key in shared_series
            delete!(comparison, key)
        end

        delete!(result, "configuration")
        result["performance"] = result["performance"][label]
        results[string(name)] = merge(result, Dict("member" => collect(member)))
    end
    return results
end

function run_all_members()
    script = @__FILE__
    project = dirname(script)
    members = [("Float32", 0); ("Float64", 0); [("Float64", m) for m in 1:ensemble_size]]
    for (FT, member) in members
        run(`$(Base.julia_cmd()) --project=$project $script member $FT $member`)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) == 3 && ARGS[1] == "member"
        FT = ARGS[2] == "Float32" ? Float32 : Float64
        run_twin_member(FT; ensemble_member = parse(Int, ARGS[3]))
    elseif length(ARGS) in (4, 5) && ARGS[1] == "option"
        FT = ARGS[2] == "Float32" ? Float32 : Float64
        timestepper = length(ARGS) == 5 ? Symbol(ARGS[5]) : :QuasiAdamsBashforth2
        run_option_member(FT, Symbol(ARGS[3]), Symbol(ARGS[4]), timestepper)
    elseif ARGS == ["options"]
        results = compare_options()
        for (name, result) in sort(collect(results), by=first)
            name == "float64" && continue
            println(name, ": ", result["test"])
            print_comparison(result)
        end
        write_baseline("twin_experiment_options", results)
    else
        isempty(ARGS) && run_all_members()
        results = compare_twins()
        print_comparison(results)
        write_baseline("twin_experiment", results)
    end
end
