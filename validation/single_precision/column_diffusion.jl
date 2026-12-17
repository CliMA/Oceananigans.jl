# Single-column vertically implicit diffusion of a weak cosine mode, Float32 versus Float64.
#
# 20 levels of 200 m, κ = 1e-5 m² s⁻¹, Δt = 3600 s (κΔt/Δz² = 9e-7), no fluxes, 200 000 steps,
# T = 1.5 + 0.05 cos(6π(k - ½)/20). Records the rms Float32 error against Float64 relative to the
# true change, and the drift of the column mean (which is conserved exactly by the continuous problem),
# for each round-off treatment of the tracer updates. The Float64 reference always uses `rounding = nothing`.
#
# Run with
#
#     julia --project=validation/single_precision validation/single_precision/column_diffusion.jl

using Oceananigans
using Oceananigans.Units
using Printf
using Statistics
using TOML

include("single_precision_utils.jl")

const Nz = 20
const Δz = 200
const κ = 1e-5
const Δt = 3600
const total_steps = 200_000
const record_interval = 20_000

initial_temperature(k) = 1.5 + 0.05 * cos(6π * (k - 1/2) / Nz)

function column_model(FT; timestepper, parameter_float_type, rounding=nothing)
    timestepper = rounded_timestepper(timestepper, rounding)
    grid = RectilinearGrid(CPU(), FT; size=Nz, z=(-Nz * Δz, 0), topology=(Flat, Flat, Bounded))
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), parameter_float_type(FT); κ)
    model = HydrostaticFreeSurfaceModel(grid; closure, timestepper, tracers=:T, buoyancy=nothing)
    set!(model, T = reshape(initial_temperature.(1:Nz), 1, 1, Nz))
    return model
end

column_temperature(model) = Float64.(vec(interior(model.tracers.T)))

function run_column(FT; kwargs...)
    model = column_model(FT; kwargs...)
    history = [column_temperature(model)]
    wall_time = @elapsed for step in 1:total_steps
        time_step!(model, Δt)
        step % record_interval == 0 && push!(history, column_temperature(model))
    end
    return history, wall_time
end

# Backward-Euler decay of the discrete Neumann eigenmode cos(nπ(k - ½)/Nz), here n = 6
function discrete_exact_temperature(steps)
    decay_rate = 4κ / Δz^2 * sin(6π / (2Nz))^2
    amplitude = 0.05 / (1 + Δt * decay_rate)^steps
    return [1.5 + amplitude * cos(6π * (k - 1/2) / Nz) for k in 1:Nz]
end

function column_diffusion_baseline(timestepper; parameter_float_type, rounding=nothing)
    float32_history, float32_wall_time = run_column(Float32; timestepper, parameter_float_type, rounding)
    float64_history, float64_wall_time = run_column(Float64; timestepper, parameter_float_type)

    steps = collect(0:record_interval:total_steps)
    true_change = [rms(T .- float64_history[1]) for T in float64_history]
    float32_error = [rms(T₃₂ .- T₆₄) for (T₃₂, T₆₄) in zip(float32_history, float64_history)]
    float32_mean_drift = [mean(T) - mean(float32_history[1]) for T in float32_history]
    float64_mean_drift = [mean(T) - mean(float64_history[1]) for T in float64_history]
    float64_error_against_exact = rms(float64_history[end] .- discrete_exact_temperature(total_steps))

    results = Dict("timestepper" => string(timestepper),
                   "rounding" => string(rounding),
                   "closure_float_type_for_float32_run" => string(parameter_float_type(Float32)),
                   "steps" => steps,
                   "rms_true_change" => true_change,
                   "rms_float32_error" => float32_error,
                   "float32_error_over_true_change" => float32_error[end] / true_change[end],
                   "float32_column_mean_drift" => float32_mean_drift,
                   "float64_column_mean_drift" => float64_mean_drift,
                   "float64_rms_error_against_discrete_exact" => float64_error_against_exact,
                   "float32_final_temperature" => float32_history[end],
                   "float64_final_temperature" => float64_history[end],
                   "float32_wall_time_seconds" => float32_wall_time,
                   "float64_wall_time_seconds" => float64_wall_time)

    @printf("%s, %s, κ::%s: rms true change %.3e K, Float32 rms error %.3e K (%.2f× true change), Float32 mean drift %.3e K, Float64 mean drift %.1e K\n",
            timestepper, rounding, parameter_float_type(Float32), true_change[end], float32_error[end], float32_error[end] / true_change[end],
            float32_mean_drift[end], float64_mean_drift[end])

    return results
end

parameters = Dict("levels" => Nz, "vertical_spacing" => Δz, "diffusivity" => κ, "time_step" => Δt,
                  "total_steps" => total_steps, "nondimensional_diffusion_number" => κ * Δt / Δz^2)

results = Dict{String, Any}("parameters" => parameters)

# A Float64 κ (the default when only the grid is Float32) forms the tridiagonal coefficients and the solve in Float64
model_float_type(FT) = FT
float64_parameters(FT) = Float64

for timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3)
    results[string(timestepper, "_float64_closure")] = column_diffusion_baseline(timestepper; parameter_float_type=float64_parameters)

    for (name, rounding) in pairs(rounding_treatments)
        results[string(timestepper, "_", name)] = column_diffusion_baseline(timestepper; parameter_float_type=model_float_type, rounding)
    end
end

write_baseline("column_diffusion", results)
