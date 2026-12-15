# A uniform tracer under a constant forcing equivalent to 0.04 K/century (and 0.1 K/century),
# stepped with Δt = 1 hour for one century, in Float32 and Float64, for each round-off treatment
# of the tracer updates. The Float64 reference always uses `rounding = nothing`.
#
# Run with
#
#     julia --project=validation/single_precision validation/single_precision/slow_trend.jl

using Oceananigans
using Oceananigans.Units
using Printf
using TOML

include("single_precision_utils.jl")

const century = 100 * 365.25days
const Δt = 1hour
const total_steps = round(Int, century / Δt)

function slow_trend_model(FT; initial_temperature, trend, timestepper, implicit_diffusion, rounding=nothing)
    timestepper = rounded_timestepper(timestepper, rounding)
    grid = RectilinearGrid(CPU(), FT; size=4, z=(-4000, 0), topology=(Flat, Flat, Bounded))
    rate = convert(FT, trend / century)
    temperature_forcing = Forcing((i, j, k, grid, clock, fields, rate) -> rate, discrete_form=true, parameters=rate)
    closure = implicit_diffusion ? VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), FT; κ=1e-5) : nothing
    model = HydrostaticFreeSurfaceModel(grid; closure, timestepper, tracers=:T, buoyancy=nothing,
                                        forcing=(; T=temperature_forcing))
    set!(model, T=initial_temperature)
    return model
end

function run_slow_trend(FT; kwargs...)
    model = slow_trend_model(FT; kwargs...)
    initial = Float64.(interior(model.tracers.T))
    wall_time = @elapsed for step in 1:total_steps
        time_step!(model, Δt)
    end
    change = Float64.(interior(model.tracers.T)) .- initial
    return Dict("mean_change_per_century" => sum(change) / length(change),
                "minimum_change_per_century" => minimum(change),
                "maximum_change_per_century" => maximum(change),
                "wall_time_seconds" => wall_time)
end

cases = [(trend = 0.04, initial_temperature = 1.5, timestepper = :QuasiAdamsBashforth2, implicit_diffusion = false),
         (trend = 0.1,  initial_temperature = 1.5, timestepper = :QuasiAdamsBashforth2, implicit_diffusion = false),
         (trend = 0.04, initial_temperature = 1.5, timestepper = :SplitRungeKutta3,     implicit_diffusion = false),
         (trend = 0.1,  initial_temperature = 1.5, timestepper = :SplitRungeKutta3,     implicit_diffusion = false),
         (trend = 0.04, initial_temperature = 1.5, timestepper = :QuasiAdamsBashforth2, implicit_diffusion = true),
         (trend = 0.1,  initial_temperature = 1.5, timestepper = :QuasiAdamsBashforth2, implicit_diffusion = true),
         (trend = 0.04, initial_temperature = 1.5, timestepper = :SplitRungeKutta3,     implicit_diffusion = true),
         (trend = 0.04, initial_temperature = 3.5, timestepper = :QuasiAdamsBashforth2, implicit_diffusion = false),
         (trend = 0.1,  initial_temperature = 3.5, timestepper = :QuasiAdamsBashforth2, implicit_diffusion = false)]

results = Dict{String, Any}("time_step" => Δt, "total_steps" => total_steps)

for case in cases
    name = @sprintf("trend_%.2f_T%.1f_%s%s", case.trend, case.initial_temperature, case.timestepper,
                    case.implicit_diffusion ? "_implicit_diffusion" : "")
    float64 = run_slow_trend(Float64; case...)
    results[name] = Dict{String, Any}("trend_per_century" => case.trend,
                                      "initial_temperature" => case.initial_temperature,
                                      "timestepper" => string(case.timestepper),
                                      "implicit_diffusion" => case.implicit_diffusion,
                                      "Float64" => float64)

    for (treatment, rounding) in pairs(rounding_treatments)
        float32 = run_slow_trend(Float32; case..., rounding)
        results[name]["Float32_" * string(treatment)] = float32

        @printf("%s, %s: Float32 %.5f K/century, Float64 %.6f K/century\n", name, treatment,
                float32["mean_change_per_century"], float64["mean_change_per_century"])
    end
end

write_baseline("slow_trend", results)
