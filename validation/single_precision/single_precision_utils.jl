using TOML

using Oceananigans.RoundingTreatments: Compensated, RoundToNearest, StochasticRounding, TwoSum, WidenedSum
using Oceananigans.TimeSteppers: QuasiAdamsBashforth2TimeStepper, SplitRungeKuttaTimeStepper

rms(x) = sqrt(sum(abs2, x) / length(x))

# Closures, buoyancy and Coriolis store parameters in `Oceananigans.defaults.FloatType`, not the grid's float type
function with_default_float_type(build, FT)
    previous_float_type = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT
    try
        return build()
    finally
        Oceananigans.defaults.FloatType = previous_float_type
    end
end

# `rounding = nothing` keeps the time stepper named by the symbol
rounded_timestepper(name, ::Nothing) = name
rounded_timestepper(name, rounding) = name === :QuasiAdamsBashforth2 ? QuasiAdamsBashforth2TimeStepper(; rounding) :
                                                                       SplitRungeKuttaTimeStepper(; rounding)

# TwoSum computes entirely in the working precision, as on single-precision hardware
const rounding_treatments = (nothing = nothing,
                             round_to_nearest = RoundToNearest(),
                             compensated = Compensated(),
                             stochastic_rounding_two_sum = StochasticRounding(UInt32(1), TwoSum()),
                             stochastic_rounding_widened_sum = StochasticRounding(UInt32(1), WidenedSum()))

const baselines_directory = joinpath(@__DIR__, "baselines")

function write_baseline(name, results)
    mkpath(baselines_directory)
    filepath = joinpath(baselines_directory, name * ".toml")
    open(io -> TOML.print(io, results; sorted=true), filepath, "w")
    @info "Wrote $filepath"
    return filepath
end
