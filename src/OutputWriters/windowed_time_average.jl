using Dates: Period, Second, value, AbstractDateTime
using KernelAbstractions: @index, @kernel, get_backend

using Oceananigans: Oceananigans, prognostic_state, restore_prognostic_state!
using Oceananigans.Diagnostics: AbstractDiagnostic
using Oceananigans.Fields: Fields, set!, indices, location
using Oceananigans.Grids: Grids, grid
using Oceananigans.OutputWriters: fetch_output
using Oceananigans.TimeSteppers: Clock
using Oceananigans.Utils: Utils, AbstractSchedule, prettytime, period_type, time_type,
                          TimeInterval, initialize_actuations!

"""
    mutable struct AveragedTimeInterval <: AbstractSchedule

Container for parameters that configure and handle time-averaged output.
"""
mutable struct AveragedTimeInterval{I, T} <: AbstractSchedule
    interval :: I
    window :: I
    stride :: Int
    first_actuation_time :: T
    actuations :: Int
    collecting :: Bool
end

"""
$(SIGNATURES)

Returns a `schedule` that specifies periodic time-averaging of output.
The time `window` specifies the extent of the time-average, which
reoccurs every `interval`.

`output` is computed and accumulated into the average every `stride` iterations
during the averaging window. For example, `stride=1` computes output every iteration,
whereas `stride=2` computes output every other iteration. Time-averages with
longer `stride`s are faster to compute, but less accurate.

The time-average of ``a`` is a right Riemann sum corresponding to

```math
⟨a⟩ = T⁻¹ \\int_{tᵢ-T}^{tᵢ} a \\mathrm{d} t \\, ,
```

where ``⟨a⟩`` is the time-average of ``a``, ``T`` is the time-window for averaging,
and the ``tᵢ`` are discrete times separated by the time `interval`. The ``tᵢ`` specify
both the end of the averaging window and the time at which output is written.

Example
=======

```jldoctest averaged_time_interval
using Oceananigans.OutputWriters: AveragedTimeInterval
using Oceananigans.Units: days

schedule = AveragedTimeInterval(4days, window=2days)

# output
AveragedTimeInterval(window=2 days, stride=1, interval=4 days)
```

An `AveragedTimeInterval` schedule directs an output writer
to time-average its outputs before writing them to disk:

```jldoctest averaged_time_interval
using Oceananigans
using Oceananigans.Units

grid = RectilinearGrid(size=(1, 1, 1), extent=(1, 1, 1))

model = NonhydrostaticModel(grid)

simulation = Simulation(model, Δt=10minutes, stop_time=30days)

simulation.output_writers[:velocities] = JLD2Writer(model, model.velocities,
                                                    filename= "averaged_velocity_data.jld2",
                                                    schedule = AveragedTimeInterval(4days, window=2days, stride=2))

# output

JLD2Writer scheduled on TimeInterval(4 days):
├── filepath: averaged_velocity_data.jld2
├── 3 outputs: (u, v, w) averaged on AveragedTimeInterval(window=2 days, stride=2, interval=4 days)
├── array_type: Array{Float32}
├── including: [:coriolis, :buoyancy, :closure]
├── file_splitting: NoFileSplitting
└── file size: 0 bytes (file not yet created)
```
"""
function AveragedTimeInterval(interval; window=interval, stride=1)
    window > interval && throw(ArgumentError("Averaging window $window is greater than the output interval $interval."))
    IT = period_type(interval)
    interval = convert(IT, interval)
    window = convert(IT, window)
    TT = time_type(interval)
    first_actuation_time = zero(TT)
    return AveragedTimeInterval{IT, TT}(interval, window, stride, first_actuation_time, 0, false)
end

function next_actuation_time(sch::AveragedTimeInterval)
    t₀ = sch.first_actuation_time
    N = sch.actuations
    interval = sch.interval
    return t₀ + (N + 1) * interval
    # the next actuation time is the end of the time averaging window
end

# Schedule actuation
function (sch::AveragedTimeInterval)(model)
    scheduled = sch.collecting || model.clock.time > next_actuation_time(sch) - sch.window
    return scheduled
end

Oceananigans.initialize!(sch::AveragedTimeInterval, model) = initialize_actuations!(sch, model.clock.time)

function Utils.initialize_actuations!(schedule::AveragedTimeInterval, first_actuation_time)
    if schedule.first_actuation_time isa Number && first_actuation_time isa AbstractDateTime
        T = typeof(schedule.first_actuation_time)
        msg = "Cannot use $T AveragedTimeInterval times with DateTime clock. Use a Dates.Period instead."
        throw(ArgumentError(msg))
    end

    schedule.first_actuation_time = first_actuation_time
    schedule.actuations = 0

    return true
end

outside_window(sch::AveragedTimeInterval, clock) = clock.time <= next_actuation_time(sch) - sch.window
initialize_schedule!(sch::AveragedTimeInterval, clock) = nothing

# Accumulated clock time from repeated Δt additions may fall just short of target times
# due to floating point arithmetic. For example, 10 iterations of Δt=0.1 yields
# clock.time = 0.9999999999999999 rather than 1.0, causing (0.999... >= 1.0) = false.
# Using eps(t★) as tolerance ensures times within one floating point increment are accepted.
function end_of_window(sch::AveragedTimeInterval, clock)
    t★ = next_actuation_time(sch)
    return clock.time >= t★ - eps(t★)
end

Utils.TimeInterval(sch::AveragedTimeInterval) = TimeInterval(sch.interval)
Base.copy(sch::AveragedTimeInterval) = AveragedTimeInterval(sch.interval, window=sch.window, stride=sch.stride)

#####
##### Checkpointing
#####

function Oceananigans.prognostic_state(schedule::AveragedTimeInterval)
    return (interval = schedule.interval,
            window = schedule.window,
            first_actuation_time = schedule.first_actuation_time,
            actuations = schedule.actuations,
            collecting = schedule.collecting)
end

function Oceananigans.restore_prognostic_state!(restored::AveragedTimeInterval, from)
    same_cadence = !hasproperty(from, :interval) ||
                   (restored.interval == from.interval && restored.window == from.window)

    if same_cadence
        restored.first_actuation_time = from.first_actuation_time
        restored.actuations = from.actuations
    end

    restored.collecting = from.collecting
    return restored
end

Oceananigans.restore_prognostic_state!(::AveragedTimeInterval, ::Nothing) = nothing

#####
##### WindowedTimeAverage
#####

mutable struct WindowedTimeAverage{OP, R, T, S} <: AbstractDiagnostic
                      result :: R
                    residual :: R
                     operand :: OP
           window_start_time :: T
      window_start_iteration :: Int
    previous_collection_time :: T
              collected_time :: Float64
                    schedule :: S
               fetch_operand :: Bool
end

const IntervalWindowedTimeAverage = WindowedTimeAverage{<:Any, <:Any, <:Any, <:AveragedTimeInterval}
const SpecifiedWindowedTimeAverage = WindowedTimeAverage{<:Any, <:Any, <:Any, <:AveragedSpecifiedTimes}

stride(wta::IntervalWindowedTimeAverage) = wta.schedule.stride
stride(wta::SpecifiedWindowedTimeAverage) = wta.schedule.stride

"""
$(SIGNATURES)

Returns an object for computing running averages of `operand` over `schedule.window` and
recurring on `schedule.interval`, where `schedule` is an `AveragedTimeInterval` or `AveragedSpecifiedTimes`.
During the collection period, averages are computed every `schedule.stride` iteration.

`operand` may be a `Oceananigans.Field` or a function that returns an array or scalar.

Calling `wta(model)` for `wta::WindowedTimeAverage` object returns `wta.result`.

During a window `wta.result` holds the time integral of `operand` over the window so far, and `wta.residual`
the round-off that the sums into it have lost. At the end of the window the integral plus its residual is divided
by `wta.collected_time`, the time integrated over, which leaves the average in `wta.result`.
"""
function WindowedTimeAverage(operand, model=nothing; schedule, fetch_operand=true)

    if fetch_operand
        output = fetch_output(operand, model)
        result = similar(output)
        set_average!(result, output)
    else
        result = similar(operand)
        result .= operand
    end

    residual = similar(result)
    set_average!(residual, 0)

    time = isnothing(model) ? get_default_time(schedule) : model.clock.time

    return WindowedTimeAverage(result, residual, operand, time, 0, time, zero(Float64), schedule, fetch_operand)
end

# Helper functions to get default time based on schedule type
get_default_time(schedule::AveragedTimeInterval) = zero(typeof(schedule.interval))
get_default_time(schedule::AveragedSpecifiedTimes) = zero(eltype(schedule.specified_times.times))

# Time-averaging doesn't change spatial location or grid
Grids.grid(wta::WindowedTimeAverage) = grid(wta.operand)
Fields.location(wta::WindowedTimeAverage) = location(wta.operand)
Fields.indices(wta::WindowedTimeAverage) = indices(wta.operand)
Fields.set!(u::Field, wta::WindowedTimeAverage) = set!(u, wta.result)
Base.parent(wta::WindowedTimeAverage) = parent(wta.result)

# This is called when output is requested.
function (wta::WindowedTimeAverage)(model)

    # For the paranoid
    wta.schedule.collecting &&
        model.clock.iteration > 0 &&
        @warn "Returning a WindowedTimeAverage before the collection period is complete."

    stride(wta) > 1 && @warn "WindowedTimeAverage can be erroneous when stride > 1 and either the timestep is variable or there are floating point rounding errors in times, both of which result in a decoupling of the model clock times (used in the OutputWriters) and iteration numbers (used for stride)."

    return wta.result
end

function accumulate_result!(wta, model)
    integrand = wta.fetch_operand ? fetch_output(wta.operand, model) : wta.operand
    return accumulate_result!(wta, model.clock, integrand)
end

period_to_number(p::Period) = value(p)
period_to_number(n::Number) = n

function accumulate_result!(wta, clock::Clock, integrand=wta.operand)
    # Time increment, as the kernel multiplies by it:
    Δt = convert(eltype(wta.result), period_to_number(clock.time - wta.previous_collection_time))

    # Accumulate right Riemann sum
    accumulate_integral!(wta.result, wta.residual, integrand, Δt)
    wta.collected_time += Δt

    # Save time of integrand collection
    wta.previous_collection_time = clock.time

    return nothing
end

# Divide the integral by the time integrated over. The device holds that time as two numbers of its float type.
function finish_average!(wta)
    FT = eltype(wta.result)
    T = convert(FT, wta.collected_time)
    δT = convert(FT, wta.collected_time - T)
    average_integral!(wta.result, wta.residual, T, δT)
    wta.collected_time = 0
    return nothing
end

set_average!(result, value) = result .= value

function accumulate_integral!(integral, residual, integrand, Δt)
    integral = parent(integral)
    kernel! = _accumulate_integral!(get_backend(integral))
    kernel!(integral, parent(residual), parent(integrand), Δt; ndrange=length(integral))
    return nothing
end

function average_integral!(integral, residual, T, δT)
    integral = parent(integral)
    kernel! = _average_integral!(get_backend(integral))
    kernel!(integral, parent(residual), T, δT; ndrange=length(integral))
    return nothing
end

# A compensated sum: the residual collects the round-off of the product (through `fma`) and of the sum
# (through the error-free two-sum of Knuth, which holds whichever of the integral and the increment is larger)
@kernel function _accumulate_integral!(integral, residual, integrand, Δt)
    n = @index(Global, Linear)
    @inbounds begin
        increment = integrand[n] * Δt
        total = integral[n] + increment
        added = total - integral[n]
        sum_error = (integral[n] - (total - added)) + (increment - added)
        residual[n] += fma(integrand[n], Δt, -increment) + sum_error
        integral[n] = total
    end
end

@kernel function _average_integral!(integral, residual, T, δT)
    n = @index(Global, Linear)
    @inbounds begin
        average = integral[n] / T
        remainder = fma(-average, T, integral[n]) + (residual[n] - average * δT)
        integral[n] = average + remainder / T
        residual[n] = 0
    end
end

function advance_time_average!(wta::WindowedTimeAverage, model)

    unscheduled = model.clock.iteration == 0 || outside_window(wta.schedule, model.clock)
    if !(unscheduled)
        if !(wta.schedule.collecting)
            # Zero out result to begin new accumulation window
            set_average!(wta.result, 0)

            # Begin collecting window-averaged increments
            wta.schedule.collecting = true

            wta.window_start_time = next_actuation_time(wta.schedule) - wta.schedule.window
            wta.previous_collection_time = wta.window_start_time
            wta.window_start_iteration = model.clock.iteration - 1
        end

        if end_of_window(wta.schedule, model.clock)
            accumulate_result!(wta, model)
            finish_average!(wta)
            # Save averaging start time and the initial data collection time
            wta.schedule.collecting = false
            wta.schedule.actuations += 1

        elseif mod(model.clock.iteration - wta.window_start_iteration, stride(wta)) == 0
            accumulate_result!(wta, model)
        else
            # Off stride, so do nothing.
        end

    end
    return nothing
end

function advance_time_average!(wta::SpecifiedWindowedTimeAverage, model)

    unscheduled = model.clock.iteration == 0 || outside_window(wta.schedule, model.clock)
    if !(unscheduled)
        if !(wta.schedule.collecting)
            # Zero out result to begin new accumulation window
            set_average!(wta.result, 0)

            # Begin collecting window-averaged increments
            wta.schedule.collecting = true

            wta.window_start_time = next_actuation_time(wta.schedule) - get_next_window(wta.schedule)
            wta.previous_collection_time = wta.window_start_time
            wta.window_start_iteration = model.clock.iteration - 1
        end

        if end_of_window(wta.schedule, model.clock)
            accumulate_result!(wta, model)
            finish_average!(wta)
            # Save averaging start time and the initial data collection time
            wta.schedule.collecting = false
            wta.schedule.specified_times.previous_actuation += 1

        elseif mod(model.clock.iteration - wta.window_start_iteration, stride(wta)) == 0
            accumulate_result!(wta, model)
        else
            # Off stride, so do nothing.
        end

    end
    return nothing
end


# So it can be used as a Diagnostic
Oceananigans.run_diagnostic!(wta::WindowedTimeAverage, model) = advance_time_average!(wta, model)

function Oceananigans.prognostic_state(wta::WindowedTimeAverage)
    return (result = prognostic_state(wta.result),
            residual = prognostic_state(wta.residual),
            collected_time = wta.collected_time,
            window_start_time = wta.window_start_time,
            window_start_iteration = wta.window_start_iteration,
            previous_collection_time = wta.previous_collection_time,
            schedule = prognostic_state(wta.schedule))
end

function Oceananigans.restore_prognostic_state!(restored::WindowedTimeAverage, from)
    restore_prognostic_state!(restored.result, from.result)

    if hasproperty(from, :residual)
        restore_prognostic_state!(restored.residual, from.residual)
        restored.collected_time = from.collected_time
    elseif from.schedule.collecting # a running mean from before the average was accumulated as an integral
        T = convert(eltype(restored.result), period_to_number(from.previous_collection_time - from.window_start_time))
        restored.collected_time = T
        restored.result .*= T
    end

    restored.window_start_time = from.window_start_time
    restored.window_start_iteration = from.window_start_iteration
    restored.previous_collection_time = from.previous_collection_time

    same_cadence = !hasproperty(from.schedule, :interval) ||
                   (restored.schedule.interval == from.schedule.interval &&
                    restored.schedule.window == from.schedule.window)

    restore_prognostic_state!(restored.schedule, from.schedule)

    if !same_cadence
        window_start_time = from.schedule.collecting ? from.window_start_time : from.previous_collection_time
        restored.schedule.first_actuation_time = window_start_time + restored.schedule.window - restored.schedule.interval
        restored.schedule.actuations = 0
    end

    return restored
end

Oceananigans.restore_prognostic_state!(::WindowedTimeAverage, ::Nothing) = nothing

Base.show(io::IO, schedule::AveragedTimeInterval) = print(io, summary(schedule))

Base.summary(schedule::AveragedTimeInterval) = string("AveragedTimeInterval(",
                                                      "window=", prettytime(schedule.window), ", ",
                                                      "stride=", schedule.stride, ", ",
                                                      "interval=", prettytime(schedule.interval),  ")")

show_averaging_schedule(schedule) = ""
show_averaging_schedule(schedule::AveragedTimeInterval) = string(" averaged on ", summary(schedule))

output_averaging_schedule(output::WindowedTimeAverage) = output.schedule

#####
##### Utils for OutputWriters
#####

time_average_outputs(schedule, outputs, model) = schedule, outputs # fallback

const AveragedTimeSchedule = Union{AveragedTimeInterval, AveragedSpecifiedTimes}

"""
$(TYPEDSIGNATURES)

Wrap each `output` in a `WindowedTimeAverage` on the time-averaged `schedule` and with `field_slicer`.

Returns the `TimeInterval` associated with `schedule` and a `NamedTuple` or `OrderedDict` of the wrapped
outputs, in the order of `outputs`.
"""
function time_average_outputs(schedule::AveragedTimeSchedule, outputs::AbstractDict, model)
    averaged_outputs = OrderedDict(name => WindowedTimeAverage(output, model; schedule=copy(schedule))
                                   for (name, output) in outputs)

    return TimeInterval(schedule), averaged_outputs
end

function time_average_outputs(schedule::AveragedTimeSchedule, outputs::NamedTuple, model)
    averaged_outputs = NamedTuple(name => WindowedTimeAverage(outputs[name], model; schedule=copy(schedule))
                                  for name in keys(outputs))

    return TimeInterval(schedule), averaged_outputs
end
