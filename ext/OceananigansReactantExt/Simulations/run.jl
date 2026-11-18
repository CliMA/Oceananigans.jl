#####
##### Running a ReactantSimulation: the compiled counterpart of src/Simulations/run.jl
#####
##### Same division of labour as the eager code, so that `@compile run!(sim)` is one program:
#####
#####   initialize!(sim)          iteration 0: initialize the model, refresh its state, initialize
#####                             and fire the callbacks
#####   time_step!(sim)           one step: the model step with its callsite callbacks, then the
#####                             TimeStepCallsite callbacks whose schedule says so
#####   time_step_for!(sim, N)    N steps in one traced loop
#####   run!(sim)                 initialize!, the whole steps, the remainder step if stop_time is
#####                             not a whole number of steps away, then finalize! every callback
#####
##### Not yet available inside a program: writers, diagnostics, stop criteria on the state,
##### wall time.
#####

# The callbacks at a callsite, as a Tuple so the loop over them unrolls at trace time and each
# callback keeps its own concrete type.  StoppingCriterion callbacks are excluded: their
# predicates are lifted into the @trace while condition by stopping_criterion_predicate(),
# and their callable uses a plain `if` that cannot accept a TracedRNumber{Bool}.
callbacks_at(sim, Callsite) = Tuple(cb for cb in values(sim.callbacks)
                                    if cb.callsite isa Callsite && !(cb.func isa StoppingCriterion))

# Invoke a callback from inside a traced `if` through this plain function, never as `callback(sim)`
# directly. `@trace if` collects the variables its branch captures with ExpressionExplorer, which
# files a symbol in call position under `funccalls`, not `references`. A `Callback` invoked as a
# functor is therefore not captured as a branch input: the branch closes over the enclosing
# object, and a mutation of its parameters inside the branch escapes the region (silently lost,
# or "operand does not dominate this use"). In argument position it is captured and written back.
invoke_callback(callback, sim) = callback(sim)

#####
##### Schedules: what can fire inside a program
#####

"""
    add_callback!(sim::ReactantSimulation, callback::Callback; name = GenericName())

Add `callback` to `sim.callbacks`, with its schedule converted to one a program can evaluate.

A schedule fires inside the compiled loop as a traced predicate on the clock, so it must be
evaluable there. `IterationInterval` is as it stands. `TimeInterval` mutates a host-side
actuation counter when it fires, so it is converted here to the `IterationInterval` it equals
under a fixed `Δt`, counted from the simulation's current iteration; an interval that is not a
whole number of steps is an error, since a schedule has no remainder step to take.
`SpecifiedTimes` remembers which time comes next in a host `Int`, so it is rebuilt with its times
on the device, where its call needs no memory: with a fixed step, "the first step at or after
`t`" is the step whose `(time − Δt, time]` contains `t` (see [`DeviceSpecifiedTimes`](@ref)).
Other schedules are refused. The `add_callback!(sim, func, schedule; kw...)` form routes through
here.

The callback's function is checked too. Of the functions Oceananigans itself puts in callbacks,
four cannot run inside a program and are refused here with the reason, rather than failing inside
`@compile`: a `TimeStepWizard` changes `Δt`, which a program fixes and uses as its loop bound; a
`NaNChecker` raises a data-dependent error; the eager stop criteria (`stop_iteration_exceeded`,
`stop_time_exceeded`, `wall_time_limit_exceeded`) compare the traced clock on the host to set
`sim.running`, which the loop bound has replaced; a `TimeDerivative` branches on the traced clock
and stores it. Neither check sees a callback assigned into `sim.callbacks` directly, as
`conjure_time_step_wizard!` does.
"""
function Oceananigans.Simulations.add_callback!(sim::ReactantSimulation, callback::Callback; name = GenericName())
    check_traceable(callback.func)
    schedule = traced_schedule(callback.schedule, sim)
    callback = Callback(callback.func, schedule, callback.callsite, callback.parameters)
    return invoke(add_callback!, Tuple{Any, Callback}, sim, callback; name)
end

traced_schedule(schedule::IterationInterval, sim) = schedule

function traced_schedule(schedule::TimeInterval, sim)
    interval = schedule.interval
    m = whole_steps(interval, sim.Δt)
    isnothing(m) && throw(ArgumentError(
        "TimeInterval($interval) is not a whole number of steps of Δt = $(sim.Δt): a compiled run " *
        "cannot align its step to a schedule. Choose an interval that Δt divides, or an IterationInterval."))
    return IterationInterval(m; offset = iteration(sim))
end

"""
    DeviceSpecifiedTimes

A `SpecifiedTimes` whose times live on the device: what `traced_schedule` makes of an eager one,
before and during tracing. The eager schedule remembers which of its times comes next in
`previous_actuation` and advances it inside an `if`, neither of which can live inside a program.
Inside one the step is fixed, so no memory is needed: time `t` fires on exactly the step whose
interval `(time − last_Δt, time]` contains it, which is the eager "first step at or after `t`".
The call below is one comparison of the traced clock against the times, reduced with `|`, and
returns the traced `Bool` that `time_step!`'s traced `if` consumes. Keeping the times on the
device rather than in the program lets a run with different times reuse the compiled program.
"""
const DeviceSpecifiedTimes = SpecifiedTimes{<:Any, <:Union{AnyConcreteReactantArray, Reactant.AnyTracedRArray}}

function traced_schedule(schedule::SpecifiedTimes, sim)
    eltype(schedule.times) <: Number || throw(ArgumentError(
        "SpecifiedTimes with $(eltype(schedule.times)) times cannot fire inside a compiled run: the clock " *
        "is a number there. Give the times in simulation seconds."))
    FT = eltype(schedule.times)
    times = Reactant.to_rarray(copy(schedule.times))
    return SpecifiedTimes{FT, typeof(times)}(times, schedule.previous_actuation)   # FT is the times' float type, not the device array's traced eltype
end

function (schedule::DeviceSpecifiedTimes)(model)
    times = schedule.times
    t = model.clock.time
    t₋ = t - model.clock.last_Δt                           # the step just taken is (t₋, t]
    in_step = (times .> t₋) .& (times .<= t)
    return any(in_step)   # a `|` over the times, as a traced Bool
end

traced_schedule(schedule, sim) = throw(ArgumentError(
    "$(typeof(schedule)) cannot fire inside a compiled run: a schedule there must be evaluable on the " *
    "traced clock. Use IterationInterval, a TimeInterval that Δt divides, or SpecifiedTimes."))

# Callback functions that cannot run inside a program. Anything else is admitted on trust: the
# rule it must follow (device work only) is in the `time_step!` docstring.
check_traceable(func) = nothing

check_traceable(::TimeStepWizard) = throw(ArgumentError(
    "A TimeStepWizard cannot fire inside a compiled run: Δt is fixed for the program and bounds its " *
    "loop. Adapt Δt between programs, by constructing a Simulation with the new Δt."))

check_traceable(::NaNChecker) = throw(ArgumentError(
    "A NaNChecker cannot fire inside a compiled run: its data-dependent error cannot exist inside a " *
    "program. Check the fields for NaNs on the host after the compiled call returns."))

check_traceable(func::Union{typeof(stop_iteration_exceeded), typeof(stop_time_exceeded), typeof(wall_time_limit_exceeded)}) = throw(ArgumentError(
    "$func cannot fire inside a compiled run: it compares the traced clock on the host to stop the " *
    "eager loop, and a compiled run is bounded by stop_iteration or stop_time at construction instead."))

check_traceable(::TimeDerivative) = throw(ArgumentError(
    "A TimeDerivative cannot be updated inside a compiled run: it branches on the traced clock and stores " *
    "it as a plain number. Difference the field between programs, or accumulate it in a callback of your own."))

#####
##### Stepping
#####

"""
    initialize!(sim::ReactantSimulation)

Iteration 0, as the eager `initialize!(sim)` does it: `initialize!(model)`, `update_state!` with
the model-callsite callbacks, `initialize!(callback, sim)` on every callback, then every
`TimeStepCallsite` callback once, unconditionally.

`initialize!(callback, sim)` forwards to `initialize!(callback.func, sim)`, a no-op unless the
callback's function type specializes it. It runs here outside the traced loop, on the initial
state, so it may read or write device arrays freely; its counterpart at the end of the run is
`finalize!`, see [`run!`](@ref).
"""
function Oceananigans.initialize!(sim::ReactantSimulation)
    model = sim.model
    initialize!(model)
    initialize_boundary_conditions!(model)
    update_state!(model, callbacks_at(sim, ModelCallsite))
    foreach(callback -> initialize!(callback, sim), values(sim.callbacks))
    foreach(callback -> callback(sim), callbacks_at(sim, TimeStepCallsite))
    sim.initialized = true
    return nothing
end

# The step of a Reactant model, with the Euler switch only the Adams-Bashforth stepper has.
# Eagerly, AB2 takes an Euler step whenever `Δt` differs from the last step's, which covers the
# first step and an aligned last step; the Reactant `time_step!` for AB2 needs to be told, so
# `run!` says so for the first step and the remainder step.
reactant_model_time_step!(model, Δt, callbacks, euler) = time_step!(model, Δt; callbacks)
reactant_model_time_step!(model::ReactantModel{<:QuasiAdamsBashforth2TimeStepper}, Δt, callbacks, euler) =
    time_step!(model, Δt; callbacks, euler)

"""
    time_step!(sim::ReactantSimulation; euler = false)
    time_step!(sim::ReactantSimulation, Δt; euler = false)

One step of `sim.Δt`, or of `Δt`: `time_step!(model, Δt; callbacks)` with the `TendencyCallsite`
and `UpdateStateCallsite` callbacks, then each `TimeStepCallsite` callback whose schedule fires.
`euler = true` makes an Adams-Bashforth step a forward Euler one, as the first step and the
remainder step must be. Unlike the eager `time_step!(sim, Δt)`, the two-argument form does not
store `Δt` on `sim`.

Inside a program the schedule evaluates to a traced `Bool` on the traced clock, so the firing is
a traced `if` rather than the eager `schedule(model) && callback(sim)`. A callback that fires
here must do only device work (kernel launches, broadcasts, reductions into arrays reachable
from `sim`). Printing, IO, and data-dependent errors belong between programs.
"""
Oceananigans.TimeSteppers.time_step!(sim::ReactantSimulation; euler = false) = time_step!(sim, sim.Δt; euler)

function Oceananigans.TimeSteppers.time_step!(sim::ReactantSimulation, Δt; euler = false)
    model = sim.model
    reactant_model_time_step!(model, Δt, callbacks_at(sim, ModelCallsite), euler)

    # `track_numbers = false`: the branch captures `sim`, and promoting the plain numbers inside
    # the model to traced numbers fails on structs whose type parameters do not cover every
    # numeric field.
    for callback in callbacks_at(sim, TimeStepCallsite)
        actuate = callback.schedule(model)
        @trace track_numbers = false if actuate
            invoke_callback(callback, sim)
        end
    end

    return nothing
end

"""
    time_step_for!(sim::ReactantSimulation, Nsteps)

`Nsteps` calls to `time_step!(sim)` as one traced loop: one `stablehlo.while` body rather than
`Nsteps` copies of the step. Does not initialize; see [`run!`](@ref).

The loop is traced with the `track_numbers`, `mincut` and `checkpointing` options of
`sim.automatic_differentiation`, which only matter when the program is differentiated in
reverse mode. See [`AutomaticDifferentiation`](@ref).
"""
time_step_for!(sim::ReactantSimulation, Nsteps) =
    time_step_for!(sim, Nsteps, Val(sim.automatic_differentiation.track_numbers))

# `@trace` needs `track_numbers` as a literal: it picks the promotion type at macro expansion.
function time_step_for!(sim::ReactantSimulation, Nsteps, ::Val{false})
    ad = sim.automatic_differentiation
    @trace track_numbers = false mincut = ad.mincut checkpointing = ad.checkpointing for _ = 1:Nsteps
        time_step!(sim)
    end
    return nothing
end

function time_step_for!(sim::ReactantSimulation, Nsteps, ::Val{true})
    ad = sim.automatic_differentiation
    @trace track_numbers = true mincut = ad.mincut checkpointing = ad.checkpointing for _ = 1:Nsteps
        time_step!(sim)
    end
    return nothing
end

"""
    stopping_criterion_predicate(sim::ReactantSimulation)

Extract the predicate from a `StoppingCriterion` callback installed on `sim`, or return
`nothing` if none exists. When multiple `StoppingCriterion` callbacks are present, they
are combined with `&` (all must be satisfied to keep running).
"""
function stopping_criterion_predicate(sim::ReactantSimulation)
    predicates = [cb.func.predicate for cb in values(sim.callbacks) if cb.func isa StoppingCriterion]
    isempty(predicates) && return nothing
    length(predicates) == 1 && return only(predicates)
    return sim -> reduce(&, (p(sim) for p in predicates))
end

"""
    time_step_while!(sim::ReactantSimulation, Nsteps)

Up to `Nsteps` calls to `time_step!(sim)` as one traced `while` loop, with an optional
early-exit stopping criterion. Uses `@trace while` so the loop compiles to a single
`stablehlo.while` op, which is required for Online_r2 checkpointing (adaptive checkpoint
placement for loops with unknown trip count).

When a `Callback(StoppingCriterion(predicate))` is installed on the simulation, the loop
condition becomes `(step < Nsteps) & !predicate(sim)`, enabling data-dependent early exit
(convergence, error threshold, etc.) while `stop_iteration` remains the safety bound.
Without a `StoppingCriterion` callback, the loop runs for exactly `Nsteps` steps.

The loop is traced with the `track_numbers`, `mincut` and `checkpointing` options of
`sim.automatic_differentiation`. See [`AutomaticDifferentiation`](@ref).
"""
time_step_while!(sim::ReactantSimulation, Nsteps) =
    time_step_while!(sim, Nsteps, Val(sim.automatic_differentiation.track_numbers),
                     stopping_criterion_predicate(sim))

# Ensure Nsteps is a traced value so that the `@trace while` condition compiles to a
# traced comparison (`TracedRNumber{Bool}`) rather than evaluating eagerly to a plain `Bool`.
# `@trace for` does this internally via `ReactantCore.promote_to_traced`; `@trace while`
# does not, so we promote here.  A plain `Int` Nsteps (e.g. from `Enzyme.Const(stop_iteration)`)
# would otherwise make `step < Nsteps` fold to `true` at trace time, leaving the
# `stablehlo.while` condition region with an empty return and crashing later passes.
ensure_traced(Nsteps::Reactant.TracedRNumber) = Nsteps
ensure_traced(Nsteps) = Reactant.promote_to(Reactant.TracedRNumber{typeof(Nsteps)}, Nsteps)

# Without stopping_criterion: loop runs for exactly Nsteps.
function time_step_while!(sim::ReactantSimulation, Nsteps, ::Val{false}, ::Nothing)
    ad = sim.automatic_differentiation
    Nsteps = ensure_traced(Nsteps)
    step = zero(Nsteps)
    @trace track_numbers = false mincut = ad.mincut checkpointing = ad.checkpointing while step < Nsteps
        time_step!(sim)
        step = step + one(step)
    end
    return nothing
end

function time_step_while!(sim::ReactantSimulation, Nsteps, ::Val{true}, ::Nothing)
    ad = sim.automatic_differentiation
    Nsteps = ensure_traced(Nsteps)
    step = zero(Nsteps)
    @trace track_numbers = true mincut = ad.mincut checkpointing = ad.checkpointing while step < Nsteps
        time_step!(sim)
        step = step + one(step)
    end
    return nothing
end

# With stopping_criterion: loop exits early when criterion(sim) returns true.
function time_step_while!(sim::ReactantSimulation, Nsteps, ::Val{false}, criterion)
    ad = sim.automatic_differentiation
    Nsteps = ensure_traced(Nsteps)
    step = zero(Nsteps)
    @trace track_numbers = false mincut = ad.mincut checkpointing = ad.checkpointing while (step < Nsteps) & !criterion(sim)
        time_step!(sim)
        step = step + one(step)
    end
    return nothing
end

function time_step_while!(sim::ReactantSimulation, Nsteps, ::Val{true}, criterion)
    ad = sim.automatic_differentiation
    Nsteps = ensure_traced(Nsteps)
    step = zero(Nsteps)
    @trace track_numbers = true mincut = ad.mincut checkpointing = ad.checkpointing while (step < Nsteps) & !criterion(sim)
        time_step!(sim)
        step = step + one(step)
    end
    return nothing
end

"""
    time_step_while!(sim::ReactantSimulation, criterion)

Step `sim` in a traced `while` loop driven purely by `criterion`: a function
`f(sim) -> Bool` that returns `true` when the simulation should stop. There is no
step-count bound — the loop runs until the criterion fires.

This is the natural entry point for convergence-driven simulations where the number of
iterations is genuinely unknown and Online_r2 checkpointing adapts at runtime.
"""
time_step_while!(sim::ReactantSimulation, criterion::Function) =
    time_step_while!(sim, criterion, Val(sim.automatic_differentiation.track_numbers))

function time_step_while!(sim::ReactantSimulation, criterion::Function, ::Val{false})
    ad = sim.automatic_differentiation
    @trace track_numbers = false mincut = ad.mincut checkpointing = ad.checkpointing while !criterion(sim)
        time_step!(sim)
    end
    return nothing
end

function time_step_while!(sim::ReactantSimulation, criterion::Function, ::Val{true})
    ad = sim.automatic_differentiation
    @trace track_numbers = true mincut = ad.mincut checkpointing = ad.checkpointing while !criterion(sim)
        time_step!(sim)
    end
    return nothing
end

# The final step onto `stop_time` when Δt does not divide the interval: the eager aligned last
# step, with its size decided at construction (see `stop_criteria`) rather than per step.
remainder_step!(sim, ::Nothing) = nothing
remainder_step!(sim, step::RemainderStep) = time_step!(sim, step.Δt; euler = true)

"""
    run!(sim::ReactantSimulation)

`initialize!(sim)`, the whole steps through [`time_step_for!`](@ref), one remainder step when the
simulation was given a `stop_time` that `Δt` does not divide, and then `finalize!(callback, sim)`
on every callback. An Adams-Bashforth model takes its first step before the loop, as a forward-Euler
step as eagerly; for every other stepper the first step is a loop iteration exactly, so all of them
run in the loop and the program holds the step body once.

`finalize!(callback, sim)` forwards to `finalize!(callback.func, sim)`, a no-op unless the
callback's function type specializes it. It runs once, after the traced loop, on the final
state: the place for a terminal quantity such as a loss or an end-of-run error norm, which then
needs neither a schedule nor a traced branch. Like everything inside the program it must do only
device work; printing and IO belong after the compiled call returns.

`stop_iteration` is a device number on the `Simulation`, so under `@compile` it is an input of
the program, read at each call: set `sim.stop_iteration = n` to run `n` steps with the same
compiled `run!`. It counts steps from wherever the model is: each call steps `stop_iteration`
more times.
"""
function has_stopping_criterion(sim)
    any(cb.func isa StoppingCriterion for cb in values(sim.callbacks))
end
uses_while(sim) = sim.automatic_differentiation.checkpointing isa Online || has_stopping_criterion(sim)
time_step_loop!(sim, Nsteps) =
    uses_while(sim) ? time_step_while!(sim, Nsteps) : time_step_for!(sim, Nsteps)

function Oceananigans.Simulations.run!(sim::ReactantSimulation)
    check_stop_iteration(sim)

    initialize!(sim)
    time_step_loop!(sim, sim.stop_iteration)
    remainder_step!(sim, sim.stop_time)
    foreach(callback -> finalize!(callback, sim), values(sim.callbacks))

    return nothing
end

function Oceananigans.Simulations.run!(sim::Simulation{<:ReactantModel{<:QuasiAdamsBashforth2TimeStepper}})
    check_stop_iteration(sim)
    N = sim.stop_iteration

    initialize!(sim)
    first_step = N ≥ 1
    @trace track_numbers = false if first_step
        euler_step!(sim)
    end
    # Never a negative trip count: Enzyme-JAX folds the loop's iteration increments into one add of it
    time_step_loop!(sim, N - first_step)
    remainder_step!(sim, sim.stop_time)
    foreach(callback -> finalize!(callback, sim), values(sim.callbacks))

    return nothing
end

check_stop_iteration(sim) = isnothing(sim.stop_iteration) && throw(ArgumentError(
    "run! on a ReactantState model needs `stop_iteration` or `stop_time`: they bound the compiled loop."))

# Called with `sim` as an argument inside the traced `if`, so the branch captures it (see `invoke_callback`)
euler_step!(sim) = time_step!(sim; euler = true)
