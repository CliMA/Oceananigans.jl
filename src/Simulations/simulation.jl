using Dates: Dates, AbstractTime
using Oceananigans: AbstractModel, prognostic_state, restore_prognostic_state!
using Oceananigans.Diagnostics: default_nan_checker
using Oceananigans.DistributedComputations: Distributed, all_reduce
using Oceananigans.OutputWriters: JLD2Writer, NetCDFWriter, ZarrWriter, write_output!
using Oceananigans.Solvers: iteration
using Oceananigans.TimeSteppers: reset!
using Oceananigans.Utils: period_to_seconds, prettytime

default_progress(simulation) = nothing

# The `stop_time` of a calendar clock that never stops
const max_datetime = Dates.DateTime(9999, 12, 31, 23, 59, 59, 999)

"""
    AutomaticDifferentiation(; checkpointing, track_numbers = false, mincut = true)

Options for differentiating a compiled `run!` of a `Simulation` on `ReactantState` in reverse mode,
given to the `Simulation` constructor as `automatic_differentiation`, either as this struct or as
a `NamedTuple` of the same fields. They are passed to `Reactant.@trace` for the loop over time
steps, and only take effect under differentiation: the forward program is the same whatever they are.

- `track_numbers`: whether plain Julia numbers captured by the loop are promoted to traced numbers.
  Default: `false`, since the model holds numbers inside structs whose type parameters do not
  cover every numeric field, and promoting those fails.

- `mincut`: whether the reverse pass uses the mincut algorithm to reduce what is stored between
  the forward and reverse sweeps. Default: `true`.

- `checkpointing` (required): `false` stores every step's state for the reverse sweep;
  `Reactant.Periodic(n)` stores a checkpoint every `n` steps and recomputes the steps in between;
  `Reactant.Binomial(budget)` keeps at most `budget` checkpoints, placed by the revolve algorithm.
  It also decides how the `Simulation` holds `stop_iteration`: binomial checkpointing
  differentiates a loop whose step count is known only at run time, so with it `stop_iteration`
  is a device number that a compiled `run!` reads at each call; with `false` or `Periodic` it is
  an `Int`, a constant of the compiled program.

Note that "checkpointing" here is the recomputation strategy of reverse-mode differentiation.
Saving the state of a simulation to disk so it can be restarted is done by the [`Checkpointer`](@ref).

```jldoctest
using Oceananigans

AutomaticDifferentiation(checkpointing = false)

# output
AutomaticDifferentiation(track_numbers=false, mincut=true, checkpointing=false)
```
"""
struct AutomaticDifferentiation{C}
    track_numbers :: Bool
    mincut :: Bool
    checkpointing :: C
end

AutomaticDifferentiation(; checkpointing, track_numbers = false, mincut = true) =
    AutomaticDifferentiation(track_numbers, mincut, checkpointing)

Base.convert(::Type{AutomaticDifferentiation}, options::NamedTuple) = AutomaticDifferentiation(; options...)

Base.show(io::IO, ad::AutomaticDifferentiation) =
    print(io, "AutomaticDifferentiation(track_numbers=", ad.track_numbers,
              ", mincut=", ad.mincut,
              ", checkpointing=", ad.checkpointing, ")")

mutable struct Simulation{ML, DT, SI, ST, DI, OW, CB, FT, BL, AD}
    model :: ML
    Δt :: DT
    stop_iteration :: SI
    stop_time :: ST
    wall_time_limit :: FT
    diagnostics :: DI
    output_writers :: OW
    callbacks :: CB
    run_wall_time :: FT
    align_time_step :: BL
    running :: BL
    initialized :: BL
    verbose :: BL
    minimum_relative_step :: FT
    automatic_differentiation :: AD
end

"""
$(SIGNATURES)

Construct a `Simulation` for a `model` with time step `Δt`.

Keyword arguments
=================

- `Δt`: Required keyword argument specifying the simulation time step. Can be either a `Number`
        for constant time steps, a `TimeStepWizard` for adaptive time-stepping, or a `Dates.Period`
        if the `model` has a DateTime clock.

- `stop_iteration`: Stop the simulation after this many iterations. Default: `Inf`.

- `stop_time`: Stop the simulation once this much model clock time has passed. Default: `Inf`.

- `wall_time_limit`: Stop the simulation if it's been running for longer than this many
                     seconds of wall clock time. Default: `Inf`.

- `align_time_step`: When `true` it implies that the simulation will automatically adjust the
                     time-step to meet a constraint imposed by various schedules like `ScheduledTimes`,
                     `TimeInterval`, `AveragedTimeInterval`, as well as a `stop_time` criterion.
                     If `false`, i.e., no time-step alignment, then the simulation might blithely step passed
                     the specified time. Default: `true`.
                     By `align_time_step = false` we ensure that the time-step does _not_ change within
                     `time_step!(simulation)`

- `minimum_relative_step`: time steps smaller than `Δt * minimum_relative_step` will be skipped.
                           This avoids extremely high values when writing the pressure to disk.
                           Default value is 0. See <https://github.com/CliMA/Oceananigans.jl/issues/3593> for details.

- `automatic_differentiation`: [`AutomaticDifferentiation`](@ref) options for differentiating a compiled
                               `run!` in reverse mode, which only a model on [`ReactantState`](@ref) supports.
                               Default: `nothing`.
"""
function Simulation(model;
                    Δt,
                    verbose = true,
                    stop_iteration = Inf,
                    stop_time = Inf,
                    wall_time_limit = Inf,
                    align_time_step = true,
                    minimum_relative_step = 0,
                    automatic_differentiation = nothing)

   isnothing(automatic_differentiation) || throw(ArgumentError(
       "automatic_differentiation = $automatic_differentiation needs a model on ReactantState, whose " *
       "compiled run! is what gets differentiated; this model is on $(summary(architecture(model)))."))

   if verbose && stop_iteration == Inf && stop_time == Inf && wall_time_limit == Inf
       @warn "This simulation will run forever as stop iteration = stop time " *
             "= wall time limit = Inf."
   end

   Δt = validate_Δt(Δt, architecture(model))

   diagnostics = OrderedDict{Symbol, AbstractDiagnostic}()
   output_writers = OrderedDict{Symbol, AbstractOutputWriter}()
   callbacks = OrderedDict{Symbol, Callback}()

   callbacks[:stop_time_exceeded] = Callback(stop_time_exceeded)
   callbacks[:stop_iteration_exceeded] = Callback(stop_iteration_exceeded)
   callbacks[:wall_time_limit_exceeded] = Callback(wall_time_limit_exceeded)

   nan_checker = default_nan_checker(model)
   if !isnothing(nan_checker) # otherwise don't bother
       callbacks[:nan_checker] = Callback(nan_checker, IterationInterval(100))
   end

   # Convert numbers to floating point; otherwise preserve type (eg for DateTime types)
   #    TODO: implement TT = timetype(model) and FT = eltype(model)
   TT = eltype(model)
   if Δt isa Dates.Period
       Δt = convert(TT, period_to_seconds(Δt))
   end
   Δt = Δt isa Number ? TT(Δt) : Δt
   stop_time = stop_time isa Number ? TT(stop_time) : stop_time
   if model.clock.time isa AbstractTime && stop_time isa Number
       isinf(stop_time) || throw(ArgumentError(string("stop_time must be a date for a model with a ",
                                                      typeof(model.clock.time), " clock, not ", stop_time)))
       stop_time = max_datetime
   end

   return Simulation(model,
                     Δt,
                     Float64(stop_iteration),
                     stop_time,
                     Float64(wall_time_limit),
                     diagnostics,
                     output_writers,
                     callbacks,
                     0.0,
                     align_time_step,
                     false,
                     false,
                     verbose,
                     Float64(minimum_relative_step),
                     automatic_differentiation)
end

# A simulation's advective and diffusive time scales are its model's, so a model that holds a `Simulation`
# as a component (e.g. a coupled model) can forward to it without unwrapping.
Advection.cell_advection_timescale(simulation::Simulation) = Advection.cell_advection_timescale(simulation.model)
Diagnostics.cell_diffusion_timescale(simulation::Simulation) = Diagnostics.cell_diffusion_timescale(simulation.model)

function Base.show(io::IO, s::Simulation)
    modelstr = summary(s.model)
    print(io, "Simulation of ", modelstr, '\n',
              "├── Next time step: $(prettytime(s.Δt))", '\n',
              "├── run_wall_time: $(prettytime(s.run_wall_time))", '\n',
              "├── run_wall_time / iteration: $(prettytime(s.run_wall_time / iteration(s)))", '\n',
              "├── stop_time: $(prettytime(s.stop_time))", '\n',
              "├── stop_iteration: $(s.stop_iteration)", '\n',
              "├── wall_time_limit: $(s.wall_time_limit)", '\n',
              "├── minimum_relative_step: ", prettysummary(s.minimum_relative_step), '\n',
              "├── callbacks: $(ordered_dict_show(s.callbacks, "│"))", '\n')

    if length(s.diagnostics) == 0
        print(io, "└── output_writers: $(ordered_dict_show(s.output_writers, "│"))")
    else
        print(io, "├── output_writers: $(ordered_dict_show(s.output_writers, "│"))", "\n",
                  "└── diagnostics: $(ordered_dict_show(s.diagnostics, "│"))")
    end
end

#####
##### Utilities
#####

"""
$(TYPEDSIGNATURES)

Make sure different workers are using the same time step
"""
function validate_Δt(Δt, arch::Distributed)
    Δt_min = all_reduce(min, Δt, arch)
    if Δt != Δt_min
        @warn "On rank $(arch.local_rank), Δt = $Δt is not the same as for the other workers. Using the minimum Δt = $Δt_min instead."
    end
    return Δt_min
end

# Fallback
validate_Δt(Δt, arch) = Δt

"""
$(TYPEDSIGNATURES)

Return the current simulation time.
"""
Base.time(sim::Simulation) = time(sim.model)

"""
$(TYPEDSIGNATURES)

Return the floating point type of the simulation's model.
"""
Base.eltype(sim::Simulation) = eltype(sim.model)

"""
$(TYPEDSIGNATURES)

Return the current simulation iteration.
"""
Oceananigans.Solvers.iteration(sim::Simulation) = iteration(sim.model)

"""
$(SIGNATURES)

Return `sim.model.clock.time` as a prettily formatted string."

For more details, see [`prettytime`](@ref Oceananigans.Utils.prettytime).
"""
Oceananigans.Utils.prettytime(sim::Simulation, longform=true) = prettytime(time(sim), longform)

"""
$(TYPEDSIGNATURES)

Return `sim.run_wall_time` as a prettily formatted string.
"""
run_wall_time(sim::Simulation) = prettytime(sim.run_wall_time)

"""
$(TYPEDSIGNATURES)

Reset `sim`ulation, `model.clock`, and `model.timestepper` to their initial state.
The stop criteria `stop_iteration`, `stop_time`, and `wall_time_limit` are kept.
`t_init` is the time the clock returns to; it is required for a calendar clock, which has no zero.
"""
function Oceananigans.TimeSteppers.reset!(sim::Simulation; t_init = nothing)
    reset_clock!(sim.model, t_init)
    sim.run_wall_time = 0.0
    sim.initialized = false
    sim.running = true
    reset!(timestepper(sim.model))
    return nothing
end

# Fallback. Models without clocks should extend this function.
"""
$(TYPEDSIGNATURES)

Reset `model.clock` to its initial state, at `t_init` when given.
"""
reset_clock!(model::AbstractModel) = reset!(model.clock)
reset_clock!(model::AbstractModel, t_init) = reset!(model.clock, t_init)
reset_clock!(model::AbstractModel, ::Nothing) = reset_clock!(model)

#####
##### Default stop criteria callback functions
#####

wall_time_msg(sim) = string("Simulation is stopping after running for ", run_wall_time(sim), ".")

function stop_iteration_exceeded(sim)
    if sim.model.clock.iteration >= sim.stop_iteration
        if sim.verbose
            msg = string("Model iteration ", iteration(sim), " equals or exceeds stop iteration ", Int(sim.stop_iteration), ".")
            @info wall_time_msg(sim)
            @info msg
        end

        sim.running = false
    end

    return nothing
end

function stop_time_exceeded(sim)
    if sim.model.clock.time >= sim.stop_time
        if sim.verbose
            msg = string("Simulation time ", prettytime(sim), " equals or exceeds stop time ", prettytime(sim.stop_time), ".")
            @info wall_time_msg(sim)
            @info msg
        end

        sim.running = false
    end

    return nothing
end

function wall_time_limit_exceeded(sim)
    if sim.run_wall_time >= sim.wall_time_limit
        if sim.verbose
            msg = string("Simulation run time ", run_wall_time(sim), " equals or exceeds wall time limit ", prettytime(sim.wall_time_limit), ".")
            @info wall_time_msg(sim)
            @info msg
        end

        sim.running = false
    end

    return nothing
end

#####
##### Writing output and checkpointing
#####

# Fallback, to be elaborated on
Oceananigans.OutputWriters.write_output!(writer::JLD2Writer,   sim::Simulation) = write_output!(writer, sim.model)
Oceananigans.OutputWriters.write_output!(writer::NetCDFWriter, sim::Simulation) = write_output!(writer, sim.model)
Oceananigans.OutputWriters.write_output!(writer::ZarrWriter,   sim::Simulation) = write_output!(writer, sim.model)

function Oceananigans.prognostic_state(sim::Simulation)
    return (model = prognostic_state(sim.model),
            Δt = sim.Δt,
            diagnostics = prognostic_state(sim.diagnostics),
            output_writers = prognostic_state(sim.output_writers),
            callbacks = prognostic_state(sim.callbacks),
            run_wall_time = sim.run_wall_time,
            align_time_step = sim.align_time_step,
            verbose = sim.verbose,
            minimum_relative_step = sim.minimum_relative_step)
end

function Oceananigans.restore_prognostic_state!(restored::Simulation, from)
    restore_prognostic_state!(restored.model, from.model)
    restore_prognostic_state!(restored.diagnostics, from.diagnostics)
    restore_prognostic_state!(restored.output_writers, from.output_writers)

    for writer in values(restored.output_writers)
        OutputWriters.reconcile_restored_output_schedule!(writer, restored.model)
    end

    restore_prognostic_state!(restored.callbacks, from.callbacks)

    # Without a wizard, Δt is configuration and the new simulation's value is kept.
    # Backward compatible: old checkpoints may not have Δt.
    if hasproperty(from, :Δt) && any(callback.func isa TimeStepWizard for callback in values(restored.callbacks))
        restored.Δt = from.Δt
    end

    restored.run_wall_time = from.run_wall_time
    restored.align_time_step = from.align_time_step
    restored.verbose = from.verbose
    restored.minimum_relative_step = from.minimum_relative_step
    return restored
end

# Disambiguation: handle case when no checkpoint file exists
Oceananigans.restore_prognostic_state!(::Simulation, ::Nothing) = nothing

#####
##### Diagnostics
#####

(c::Oceananigans.Diagnostics.CFL)(sim::Simulation) = c(sim.model)
