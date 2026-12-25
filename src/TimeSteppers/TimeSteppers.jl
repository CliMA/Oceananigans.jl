module TimeSteppers

export
    QuasiAdamsBashforth2TimeStepper,
    RungeKutta3TimeStepper,
    PressureProjectionRungeKutta3TimeStepper,
    SplitRungeKuttaTimeStepper,
    ModifiedRungeKutta4TimeStepper,
    SSPRungeKutta3TimeStepper,
    time_step!,
    Clock,
    convert_time,
    AbstractTimeDiscretization,
    ExplicitTimeDiscretization,
    IMEXTimeDiscretization,
    VerticallyImplicitTimeDiscretization,
    AdaptiveVerticallyImplicitDiscretization,
    time_discretization

using Adapt: Adapt
using KernelAbstractions: @index, @kernel

using Oceananigans: Oceananigans, AbstractModel, fields, initialize!, prognostic_fields
using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: BoundaryConditions, cache_boundary_conditions!, initialize_boundary_conditions!
using Oceananigans.Fields: Fields
using Oceananigans.Grids: Center
using Oceananigans.Operators: σ⁻¹ⁿ
using Oceananigans.Units: Units
using Oceananigans.Utils: @apply_regionally,
                          AbstractTimeDiscretization,
                          AdaptiveVerticallyImplicitDiscretization,
                          ExplicitTimeDiscretization,
                          IMEXTimeDiscretization,
                          VerticallyImplicitTimeDiscretization,
                          kernel_time_step, SIGNATURES, TYPEDSIGNATURES

"""
    abstract type AbstractTimeStepper

Abstract supertype for time steppers.
"""
abstract type AbstractTimeStepper end

function update_state! end
function compute_tendencies! end
function compute_flux_bc_tendencies! end
function step_closure_prognostics! end

# Fallback for models without closure prognostics
step_closure_prognostics!(model, Δt::Number) = nothing

# Reconcile auxiliary state with prognostic fields (fallback is a no-op).
reconcile_state!(model) = nothing

# Update the auxiliary state of a model whose time-stepping state was restored or carried over from a previous run
update_restored_state!(model) = update_state!(model)

# The exterior states of open boundaries are prognostic, like the fields they belong to
BoundaryConditions.cache_boundary_conditions!(model::AbstractModel{<:AbstractTimeStepper}) = @apply_regionally cache_boundary_conditions!(prognostic_fields(model), model.clock, fields(model))
BoundaryConditions.initialize_boundary_conditions!(model::AbstractModel{<:AbstractTimeStepper}) = @apply_regionally initialize_boundary_conditions!(prognostic_fields(model), model.clock, fields(model))

# Models without a time stepper need not define `prognostic_fields` or `fields`
BoundaryConditions.initialize_boundary_conditions!(model) = nothing

# Prepare the model for the first time step, in case run! is not used.
function maybe_prepare_first_time_step!(model, Δt, callbacks)
    if model.clock.iteration == 0
        model.clock.last_Δt = Δt
        reconcile_state!(model)
        initialize_boundary_conditions!(model)
        update_state!(model, callbacks)
    end
    return nothing
end

# Interface for time-stepping Lagrangian particles
abstract type AbstractLagrangianParticles end

# Advance the particles of `model` by `Δt` with a single forward Euler step.
step_lagrangian_particles!(model, Δt) = nothing

# Advance the particles of `model` through stage `stage` of `model.timestepper`, where `Δt` is the
# full time step. Called at the beginning of each stage, before the fields are advanced.
substep_lagrangian_particles!(model, Δt, stage) = nothing

update_lagrangian_particle_state!(model) = nothing

# Allocate the per-particle storage that `timestepper` needs to advance `particles`.
materialize_lagrangian_particles(particles, timestepper) = particles

# Materialize clock fields to avoid aliasing issues with Reactant.
# For QAB2, last_Δt and last_stage_Δt must be distinct objects.
materialize_clock!(clock, timestepper) = nothing

reset!(timestepper) = nothing
implicit_step!(field, ::Nothing, args...; kwargs...) = nothing

include("time_discretization.jl")
include("clock.jl")
include("quasi_adams_bashforth_2.jl")
include("runge_kutta_3.jl")
include("pressure_projection_runge_kutta_3.jl")
include("split_runge_kutta.jl")
include("ssp_runge_kutta_3.jl")

"""
$(TYPEDSIGNATURES)

Return a timestepper with name `name`, instantiated with `args...` and `kwargs...`.

Example
=======

```julia
julia> stepper = TimeStepper(:QuasiAdamsBashforth2, grid, tracernames)
```
"""
TimeStepper(name::Symbol, args...; kwargs...) = TimeStepper(Val(name), args...; kwargs...)

# Fallback
TimeStepper(stepper::AbstractTimeStepper, args...; kwargs...) = stepper

#individual constructors
TimeStepper(::Val{:QuasiAdamsBashforth2}, args...; kwargs...) =
    QuasiAdamsBashforth2TimeStepper(args...; kwargs...)

TimeStepper(::Val{:RungeKutta3}, args...; kwargs...) =
    RungeKutta3TimeStepper(args...; kwargs...)

TimeStepper(::Val{:PressureProjectionRungeKutta3}, args...; kwargs...) =
    PressureProjectionRungeKutta3TimeStepper(args...; kwargs...)

TimeStepper(::Val{:ConstantPressureProjectionRungeKutta3}, args...; kwargs...) =
    PressureProjectionRungeKutta3TimeStepper(args...; α=0, β=0, kwargs...)

TimeStepper(::Val{:LinearPressureProjectionRungeKutta3}, args...; kwargs...) =
    PressureProjectionRungeKutta3TimeStepper(args...; α=1, β=0, kwargs...)

TimeStepper(::Val{:MidpointPressureProjectionRungeKutta3}, args...; kwargs...) =
    PressureProjectionRungeKutta3TimeStepper(args...; α=1//2, β=1//2, kwargs...)

# Convenience constructors for SplitRungeKuttaTimeStepper with 2 to 5 stages
# By calling TimeStepper(:SplitRungeKuttaN, ...)
const SplitRungeKuttaName = Union{Val{:SplitRungeKutta2}, Val{:SplitRungeKutta3}, Val{:SplitRungeKutta4}, Val{:SplitRungeKutta5}}

for stages in 2:5
    coefficients = Tuple(stages:-1:1)
    @eval TimeStepper(::Val{Symbol(:SplitRungeKutta, $stages)}, args...; kwargs...) = SplitRungeKuttaTimeStepper(args...; coefficients=$coefficients, kwargs...)
end

TimeStepper(::Val{:SSPRungeKutta3}, args...; kwargs...) = SSPRungeKutta3TimeStepper(args...; kwargs...)

# The four-stage composition damped for split-explicit use
TimeStepper(::Val{:ModifiedRungeKutta4}, args...; kwargs...)                     = ModifiedRungeKutta4TimeStepper(args...; kwargs...)
TimeStepper(ts::SplitRungeKuttaTimeStepper, grid, prognostic_fields; kw...)      = SplitRungeKuttaTimeStepper(grid, prognostic_fields; coefficients=ts.β, kw...)
TimeStepper(ts::QuasiAdamsBashforth2TimeStepper, grid, prognostic_fields; kw...) = QuasiAdamsBashforth2TimeStepper(grid, prognostic_fields; χ=ts.χ, kw...)

function first_time_step!(model::AbstractModel, Δt)
    initialize!(model)
    # The first update_state! is conditionally gated from within time_step!
    # update_state!(model)
    time_step!(model, Δt)
    return nothing
end

function first_time_step!(model::AbstractModel{<:QuasiAdamsBashforth2TimeStepper}, Δt)
    initialize!(model)
    # The first update_state! is conditionally gated from within time_step!
    # update_state!(model)
    time_step!(model, Δt, euler=true)
    return nothing
end

#####
##### Checkpointing
#####

function Oceananigans.prognostic_state(timestepper::AbstractTimeStepper)
    return (Gⁿ = prognostic_state(timestepper.Gⁿ),
            G⁻ = prognostic_state(timestepper.G⁻))
end

function Oceananigans.restore_prognostic_state!(restored::AbstractTimeStepper, from)
    restore_prognostic_state!(restored.Gⁿ, from.Gⁿ)
    restore_prognostic_state!(restored.G⁻, from.G⁻)
    return restored
end

Oceananigans.restore_prognostic_state!(::AbstractTimeStepper, ::Nothing) = nothing

end # module
