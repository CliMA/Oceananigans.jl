"""
    SSPRungeKutta3TimeStepper{C, TG, PF, TI, B, R} <: AbstractTimeStepper

Hold the coefficients, tendencies and cached states of the three-stage strong-stability-preserving Runge-Kutta
scheme. With a split-explicit free surface, every stage restarts the barotropic solve from `(ηⁿ, Uⁿ)` over the full
`Δt` and blends the increment it returns.

Fields
======
- `coefficients`: Shu-Osher pairs `(a, b)` of each stage, `Ψᵐ = a Ψⁿ + b (Ψᵐ⁻¹ + Δt Gᵐ)`
- `Gⁿ`: tendency fields at the current stage
- `Ψ⁻`: prognostic fields cached at the beginning of the time step
- `implicit_solver`: solver for implicit vertical diffusion, or `nothing`
- `Ψᵐ⁻¹`: barotropic fields `(η, U, V)` of a split-explicit free surface at the previous stage
- `rounding`: round-off treatment of the stage updates, or `nothing` for round-to-nearest.
  Oceananigans' models ignore it; it is read by the `ssp_substep!` of models that support other treatments
"""
struct SSPRungeKutta3TimeStepper{C, TG, PF, TI, B, R} <: AbstractTimeStepper
    coefficients    :: C
    Gⁿ              :: TG
    Ψ⁻              :: PF
    implicit_solver :: TI
    Ψᵐ⁻¹            :: B
    rounding        :: R
end

"""
    SSPRungeKutta3TimeStepper(grid, prognostic_fields;
                              implicit_solver = nothing,
                              Gⁿ = map(similar, prognostic_fields),
                              Ψ⁻ = map(similar, prognostic_fields),
                              rounding = nothing)

Return the three-stage strong-stability-preserving Runge-Kutta time stepper in its Shu-Osher form,

    Ψ¹   = Ψⁿ + Δt G(Ψⁿ)
    Ψ²   = 3/4 Ψⁿ + 1/4 (Ψ¹ + Δt G(Ψ¹))
    Ψⁿ⁺¹ = 1/3 Ψⁿ + 2/3 (Ψ² + Δt G(Ψ²))
"""
function SSPRungeKutta3TimeStepper(grid, prognostic_fields, args...;
                                   implicit_solver = nothing,
                                   Gⁿ = map(similar, prognostic_fields),
                                   Ψ⁻ = map(similar, prognostic_fields),
                                   rounding = nothing,
                                   kwargs...)

    FT = eltype(grid)
    coefficients = map(c -> convert.(FT, c), ((0, 1), (3//4, 1//4), (1//3, 2//3)))
    Ψᵐ⁻¹ = map(similar, haskey(Ψ⁻, :U) ? (; Ψ⁻.η, Ψ⁻.U, Ψ⁻.V) : NamedTuple())

    return SSPRungeKutta3TimeStepper(coefficients, Gⁿ, Ψ⁻, implicit_solver, Ψᵐ⁻¹, rounding)
end

@inline number_of_stages(ts::SSPRungeKutta3TimeStepper) = length(ts.coefficients)

ssp_quadrature_weights(coefficients) = ntuple(m -> prod(last, coefficients[m:end]), length(coefficients))
ssp_stage_fractions(coefficients)    = accumulate((τ, (a, b)) -> b * (τ + 1), coefficients; init = 0)

Oceananigans.prognostic_state(::SSPRungeKutta3TimeStepper) = nothing

Base.summary(::SSPRungeKutta3TimeStepper) = "SSPRungeKutta3TimeStepper"

function Base.show(io::IO, ts::SSPRungeKutta3TimeStepper)
    print(io, summary(ts), "\n")
    print(io, "├── coefficients: ", ts.coefficients, "\n")
    print(io, "├── implicit_solver: ", summary(ts.implicit_solver), "\n")
    print(io, "└── rounding: ", summary(ts.rounding))
end

"""
$(TYPEDSIGNATURES)

Step forward `model` one time step `Δt` with the strong-stability-preserving Runge-Kutta scheme: every stage
advances the previous stage by `Δt` and blends the result with the state cached at `tⁿ`. Lagrangian particles
are advanced at the beginning of each stage with the same blend, `Xᵐ = a Xⁿ + b (Xᵐ⁻¹ + Δt Uᵐ⁻¹)`, where `Uᵐ⁻¹`
is the particle velocity at the beginning of the stage (see `substep_lagrangian_particles!`).

Models customize the step through `ssp_substep!` and `cache_current_fields!` (required),
and through `update_stage_state!` and `finalize_time_step!` (optional, see their docstrings).
"""
function time_step!(model::AbstractModel{<:SSPRungeKutta3TimeStepper}, Δt; callbacks=[])

    kernel_Δt = kernel_time_step(architecture(model.grid), model.grid, Δt)

    maybe_prepare_first_time_step!(model, Δt, callbacks)

    cache_current_fields!(model)
    cache_boundary_conditions!(model)

    stage_times = map(τ -> next_time(model.clock, τ * Δt), ssp_stage_fractions(model.timestepper.coefficients))

    for (stage, (a, b)) in enumerate(model.timestepper.coefficients)

        model.clock.stage = stage
        model.clock.last_stage_Δt = Δt

        # Advance particles with the velocities at the beginning of the stage
        substep_lagrangian_particles!(model, kernel_Δt, stage)

        ssp_substep!(model, kernel_Δt, a, b, callbacks)
        step_closure_prognostics!(model, kernel_Δt)

        model.clock.time = stage_times[stage]

        if stage == number_of_stages(model.timestepper)
            model.clock.last_Δt = Δt
        end

        update_stage_state!(model, callbacks)
    end

    model.clock.iteration += 1

    finalize_time_step!(model, Δt, callbacks)

    # Once per time step: the particle state is not reset to tⁿ between stages, so per-stage updates would compound
    update_lagrangian_particle_state!(model)

    return nothing
end

"""
    ssp_substep!(model, Δt, a, b, callbacks)

Advance `model` by one strong-stability-preserving stage: a forward-Euler step of `Δt` from the previous stage,
blended with the state cached at `tⁿ` by the Shu-Osher pair `(a, b)`. Implemented by each model type.
"""
function ssp_substep! end

"""
    update_stage_state!(model, callbacks)

Update the auxiliary state of `model` at the end of stage `model.clock.stage` of a strong-stability-preserving Runge-Kutta step.
Defaults to `update_state!(model, callbacks)`; models extend it to do less work between stages.
"""
update_stage_state!(model, callbacks) = update_state!(model, callbacks)

"""
    finalize_time_step!(model, Δt, callbacks)

Do work that `model` needs once per strong-stability-preserving Runge-Kutta step, after the last stage,
the final `update_stage_state!` and the clock's iteration update. Defaults to no work.
"""
finalize_time_step!(model, Δt, callbacks) = nothing

function maybe_prepare_first_time_step!(model::AbstractModel{<:SSPRungeKutta3TimeStepper}, Δt, callbacks)
    if model.clock.iteration == 0
        model.clock.last_Δt = Δt
        model.clock.last_stage_Δt = Δt
        reconcile_state!(model)
        initialize_boundary_conditions!(model)
        update_state!(model, callbacks)
    end
    return nothing
end

# (σc)ᵐ = a (σc)ⁿ + b (σĉ) with σ = 1 + ε, cⁿ cached in c⁻ and εⁿ in ε⁰
@kernel function _ssp_blend_tracer_field!(c, grid, c⁻, a, b)
    i, j, k = @index(Global, NTuple)
    σ⁻¹ᶜᶜⁿ = σ⁻¹ⁿ(i, j, k, grid, Center(), Center(), Center())
    δε = εⁿ(i, j, k, grid, Center(), Center(), Center()) - ε⁰(i, j, k, grid, Center(), Center(), Center())
    @inbounds c[i, j, k] = a * (c⁻[i, j, k] - δε * c⁻[i, j, k] * σ⁻¹ᶜᶜⁿ) + b * c[i, j, k]
end

const MultiStageTimeStepper = Union{SplitRungeKuttaTimeStepper, SSPRungeKutta3TimeStepper}
