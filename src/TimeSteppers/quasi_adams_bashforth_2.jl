using Oceananigans.Fields: FunctionField

mutable struct QuasiAdamsBashforth2TimeStepper{FT, GT, IT, R, E, D} <: AbstractTimeStepper
                     χ :: FT
                    Gⁿ :: GT
                    G⁻ :: GT
       implicit_solver :: IT
              rounding :: R
             residuals :: E
    implicit_increment :: D
end

"""
$(SIGNATURES)

Return a 2nd-order quasi Adams-Bashforth (AB2) time stepper (`QuasiAdamsBashforth2TimeStepper`)
on `grid`, with `tracers`, and AB2 parameter `χ`. The tendency fields `Gⁿ` and `G⁻`, usually equal to
the `prognostic_fields` that is passed as positional argument, can be specified via optional `kwargs`.

The 2nd-order quasi Adams-Bashforth timestepper steps forward the state `Uⁿ` by `Δt` via

```julia
Uⁿ⁺¹ = Uⁿ + Δt * [(3/2 + χ) * Gⁿ - (1/2 + χ) * Gⁿ⁻¹]
```

where `Uⁿ` is the state at the ``n``-th timestep, `Gⁿ` is the tendency
at the ``n``-th timestep, and `Gⁿ⁻¹` is the tendency at the previous
timestep (`G⁻`).

!!! note "First timestep"
    For the first timestep, since there are no saved tendencies from the previous timestep,
    the `QuasiAdamsBashforth2TimeStepper` performs an Euler timestep:

    ```julia
    Uⁿ⁺¹ = Uⁿ + Δt * Gⁿ
    ```

`rounding` is the round-off treatment of the tracer updates of `HydrostaticFreeSurfaceModel` (see
`Oceananigans.RoundingTreatments`), or `nothing`. `residuals` holds the residual fields of `Compensated`
rounding, and `implicit_increment` the increment of the vertically implicit solve.
"""
function QuasiAdamsBashforth2TimeStepper(grid, prognostic_fields;
                                         χ = 0.1,
                                         implicit_solver::IT = nothing,
                                         Gⁿ = map(similar, prognostic_fields),
                                         G⁻ = map(similar, prognostic_fields),
                                         rounding = nothing,
                                         residuals::E = nothing,
                                         implicit_increment::D = nothing) where {IT, E, D}

    FT = eltype(grid)
    GT = typeof(Gⁿ)
    χ  = convert(FT, χ)
    rounding = materialize_rounding(rounding, architecture(grid))
    R  = typeof(rounding)

    return QuasiAdamsBashforth2TimeStepper{FT, GT, IT, R, E, D}(χ, Gⁿ, G⁻, implicit_solver, rounding, residuals, implicit_increment)
end

reset!(timestepper::QuasiAdamsBashforth2TimeStepper) = nothing

function materialize_clock!(clock::Clock, timestepper::QuasiAdamsBashforth2TimeStepper)
    clock.last_Δt = clock.last_stage_Δt
    return nothing
end

"""
$(SIGNATURES)

Construct a `QuasiAdamsBashforth2TimeStepper` by specifying the `χ` parameter and the `rounding` treatment.
"""
QuasiAdamsBashforth2TimeStepper(; χ = 0.1, rounding = nothing) = QuasiAdamsBashforth2TimeStepper(χ, nothing, nothing, nothing, rounding, nothing, nothing)

#####
##### Time steppping
#####

"""
$(SIGNATURES)

Step forward `model` one time step `Δt` with a 2nd-order Adams-Bashforth method.
Setting `euler=true` will take a forward Euler time step.

The steps of the Quasi-Adams-Bashforth second-order (AB2) algorithm are:

1. If this is the first time step (`model.clock.iteration == 0`), call `update_state!`.
2. Advance Lagrangian particles with `X += Δt * ((3/2 + χ) * Uⁿ - (1/2 + χ) * U⁻)`, where `Uⁿ`
   is the particle velocity at the beginning of the step and `U⁻` is the particle velocity at the
   beginning of the previous step. See `substep_lagrangian_particles!`.
3. Call `ab2_step!(model, Δt, callbacks)` which:
   - Computes tendencies for all prognostic fields
   - Advances fields using AB2: `U += Δt * ((3/2 + χ) * Gⁿ - (1/2 + χ) * G⁻)`
   - Applies model-specific corrections (e.g., pressure correction for incompressibility)
4. Store the current tendencies in `G⁻` for use in the next time step.
5. Advance the clock and update the model state (fill halos, compute diagnostics).

The specific implementation of `ab2_step!` varies by model type (e.g., `NonhydrostaticModel`
includes a pressure correction step, while `HydrostaticFreeSurfaceModel` handles the
free surface and barotropic mode).
"""
function time_step!(model::AbstractModel{<:QuasiAdamsBashforth2TimeStepper}, Δt;
                    callbacks=[], euler=false)

    Δt == 0 && @warn "Δt == 0 may cause model blowup!"

    kernel_Δt = kernel_time_step(architecture(model.grid), model.grid, Δt)

    # Take an euler step if:
    #   * We detect that the time-step size has changed.
    #   * We detect that this is the "first" time-step, which means we
    #     need to take an euler step. Note that model.clock.last_Δt is
    #     initialized as Inf
    #   * The user has passed euler=true to time_step!
    euler = euler | (Δt != model.clock.last_Δt)

    maybe_prepare_first_time_step!(model, Δt, callbacks)

    # If euler, then set χ = -0.5
    minus_point_five = convert(eltype(model.grid), -0.5)
    ab2_timestepper = model.timestepper
    χ = ifelse(euler, minus_point_five, ab2_timestepper.χ)
    χ₀ = ab2_timestepper.χ # Save initial value
    ab2_timestepper.χ = χ

    cache_boundary_conditions!(model)
    substep_lagrangian_particles!(model, kernel_Δt, 1)
    ab2_step!(model, kernel_Δt, callbacks)
    cache_previous_tendencies!(model)

    tick!(model.clock, Δt)

    step_closure_prognostics!(model, kernel_Δt)
    update_state!(model, callbacks)
    update_lagrangian_particle_state!(model)

    # Return χ to initial value
    ab2_timestepper.χ = χ₀

    return nothing
end

"""
Time step fields via the 2nd-order quasi Adams-Bashforth method

    `U^{n+1} = U^n + Δt ((3/2 + χ) * G^{n} - (1/2 + χ) G^{n-1})`

"""
@kernel function _ab2_step_field!(u, Δt, χ, Gⁿ, G⁻)
    i, j, k = @index(Global, NTuple)

    FT = eltype(u)
    α = convert(FT, 3/2) + χ
    β = convert(FT, 1/2) + χ
    not_euler = χ != convert(FT, -0.5) # use to prevent corruption by leftover NaNs in G⁻

    @inbounds begin
        Gu = α * Gⁿ[i, j, k] - β * G⁻[i, j, k] * not_euler
        u[i, j, k] += Δt * Gu
    end
end

@kernel _ab2_step_field!(::FunctionField, Δt, χ, Gⁿ, G⁻) = nothing

#####
##### These functions need to be implemented by every model independently
#####

"""
$(TYPEDSIGNATURES)

Advance the model state by one Adams-Bashforth 2nd-order (AB2) time step of size `Δt`.

This is an abstract interface that must be implemented by each model type
(e.g., `NonhydrostaticModel`, `HydrostaticFreeSurfaceModel`).

The implementation should:
1. Compute tendencies for velocities and tracers
2. Advance prognostic fields using AB2: `U += Δt * ((3/2 + χ) * Gⁿ - (1/2 + χ) * G⁻)`
3. Apply any necessary corrections (e.g., pressure correction for incompressibility)

The AB2 parameter `χ` is stored in `model.timestepper.χ`. When `χ = -0.5`, the scheme
reduces to forward Euler (used for the first time step).
"""
ab2_step!(model::AbstractModel, Δt, callbacks) = error("ab2_step! not implemented for $(typeof(model))")

"""
$(TYPEDSIGNATURES)

Store the current tendencies `Gⁿ` into `G⁻` for use in the next AB2 time step.

This is an abstract interface that must be implemented by each model type.
Called after advancing the model state but before updating tendencies for the next step.
"""
cache_previous_tendencies!(model::AbstractModel) = error("cache_previous_tendencies! not implemented for $(typeof(model))")

#####
##### Show methods
#####

Base.summary(ts::QuasiAdamsBashforth2TimeStepper{FT}) where FT = string("QuasiAdamsBashforth2TimeStepper{$FT}(χ=", ts.χ, ")")

function Base.show(io::IO, ts::QuasiAdamsBashforth2TimeStepper{FT}) where FT
    print(io, "QuasiAdamsBashforth2TimeStepper{$FT}", '\n')
    print(io, "├── χ: ", ts.χ, '\n')
    print(io, "├── implicit_solver: ", isnothing(ts.implicit_solver) ? "nothing" : nameof(typeof(ts.implicit_solver)), '\n')
    print(io, "└── rounding: ", ts.rounding)
end
