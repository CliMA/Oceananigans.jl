using Oceananigans.BoundaryConditions: step_boundary_conditions!
using Oceananigans.TimeSteppers: _ab2_step_field!, implicit_step!
using Oceananigans.Utils: KernelParameters

"""
$(TYPEDSIGNATURES)

Advance `NonhydrostaticModel` by one Adams-Bashforth 2nd-order time step with pressure correction.
Dispatches to `pressure_correction_ab2_step!` which implements a predictor-corrector scheme
"""
TimeSteppers.ab2_step!(model::NonhydrostaticModel, args...) =
    pressure_correction_ab2_step!(model, args...)

"""
$(TYPEDSIGNATURES)

Implement the AB2 time step with pressure correction for `NonhydrostaticModel`.

This predictor-corrector scheme:
1. Computes tendencies `Gⁿ` for all prognostic fields
2. Advances velocities: `u* = uⁿ + Δt * AB2(Gᵤ)` (predictor step)
3. Advances tracers: `cⁿ⁺¹ = cⁿ + Δt * AB2(Gᶜ)`
4. Applies implicit vertical diffusion (if configured)
5. Solves `∇²p = ∇·u* / Δt` for pressure correction
6. Corrects velocities: `uⁿ⁺¹ = u* - Δt * ∇p` to satisfy `∇·uⁿ⁺¹ = 0`
"""
function pressure_correction_ab2_step!(model, Δt, callbacks)
    grid = model.grid

    # Compute flux bc tendencies
    compute_flux_bc_tendencies!(model)

    # Prognostic variables stepping
    χ = model.timestepper.χ
    @inline substep_velocity!(u, Gⁿ, G⁻, parameters=:xyz; exclude_periphery=true) =
        launch!(architecture(grid), grid, parameters, _ab2_step_field!, u, Δt, χ, Gⁿ, G⁻; exclude_periphery)

    @inline substep_tracer!(c, Gⁿ, G⁻)   = launch!(architecture(grid), grid, :xyz, _ab2_step_field!, c, Δt, χ, Gⁿ, G⁻)

    step_prognostic_fields!(model, substep_velocity!, substep_tracer!, Δt)

    compute_pressure_correction!(model, Δt)
    make_pressure_correction!(model, Δt)

    return nothing
end

"""
$(TYPEDSIGNATURES)

Advance the velocities of `model` with `substep_velocity!(u, Gⁿ, G⁻)` and its tracers with
`substep_tracer!(c, Gⁿ, G⁻)`, then apply implicit vertical diffusion over `implicit_Δt`.
Unrolling the loops over `Val`-wrapped field names keeps each launch type stable.
"""
function step_prognostic_fields!(model, substep_velocity!::SV, substep_tracer!::ST, implicit_Δt) where {SV, ST}
    # `SV` and `ST` force specializing on the closures, which are only passed through: otherwise,
    # when this function is not inlined, they are boxed and the calls below are dispatched dynamically
    implicit_advecting_velocities(model)
    step_velocities!(model, substep_velocity!, implicit_Δt)
    step_tracers!(model, substep_tracer!, implicit_Δt)
    step_boundary_conditions!(prognostic_fields(model), model.clock, fields(model), implicit_Δt)
    return nothing
end

function step_velocities!(model, substep_velocity!::SV, implicit_Δt) where SV
    foreach_name(model.velocities) do _, val_name
        step_velocity!(model, substep_velocity!, implicit_Δt, val_name)
    end
    step_surface_w!(model, model.free_surface, substep_velocity!)
    return nothing
end

step_surface_w!(model, ::Nothing, substep_velocity!) = nothing

# `w` is also prognostic at a free surface, which is on the periphery and outside `:xyz`
function step_surface_w!(model, free_surface, substep_velocity!::SV) where SV
    Nx, Ny, Nz = size(model.grid)
    substep_velocity!(model.velocities.w, model.timestepper.Gⁿ.w, model.timestepper.G⁻.w,
                      KernelParameters(1:Nx, 1:Ny, Nz+1:Nz+1); exclude_periphery=false)
    return nothing
end

function step_tracers!(model, substep_tracer!::ST, implicit_Δt) where ST
    foreach_name(model.tracers) do val_tracer_index, val_name
        step_tracer!(model, substep_tracer!, implicit_Δt, val_tracer_index, val_name)
    end
    return nothing
end

# `fields(model)` and `advecting_velocities(model)` are rebuilt for every field below:
# passing the tuples down to each call allocates

@inline function step_velocity!(model, substep_velocity!, implicit_Δt, ::Val{name}) where name
    u  = model.velocities[name]
    Gⁿ = model.timestepper.Gⁿ[name]
    G⁻ = model.timestepper.G⁻[name]
    substep_velocity!(u, Gⁿ, G⁻)

    implicit_step!(u,
                   model.timestepper.implicit_solver,
                   model.closure,
                   model.closure_fields,
                   nothing,
                   model.clock,
                   fields(model),
                   implicit_Δt,
                   model.advection.momentum,
                   advecting_velocities(model),
                   nothing,
                   model.forcing[name])

    return nothing
end

@inline function step_tracer!(model, substep_tracer!, implicit_Δt, ::Val{tracer_index}, ::Val{name}) where {tracer_index, name}
    c  = model.tracers[name]
    Gⁿ = model.timestepper.Gⁿ[name]
    G⁻ = model.timestepper.G⁻[name]
    substep_tracer!(c, Gⁿ, G⁻)

    implicit_step!(c,
                   model.timestepper.implicit_solver,
                   model.closure,
                   model.closure_fields,
                   Val(tracer_index),
                   model.clock,
                   fields(model),
                   implicit_Δt,
                   model.advection[name],
                   advecting_velocities(model),
                   nothing,
                   model.forcing[name])

    return nothing
end
