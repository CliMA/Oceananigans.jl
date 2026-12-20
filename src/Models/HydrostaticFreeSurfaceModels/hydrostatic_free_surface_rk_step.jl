using Oceananigans.Advection: implicit_advection_diagonal, implicit_advection_lower_diagonal, implicit_advection_upper_diagonal
using Oceananigans.ImmersedBoundaries: MutableGridOfSomeKind, peripheral_node
using Oceananigans.TimeSteppers: cache_current_fields!, implicit_step!, rk_substep!

"""
$(TYPEDSIGNATURES)

Perform a single split Runge-Kutta substep for `HydrostaticFreeSurfaceModel`.

Dispatches to the appropriate method based on the free surface type (explicit or implicit).
The substep advances the state from the cached initial fields `Ψ⁻` using: `U = Ψ⁻ + Δτ * Gⁿ`.
"""
TimeSteppers.rk_substep!(model::HydrostaticFreeSurfaceModel, Δτ, callbacks) =
    rk_substep!(model, model.free_surface, model.grid, Δτ, callbacks)

"""
$(TYPEDSIGNATURES)

Split Runge-Kutta substep for `HydrostaticFreeSurfaceModel` with explicit free surfaces
(`ExplicitFreeSurface` or `SplitExplicitFreeSurface`).

The order of operations for explicit free surfaces is:
1. Compute momentum tendencies (baroclinic)
2. Advance the free surface (barotropic step)
3. Compute transport velocities for tracer advection
4. Compute tracer tendencies and execute the `TracerTendencyCallsite` callbacks
5. Advance grid scaling (for z-star coordinates)
6. Advance velocities
7. Correct barotropic mode to reconcile baroclinic and barotropic velocities
8. Step open boundary conditions of the corrected velocities and correct the radiated boundary columns
9. Advance tracers
"""
@inline function TimeSteppers.rk_substep!(model, free_surface, grid, Δτ, callbacks)
    @apply_regionally begin
        update_transport_velocities!(model.transport_velocities, model.velocities, free_surface)

        compute_momentum_flux_bcs!(model)
        rk_substep_velocities!(model.velocities, model, Δτ)
        mask_immersed_horizontal_velocities!(model.velocities)
    end

    # Advance the free surface with the change the column actually underwent, boundary drain included
    compute_free_surface_tendency!(grid, model, free_surface, Δτ)
    step_free_surface!(free_surface, model, model.timestepper, Δτ)

    @apply_regionally compute_transport_velocities!(model, free_surface)

    u, v, _ = model.velocities
    fill_halo_regions!((u, v), model.clock, fields(model); async=true)

    @apply_regionally compute_tracer_tendencies!(model)
    execute_tracer_tendency_callbacks!(model, callbacks)

    @apply_regionally begin
        # The barotropic correction integrates over the column, so it must follow the grid update
        rk_substep_grid!(grid, model, model.vertical_coordinate, Δτ)

        correct_barotropic_mode!(model, Δτ)

        # Open boundaries see the corrected velocity, which the interior keeps
        step_boundary_conditions!((u, v), model.clock, fields(model), Δτ)

        # Bring the radiated boundary columns back onto the barotropic transport
        correct_radiating_boundary_columns!(model, free_surface)
        rk_substep_tracers!(model.tracers, model, Δτ)
    end

    return nothing
end
"""
$(TYPEDSIGNATURES)

Split Runge-Kutta substep for `HydrostaticFreeSurfaceModel` with `ImplicitFreeSurface`.

For implicit free surfaces, a predictor-corrector approach is used:
1. Advance velocities (predictor step, ignoring free surface)
2. Enforce targeted open boundary transports on the predictor velocity
3. Solve implicit free surface equation
4. Correct velocities for the updated barotropic pressure gradient
5. Compute tracer tendencies and execute the `TracerTendencyCallsite` callbacks
6. Advance grid scaling (for z-star coordinates)
7. Advance tracers
"""
@inline function TimeSteppers.rk_substep!(model, free_surface::ImplicitFreeSurface, grid, Δτ, callbacks)

    u, v, _ = model.velocities

    @apply_regionally begin
        update_transport_velocities!(model.transport_velocities, model.velocities, free_surface)

        # Computing tendencies...
        compute_momentum_flux_bcs!(model)

        # Finally Substep! Advance grid, tracers, (predictor) momentum
        rk_substep_velocities!(model.velocities, model, Δτ)
        step_boundary_conditions!((u, v), model.clock, fields(model), Δτ)
    end

    # Enforce targeted open boundary transports on the predictor velocity, before the
    # free-surface solve, so the implicit free surface is solved consistently with the
    # prescribed boundary transport.
    @apply_regionally enforce_targeted_open_boundary_transport!(model, model.boundary_transport)

    # Advancing free surface in preparation for the correction step
    step_free_surface!(free_surface, model, model.timestepper, Δτ)

    @apply_regionally begin
        correct_barotropic_mode!(model, Δτ)
        mask_immersed_horizontal_velocities!(model.velocities)
    end

    # Fill velocity halos
    fill_halo_regions!((u, v), model.clock, fields(model))

    @apply_regionally begin
        compute_transport_velocities!(model, free_surface)
        compute_tracer_tendencies!(model)
    end
    execute_tracer_tendency_callbacks!(model, callbacks)

    @apply_regionally begin
        # Advance grid (z-star scaling)
        rk_substep_grid!(model.grid, model, model.vertical_coordinate, Δτ)

        # Finally step tracers
        rk_substep_tracers!(model.tracers, model, Δτ)
    end

    return nothing
end

#####
##### Step grid
#####

"""
$(TYPEDSIGNATURES)

Update grid scaling factors during a split Runge-Kutta substep.

Fallback method that does nothing. Extended for `ZStarCoordinate` to update
the vertical grid spacing based on the new free surface height.
"""
rk_substep_grid!(grid, model, ::ZCoordinate, Δt) = nothing

#####
##### Step Velocities
#####

"""
$(TYPEDSIGNATURES)

Advance horizontal velocities `u` and `v` during a split Runge-Kutta substep.

Velocities are updated as: `uⁿ⁺¹ = u⁰ + Δτ * Gᵤ` where `u⁰` is the cached initial state
stored in `model.timestepper.Ψ⁻` and `Gᵤ` is the current tendency in `model.timestepper.Gⁿ`.

If an implicit solver is configured, implicit vertical diffusion is applied after the explicit step.
"""
function rk_substep_velocities!(velocities, model, Δt)
    rk_substep_velocity!(velocities, model, Δt, Val(:u))
    rk_substep_velocity!(velocities, model, Δt, Val(:v))

    ηⁿ = get(model.timestepper.Ψ⁻, :η, nothing)
    add_barotropic_acceleration!(velocities, model.grid, model.free_surface, ηⁿ, Δt)
    implicit_substep_velocity!(model, Δt, Val(:u))
    implicit_substep_velocity!(model, Δt, Val(:v))
    add_barotropic_acceleration!(velocities, model.grid, model.free_surface, ηⁿ, -Δt)

    return nothing
end

@inline function rk_substep_velocity!(velocities, model, Δt, ::Val{name}) where name
    grid = model.grid

    Gⁿ = model.timestepper.Gⁿ[name]
    Ψ⁻ = model.timestepper.Ψ⁻[name]
    velocity_field = velocities[name]

    launch!(architecture(grid), grid, :xyz,
            _rk_substep_field!, velocity_field, Δt, Gⁿ, Ψ⁻; exclude_periphery=true)

    return nothing
end

@inline function implicit_substep_velocity!(model, Δt, ::Val{name}) where name
    velocity_field = model.velocities[name]

    implicit_step!(velocity_field,
                   model.timestepper.implicit_solver,
                   model.closure,
                   model.closure_fields,
                   nothing,
                   model.clock,
                   fields(model),
                   Δt,
                   model.advection.momentum,
                   model.velocities,
                   nothing,
                   model.forcing[name])
    return nothing
end

#####
##### Step Tracers
#####

rk_substep_tracers!(::EmptyNamedTuple, model, Δt) = nothing

"""
$(TYPEDSIGNATURES)

Advance tracer fields during a split Runge-Kutta substep.

For mutable vertical coordinates (z-star), tracers are evolved accounting for the
grid stretching factor `σ = 1 + ε`: the cached quantity is `c⁰` and the update is
`c = c⁰ + (Δτ * Gᶜ - (εⁿ - ε⁰) * c⁰) / σⁿ` where `ε⁰` is the stretching perturbation at the beginning of the step.

If CATKE closure is active, the TKE tracer `e` is skipped (handled separately).
Implicit vertical diffusion is applied after the explicit step if configured.

With a `rounding` treatment in the time stepper, the explicit and the implicit increments
are added to the tracer with `rounded_add!`.
"""
function rk_substep_tracers!(tracers, model, Δt)
    # Every stage restarts from the state at tⁿ, and so from the residuals of that state
    copy_residuals!(model.timestepper.residuals, model.timestepper.residuals⁻)

    foreach_name(tracers) do val_tracer_index, val_tracer_name
        rk_substep_tracer!(model, Δt, val_tracer_index, val_tracer_name)
    end
    step_boundary_conditions!(tracers, model.clock, fields(model), Δt)
    return nothing
end

@inline function rk_substep_tracer!(model, Δt, ::Val{tracer_index}, ::Val{tracer_name}) where {tracer_index, tracer_name}
    closure = model.closure
    (hasclosure(closure, FlavorOfCATKE) && tracer_name == :e) && return nothing

    grid = model.grid

    Gⁿ = model.timestepper.Gⁿ[tracer_name]
    Ψ⁻ = model.timestepper.Ψ⁻[tracer_name]
    c  = model.tracers[tracer_name]

    stage     = model.clock.stage
    rounding  = model.timestepper.rounding
    residual  = tracer_residual(model.timestepper.residuals, tracer_name)
    iteration = model.clock.iteration
    key       = rounding_key(rounding, iteration, 2stage - 1, tracer_index)

    # The adaptive implicit advection must see the same total velocity as the explicit flux, drift included
    @inbounds c_advection = model.advection[tracer_name]
    c_velocities = tracer_advecting_velocities(model.transport_velocities, model.biogeochemistry, closure,
                                               model.closure_fields, model.forcing[tracer_name], Val(tracer_name))

    advected_residual = cell_relative_residual(model.timestepper, residual, c_velocities, model.transport_velocities)

    launch!(architecture(grid), grid, :xyz,
            _rk_substep_tracer_field!, c, grid, Δt, Gⁿ, Ψ⁻, rounding, key, residual,
            advected_residual, c_advection, c_velocities.w)

    implicit_step!(c,
                   model.timestepper.implicit_solver,
                   closure,
                   model.closure_fields,
                   Val(tracer_index),
                   model.clock,
                   fields(model),
                   Δt,
                   c_advection,
                   c_velocities,
                   nothing,
                   model.forcing[tracer_name];
                   rounding, residual,
                   key = rounding_key(rounding, iteration, 2stage, tracer_index),
                   increment = model.timestepper.implicit_increment)
    return nothing
end

#####
##### Tracer update in mutable vertical coordinates
#####

# Velocity evolution kernel
@kernel function _rk_substep_field!(field, Δt, Gⁿ, Ψ⁻)
    i, j, k = @index(Global, NTuple)
    @inbounds field[i, j, k] = Ψ⁻[i, j, k] + Δt * Gⁿ[i, j, k]
end

# σc is the evolved quantity, with σ = 1 + ε, so tracer fields need to be evolved
# accounting for the stretching perturbations of the new stage and of the beginning of the step.
@kernel function _rk_substep_tracer_field!(c, grid, Δt, Gⁿ, c⁻, rounding, key, residual, advected_residual, advection, w)
    i, j, k = @index(Global, NTuple)
    σ⁻¹ᶜᶜⁿ = σ⁻¹ⁿ(i, j, k, grid, Center(), Center(), Center())
    δε = εⁿ(i, j, k, grid, Center(), Center(), Center()) - ε⁰(i, j, k, grid, Center(), Center(), Center())
    @inbounds begin
        Δc = Δt * Gⁿ[i, j, k] * σ⁻¹ᶜᶜⁿ + volume_change_increment(i, j, k, grid, advected_residual, c, c⁻, δε, σ⁻¹ᶜᶜⁿ, advection, w, Δt)
        c[i, j, k] = rounded_add!(residual, rounding, c⁻[i, j, k], Δc, i, j, k, key)
    end
end

# What the change δε of the cell volume over the stage does to a tracer whose tendency holds the flux form of
# advection, 𝛁⋅(𝐯 c): the tracer of the start of the step is diluted
@inline volume_change_increment(i, j, k, grid, ::Nothing, c, c⁻, δε, σ⁻¹, advection, w, Δt) = @inbounds - δε * c⁻[i, j, k] * σ⁻¹

# With advection relative to the cell, the tendency holds 𝛁⋅(𝐯 c) - c 𝛁⋅𝐯 for the tracer `c` of the stage. The
# explicit transports diverge by what changes the cell volume less what the implicit vertical advection carries,
# whose tridiagonal coefficients sum to `d`, so `- c 𝛁⋅𝐯` adds `(δε / σ + d) c` and only differences of the tracer are
# multiplied by δε. `d` is zero where the vertical advection is explicit.
@inline function volume_change_increment(i, j, k, grid, advected_residual, c, c⁻, δε, σ⁻¹, advection, w, Δt)
    ℓ = Center()
    d = (implicit_advection_upper_diagonal(i, j, k,   grid, advection, w, Δt, ℓ, ℓ, ℓ) +
         implicit_advection_lower_diagonal(i, j, k-1, grid, advection, w, Δt, ℓ, ℓ, ℓ) +
         implicit_advection_diagonal(i, j, k, grid, advection, w, Δt, ℓ, ℓ, ℓ))

    return @inbounds δε * (c[i, j, k] - c⁻[i, j, k]) * σ⁻¹ + d * c[i, j, k]
end
