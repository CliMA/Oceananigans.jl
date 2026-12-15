using Oceananigans.Operators: ε⁰, ε⁻, εⁿ, σ⁻¹ⁿ, σⁿ, ∂t_σ
using Oceananigans.RoundingTreatments: Compensated, RoundToNearest, rounded_add!, rounding_key
using Oceananigans.TimeSteppers: _ab2_step_field!, implicit_step!

#####
##### Step everything
#####

"""
$(TYPEDSIGNATURES)

Advance `HydrostaticFreeSurfaceModel` by one Adams-Bashforth 2nd-order time step.

Dispatches to the appropriate method based on the free surface type (explicit or implicit).
"""
TimeSteppers.ab2_step!(model::HydrostaticFreeSurfaceModel, Δt, callbacks) =
    hydrostatic_ab2_step!(model, model.free_surface, model.grid, Δt, callbacks)

"""
$(TYPEDSIGNATURES)

The Adams-Bashforth 2nd-order time step for `HydrostaticFreeSurfaceModel` with explicit free surfaces
(`ExplicitFreeSurface` or `SplitExplicitFreeSurface`).

The order of operations for explicit free surfaces is:
1. Compute momentum flux boundary conditions (3D tendencies are computed in `update_state!`)
2. Advance the free surface (barotropic step)
3. Compute transport velocities for tracer advection
4. Compute tracer tendencies and execute the `TracerTendencyCallsite` callbacks
5. Advance grid scaling (for z-star coordinates)
6. Advance velocities using AB2
7. Correct barotropic mode
8. Step open boundary conditions of the corrected velocities and correct the radiated boundary columns
9. Advance tracers using AB2
"""
function hydrostatic_ab2_step!(model, free_surface, grid, Δt, callbacks)
    FT = eltype(grid)
    χ  = convert(FT, model.timestepper.χ)

    @apply_regionally begin
        update_transport_velocities!(model.transport_velocities, model.velocities, model.free_surface)

        compute_momentum_flux_bcs!(model)
        ab2_step_velocities!(model.velocities, model, Δt, χ)
        mask_immersed_horizontal_velocities!(model.velocities)
    end

    # Advance the free surface with the change the column actually underwent, boundary drain included
    compute_free_surface_tendency!(grid, model, model.free_surface, Δt)
    step_free_surface!(model.free_surface, model, model.timestepper, Δt)

    @apply_regionally compute_transport_velocities!(model, model.free_surface)

    # Mask and fill velocity halos
    u, v, _ = model.velocities
    fill_halo_regions!((u, v), model.clock, fields(model); async=true)

    # Computing tracer tendencies
    @apply_regionally compute_tracer_tendencies!(model)
    execute_tracer_tendency_callbacks!(model, callbacks)

    @apply_regionally begin
        # Advance grid
        ab2_step_grid!(model.grid, model, model.vertical_coordinate, Δt, χ)

        # Correct the barotropic mode and advance tracers
        correct_barotropic_mode!(model, Δt)

        # Open boundaries see the corrected velocity, which the interior keeps
        step_boundary_conditions!((u, v), model.clock, fields(model), Δt)

        # Bring the radiated boundary columns back onto the barotropic transport
        correct_radiating_boundary_columns!(model, free_surface)
        ab2_step_tracers!(model.tracers, model, Δt, χ)
    end

    return nothing
end

"""
$(TYPEDSIGNATURES)

The Adams-Bashforth 2nd-order time step for `HydrostaticFreeSurfaceModel` with `ImplicitFreeSurface`.

For implicit free surfaces, a predictor-corrector approach is used:
1. Advance velocities using AB2 (predictor step)
2. Enforce targeted open boundary transports on the predictor velocity
3. Solve implicit free surface equation
4. Correct velocities for the updated barotropic pressure gradient
5. Compute tracer tendencies and execute the `TracerTendencyCallsite` callbacks
6. Advance grid scaling (for z-star coordinates)
7. Advance tracers using AB2
"""
function hydrostatic_ab2_step!(model, free_surface::ImplicitFreeSurface, grid, Δt, callbacks)
    FT = eltype(grid)
    χ  = convert(FT, model.timestepper.χ)

    u, v, _ = model.velocities

    @apply_regionally begin
        update_transport_velocities!(model.transport_velocities, model.velocities, model.free_surface)

        # Computing tendencies...
        compute_momentum_flux_bcs!(model)

        # Finally Substep! Advance grid, tracers, (predictor) momentum
        ab2_step_velocities!(model.velocities, model, Δt, χ)
        step_boundary_conditions!((u, v), model.clock, fields(model), Δt)
    end

    # Enforce targeted open boundary transports on the predictor velocity, before the
    # free-surface solve, so the implicit free surface is solved consistently with the
    # prescribed boundary transport.
    @apply_regionally enforce_targeted_open_boundary_transport!(model, model.boundary_transport)

    # Advancing free surface in preparation for the correction step
    step_free_surface!(model.free_surface, model, model.timestepper, Δt)

    @apply_regionally begin
        correct_barotropic_mode!(model, Δt)
        mask_immersed_horizontal_velocities!(model.velocities)
    end

    fill_halo_regions!((u, v), model.clock, fields(model))

    @apply_regionally begin
        compute_transport_velocities!(model, free_surface)
        compute_tracer_tendencies!(model)
    end
    execute_tracer_tendency_callbacks!(model, callbacks)

    @apply_regionally begin
        # Advance grid (z-star scaling)
        ab2_step_grid!(model.grid, model, model.vertical_coordinate, Δt, χ)

        # Finally step tracers
        ab2_step_tracers!(model.tracers, model, Δt, χ)
    end

    return nothing
end

#####
##### Step grid
#####

"""
$(TYPEDSIGNATURES)

Update grid scaling factors during an AB2 time step.

Fallback method that does nothing. Extended for `ZStarCoordinate` to update
the vertical grid spacing based on the new free surface height.
"""
ab2_step_grid!(grid, model, ::ZCoordinate, Δt, χ) = nothing

#####
##### Step velocities
#####

"""
$(TYPEDSIGNATURES)

Advance horizontal velocities `u` and `v` using the AB2 scheme.

Velocities are updated as: `u += Δt * ((3/2 + χ) * Gⁿ - (1/2 + χ) * G⁻)`.

If an implicit solver is configured, implicit vertical diffusion is applied after the explicit step.
"""
function ab2_step_velocities!(velocities, model, Δt, χ)
    ab2_step_velocity!(model, Δt, χ, Val(:u))
    ab2_step_velocity!(model, Δt, χ, Val(:v))

    ηⁿ = displacement(model.free_surface)
    add_barotropic_acceleration!(velocities, model.grid, model.free_surface, ηⁿ, Δt)
    implicit_ab2_step_velocity!(model, Δt, Val(:u))
    implicit_ab2_step_velocity!(model, Δt, Val(:v))
    add_barotropic_acceleration!(velocities, model.grid, model.free_surface, ηⁿ, -Δt)

    return nothing
end

@inline function ab2_step_velocity!(model, Δt, χ, ::Val{name}) where name
    Gⁿ = model.timestepper.Gⁿ[name]
    G⁻ = model.timestepper.G⁻[name]
    velocity_field = model.velocities[name]

    launch!(model.architecture, model.grid, :xyz,
            _ab2_step_field!, velocity_field, Δt, χ, Gⁿ, G⁻; exclude_periphery=true)

    return nothing
end

@inline function implicit_ab2_step_velocity!(model, Δt, ::Val{name}) where name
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

const EmptyNamedTuple = NamedTuple{(),Tuple{}}

@inline hasclosure(closure, ::Type{ClosureType}) where ClosureType = closure isa ClosureType
@inline hasclosure(closure_tuple::Tuple, ::Type{ClosureType}) where ClosureType = any(map(c -> hasclosure(c, ClosureType), closure_tuple))

ab2_step_tracers!(::EmptyNamedTuple, model, Δt, χ) = nothing

"""
$(TYPEDSIGNATURES)

Advance tracer fields using the AB2 scheme.

For mutable vertical coordinates (z-star), the evolved quantity is `σ * c` where `σ = 1 + ε` is
the grid stretching factor. The update accounts for the change in `ε` between time steps.

If CATKE or TD closures are active, their prognostic tracers (`e`, `ϵ`) are skipped
as they are handled separately. Implicit vertical diffusion is applied if configured.

With a `rounding` treatment in the time stepper, the explicit and the implicit increments
are added to the tracer with `rounded_add!`.
"""
function ab2_step_tracers!(tracers, model, Δt, χ)
    foreach_name(tracers) do val_tracer_index, val_tracer_name
        ab2_step_tracer!(model, Δt, χ, val_tracer_index, val_tracer_name)
    end
    step_boundary_conditions!(tracers, model.clock, fields(model), Δt)
    return nothing
end

@inline function ab2_step_tracer!(model, Δt, χ, ::Val{tracer_index}, ::Val{tracer_name}) where {tracer_index, tracer_name}
    closure = model.closure
    skip = (hasclosure(closure, FlavorOfCATKE) && tracer_name == :e) ||
           (hasclosure(closure, FlavorOfTD) && (tracer_name == :ϵ || tracer_name == :e))
    skip && return nothing

    Gⁿ = model.timestepper.Gⁿ[tracer_name]
    G⁻ = model.timestepper.G⁻[tracer_name]
    tracer_field = model.tracers[tracer_name]
    grid = model.grid

    rounding  = model.timestepper.rounding
    residual  = tracer_residual(model.timestepper.residuals, tracer_name)
    iteration = model.clock.iteration
    key       = rounding_key(rounding, iteration, 1, tracer_index)

    launch!(architecture(grid), grid, :xyz, _ab2_step_tracer_field!, tracer_field, grid, Δt, χ, Gⁿ, G⁻, rounding, key, residual)

    # The adaptive implicit advection must see the same total velocity as the explicit flux, drift included
    @inbounds c_advection = model.advection[tracer_name]
    c_velocities = tracer_advecting_velocities(model.transport_velocities, model.biogeochemistry, closure,
                                               model.closure_fields, model.forcing[tracer_name], Val(tracer_name))

    implicit_step!(tracer_field,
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
                   key = rounding_key(rounding, iteration, 2, tracer_index),
                   increment = model.timestepper.implicit_increment)
    return nothing
end

@inline tracer_residual(::Nothing, tracer_name) = nothing
@inline tracer_residual(residuals, tracer_name) = residuals[tracer_name]

#####
##### Tracer update in mutable vertical coordinates
#####

# σθ is the evolved quantity, with σ = 1 + ε: θⁿ⁺¹ = θⁿ + (Δt ∂t(σθ) - (εⁿ⁺¹ - εⁿ) θⁿ) / σⁿ⁺¹
@kernel function _ab2_step_tracer_field!(θ, grid, Δt, χ, Gⁿ, G⁻, rounding, key, residual)
    i, j, k = @index(Global, NTuple)

    FT = eltype(χ)
    α = 3*one(FT)/2 + χ
    β = 1*one(FT)/2 + χ

    σ⁻¹ᶜᶜⁿ = σ⁻¹ⁿ(i, j, k, grid, Center(), Center(), Center())
    δε = εⁿ(i, j, k, grid, Center(), Center(), Center()) - ε⁻(i, j, k, grid, Center(), Center(), Center())

    @inbounds begin
        ∂t_σθ = α * Gⁿ[i, j, k] - β * G⁻[i, j, k]
        Δθ = (Δt * ∂t_σθ - δε * θ[i, j, k]) * σ⁻¹ᶜᶜⁿ
        θ[i, j, k] = rounded_add!(residual, rounding, θ[i, j, k], Δθ, i, j, k, key)
    end
end
