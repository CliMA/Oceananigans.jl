using Oceananigans: UpdateStateCallsite
using Oceananigans.Advection: update_adaptive_timesteps!, update_bounds_preserving_limiters!
using Oceananigans.Biogeochemistry: update_biogeochemical_state!
using Oceananigans.BoundaryConditions: fill_halo_regions!, update_boundary_conditions!
using Oceananigans.BuoyancyFormulations: compute_buoyancy_gradients!
using Oceananigans.Coriolis: compute_coriolis_prognostic_tendencies!, step_coriolis_prognostics!
using Oceananigans.Fields: compute!
using Oceananigans.Forcings: compute_forcing!
using Oceananigans.Grids: horizontally_extended_interior_kernel_parameters, horizontally_extended_surface_kernel_parameters,
                          volume_kernel_parameters
using Oceananigans.ImmersedBoundaries: mask_immersed_field!
using Oceananigans.Models: update_model_field_time_series!
using Oceananigans.Models.NonhydrostaticModels: update_hydrostatic_pressure!
using Oceananigans.StokesDrifts: compute_stokes_drift!
using Oceananigans.TurbulenceClosures: compute_closure_fields!, step_closure_prognostics!

compute_auxiliary_fields!(auxiliary_fields) = Tuple(compute!(a) for a in auxiliary_fields)

# Note: see single_column_model_mode.jl for a "reduced" version of update_state! for
# single column models.

"""
    update_state!(model::HydrostaticFreeSurfaceModel, callbacks=[])

Update the model state to be consistent with the current prognostic fields.

This function performs the following steps:
1. Mask immersed boundary regions (set field values to zero in solid regions)
2. Update time-dependent field boundary conditions
3. Fill halo regions for tracers
4. Compute diagnostic quantities:
   - Buoyancy gradients (for turbulence closures)
   - Vertical velocity `w` from continuity equation
   - Hydrostatic pressure `pHY′`
   - Closure fields
5. Fill local halos for closure fields and pressure
6. Execute any callbacks registered for `UpdateStateCallsite`
7. Update biogeochemical state

Note: Halo regions for free surface fields are filled separately after the barotropic step,
while for velocities they are filled in the time-stepping function.
"""
TimeSteppers.update_state!(model::HydrostaticFreeSurfaceModel, callbacks=[]) = update_state!(model, model.grid, callbacks)

function TimeSteppers.update_state!(model::HydrostaticFreeSurfaceModel, grid, callbacks;
                                    vertical_coordinate = model.vertical_coordinate)

    arch = architecture(grid)

    @apply_regionally begin
        mask_immersed_field!(model.tracers)
        update_model_field_time_series!(model, model.clock)
        compute_forcing!(model.forcing)
        update_boundary_conditions!(fields(model), model)
    end

    tracers = model.tracers

    # Diagnostic Stokes drift fields (wˢ and ∂t wˢ of a FieldStokesDrift); no-op otherwise
    compute_stokes_drift!(model.stokes_drift, grid)

    # Fill the halos of the prognostic fields. Note that the halos of the
    # free-surface variables and the horizontal velocities
    # are filled within the time-stepping after the state evolution.
    fill_halo_regions!(tracers, model.clock, fields(model); async=true)

    # Compute diagnostic quantities
    @apply_regionally begin
        volume_params = volume_kernel_parameters(grid)
        p_params = horizontally_extended_surface_kernel_parameters(grid)
        κ_params = horizontally_extended_interior_kernel_parameters(grid)
        compute_buoyancy_gradients!(model.buoyancy, grid, tracers, parameters=volume_params)
        w_params = vertical_velocity_kernel_parameters(grid, vertical_coordinate)
        update_vertical_velocities!(model.velocities, vertical_coordinate, grid, model, parameters=w_params)
        fill_vertical_velocity_halos!(model.velocities.w, grid, vertical_coordinate, model)
        update_hydrostatic_pressure!(model.pressure.pHY′, arch, grid, model.buoyancy, model.tracers, model.pressure.top_pressure,
                                     model.stokes_drift, model.velocities, model.clock.time, parameters=p_params)
        compute_closure_fields!(model.closure_fields, model.closure, model, parameters=κ_params)
    end

    # Fill only local halos for diagnostic quantities since the parameters used
    # above include regions inside the (horizontal) halos.
    fill_halo_regions!(model.closure_fields; only_local_halos=true)
    fill_halo_regions!(model.pressure.pHY′; only_local_halos=true)

    [callback(model) for callback in callbacks if callback.callsite isa UpdateStateCallsite]

    update_biogeochemical_state!(model.biogeochemistry, model)

    # A split Runge-Kutta substep computes the momentum tendencies, and then refreshes the bounds-preserving limiters
    # that read the tracer halos, when it starts. The choice is made outside `@apply_regionally`, which does not
    # distribute the calls of a short-circuit expression over the regions.
    if model.timestepper isa SplitRungeKuttaTimeStepper
        @apply_regionally begin
            update_adaptive_timesteps!(model.advection, model)
            compute_coriolis_prognostic_tendencies!(model.coriolis, model)
        end
    else
        @apply_regionally begin
            update_adaptive_timesteps!(model.advection, model)
            compute_momentum_tendencies!(model, callbacks)
            compute_coriolis_prognostic_tendencies!(model.coriolis, model)

            # The bounds-preserving limiters read the tracer halos, which are synchronized
            # when the momentum tendencies are completed.
            update_bounds_preserving_limiters!(model.advection, model)
        end
    end

    return nothing
end

# The restored grid velocity ∂t_σ depends on free-surface forcing that may have changed since the checkpoint, so it is kept
TimeSteppers.update_restored_state!(model::HydrostaticFreeSurfaceModel) =
    update_state!(model, model.grid, []; vertical_coordinate=nothing)

"""
$(TYPEDSIGNATURES)

Set velocity field values to zero in immersed (solid) regions of the grid.
"""
function mask_immersed_horizontal_velocities!(velocities)
    mask_immersed_field!(velocities.u)
    mask_immersed_field!(velocities.v)
    return nothing
end

TurbulenceClosures.tracer_advecting_velocities(model::HydrostaticFreeSurfaceModel, val_tracer_name::Val{tracer_name}) where tracer_name =
    tracer_advecting_velocities(model.transport_velocities, model.biogeochemistry, model.closure,
                                model.closure_fields, model.forcing[tracer_name], val_tracer_name)

function TurbulenceClosures.step_closure_prognostics!(model::HydrostaticFreeSurfaceModel, Δt::Number)
    step_closure_prognostics!(model.closure_fields, model.closure, model, Δt)
    step_coriolis_prognostics!(model.coriolis, model, Δt)
    return nothing
end
