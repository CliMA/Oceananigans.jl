using Oceananigans.BoundaryConditions: BoundaryConditions, _unwrap_for_gpu
using Oceananigans.Grids: Center, Face
using Oceananigans.Operators: Δz⁻¹ᶜᶜᶜ, Δz⁻¹ᶜᶜᶠ, Δz⁻¹ᶠᶜᶠ, Δz⁻¹ᶜᶠᶠ, Az_qᶜᶜᶠ, Azᶜᶜᶠ, ℑxᶠᵃᵃ, ℑyᵃᶠᵃ
using Oceananigans.Operators: Az⁻¹ᶜᶜᶜ, Az⁻¹ᶠᶜᶠ, Az⁻¹ᶜᶠᶠ
using Oceananigans.TimeSteppers: SplitRungeKuttaTimeStepper, SSPRungeKutta3TimeStepper, RungeKutta3TimeStepper
using Oceananigans.Utils: foreach_name

const AVID = AdaptiveVerticallyImplicitDiscretization

#####
##### Explicit velocity scaling
#####
##### The explicit vertical velocity is wᵉ = w / f(α, cfl) where
##### f = max(1, α / cfl) and α = |w| * Δt / Δz.
##### This ensures the explicit CFL is always ≤ cfl.
#####

@inline explicit_velocity_scaleᶜᶜᶠ(i, j, k, grid, args...) = one(grid)
@inline explicit_velocity_scaleᶠᶜᶠ(i, j, k, grid, args...) = one(grid)
@inline explicit_velocity_scaleᶜᶠᶠ(i, j, k, grid, args...) = one(grid)
@inline explicit_velocity_scaleᶜᶜᶜ(i, j, k, grid, args...) = one(grid)

# Scale factor: min(1, cfl * Δz / (|w| * Δt))
# When |w| * Δt / Δz ≤ cfl: scale = 1 (fully explicit)
# When |w| * Δt / Δz > cfl: scale = cfl * Δz / (|w| * Δt) < 1
@inline function explicit_velocity_scaleᶜᶜᶠ(i, j, k, grid, scheme, td::AVID, W)
    Δt = _unwrap_for_gpu(td.Δt)
    Δz⁻¹ = Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
    w  = @inbounds W[i, j, k]
    α  = abs(w) * Δt * Δz⁻¹
    return ifelse(α > td.cfl, td.cfl / α, one(α))
end

# Average transport instead of velocity like in the implicit part
@inline function explicit_velocity_scaleᶠᶜᶠ(i, j, k, grid, scheme, td::AVID, W)
    Δt = _unwrap_for_gpu(td.Δt)
    Δz⁻¹ = Δz⁻¹ᶠᶜᶠ(i, j, k, grid)
    w  = symmetric_interpolate_xᶠᶜᶠ(i, j, k, grid, scheme, Az_qᶜᶜᶠ, W) * Az⁻¹ᶠᶜᶠ(i, j, k, grid)
    α  = abs(w) * Δt * Δz⁻¹
    return ifelse(α > td.cfl, td.cfl / α, one(α))
end

@inline function explicit_velocity_scaleᶜᶠᶠ(i, j, k, grid, scheme, td::AVID, W)
    Δt = _unwrap_for_gpu(td.Δt)
    Δz⁻¹ = Δz⁻¹ᶜᶠᶠ(i, j, k, grid)
    w  = symmetric_interpolate_yᶜᶠᶠ(i, j, k, grid, scheme, Az_qᶜᶜᶠ, W) * Az⁻¹ᶜᶠᶠ(i, j, k, grid)
    α  = abs(w) * Δt * Δz⁻¹
    return ifelse(α > td.cfl, td.cfl / α, one(α))
end

@inline function explicit_velocity_scaleᶜᶜᶜ(i, j, k, grid, scheme, td::AVID, W)
    Δt = _unwrap_for_gpu(td.Δt)
    Δz⁻¹ = Δz⁻¹ᶜᶜᶜ(i, j, k, grid)
    w  = symmetric_interpolate_zᶜᶜᶜ(i, j, k, grid, scheme, W)
    α  = abs(w) * Δt * Δz⁻¹
    return ifelse(α > td.cfl, td.cfl / α, one(α))
end

#####
##### Flux dispatch, use scaled w velocities for explicit fluxes
#####

# Horizontal advection is fully explicit with AVID
@inline advective_tracer_flux_x(i, j, k, grid, scheme, ::AVID, U, c) = advective_tracer_flux_x(i, j, k, grid, scheme, ExplicitTimeDiscretization(), U, c)
@inline advective_tracer_flux_y(i, j, k, grid, scheme, ::AVID, V, c) = advective_tracer_flux_y(i, j, k, grid, scheme, ExplicitTimeDiscretization(), V, c)

@inline function advective_tracer_flux_z(i, j, k, grid, scheme, td::AVID, W, c)
    s = explicit_velocity_scaleᶜᶜᶠ(i, j, k, grid, scheme, td, W)
    return s * advective_tracer_flux_z(i, j, k, grid, scheme, ExplicitTimeDiscretization(), W, c)
end

# Horizontal momentum fluxes are fully explicit with AVID
@inline advective_momentum_flux_Uu(i, j, k, grid, scheme, ::AVID, U, u) = advective_momentum_flux_Uu(i, j, k, grid, scheme, ExplicitTimeDiscretization(), U, u)
@inline advective_momentum_flux_Vu(i, j, k, grid, scheme, ::AVID, V, u) = advective_momentum_flux_Vu(i, j, k, grid, scheme, ExplicitTimeDiscretization(), V, u)
@inline advective_momentum_flux_Uv(i, j, k, grid, scheme, ::AVID, U, v) = advective_momentum_flux_Uv(i, j, k, grid, scheme, ExplicitTimeDiscretization(), U, v)
@inline advective_momentum_flux_Vv(i, j, k, grid, scheme, ::AVID, V, v) = advective_momentum_flux_Vv(i, j, k, grid, scheme, ExplicitTimeDiscretization(), V, v)
@inline advective_momentum_flux_Uw(i, j, k, grid, scheme, ::AVID, U, w) = advective_momentum_flux_Uw(i, j, k, grid, scheme, ExplicitTimeDiscretization(), U, w)
@inline advective_momentum_flux_Vw(i, j, k, grid, scheme, ::AVID, V, w) = advective_momentum_flux_Vw(i, j, k, grid, scheme, ExplicitTimeDiscretization(), V, w)

# Vertical advection of momentum: scale by explicit_velocity_scale.
@inline function advective_momentum_flux_Wu(i, j, k, grid, scheme, td::AVID, W, u)
    s  = explicit_velocity_scaleᶠᶜᶠ(i, j, k, grid, scheme, td, W)
    return s * advective_momentum_flux_Wu(i, j, k, grid, scheme, ExplicitTimeDiscretization(), W, u)
end

@inline function advective_momentum_flux_Wv(i, j, k, grid, scheme, td::AVID, W, v)
    s  = explicit_velocity_scaleᶜᶠᶠ(i, j, k, grid, scheme, td, W)
    return s * advective_momentum_flux_Wv(i, j, k, grid, scheme, ExplicitTimeDiscretization(), W, v)
end

@inline function advective_momentum_flux_Ww(i, j, k, grid, scheme, td::AVID, W, w)
    s  = explicit_velocity_scaleᶜᶜᶜ(i, j, k, grid, scheme, td, W)
    return s * advective_momentum_flux_Ww(i, j, k, grid, scheme, ExplicitTimeDiscretization(), W, w)
end

#####
##### Utility functions
#####

BoundaryConditions.needs_implicit_solver(::AdaptiveImplicitVerticalAdvection) = true

# `any` follows the three-valued logic and _may_ return `missing` in some cases.  Let's
# inform the compiler with the `::Bool` annotation that we know we only deal with booleans.
BoundaryConditions.needs_implicit_solver(a::NamedTuple) = any(BoundaryConditions.needs_implicit_solver, values(a))::Bool

"""
$(TYPEDSIGNATURES)

Refresh the state an advection scheme carries between stages, before tendencies are computed. `tracer` is the
field the scheme advects, or `nothing` for the `momentum` entry.
"""
update_advection!(advection, model) = nothing

# Split in two so that a model can refresh the bounds-preserving limiters, which read the tracer halos,
# once the halo communication has completed. `advection` is `(momentum, tracer_names...)`.
update_adaptive_timesteps!(advection, model) = nothing
update_bounds_preserving_limiters!(advection, model) = nothing

@inline function update_advection!(advection::NamedTuple, model)
    update_adaptive_timesteps!(advection, model)
    return update_bounds_preserving_limiters!(advection, model)
end

@inline function update_adaptive_timesteps!(advection::NamedTuple, model)
    update_adaptive_timestep!(advection.momentum, model)

    foreach_name(model.tracers) do _, val_name
        update_tracer_adaptive_timestep!(advection, model, val_name)
    end

    return nothing
end

@inline update_tracer_adaptive_timestep!(advection, model, ::Val{name}) where name =
    update_adaptive_timestep!(advection[name], model)

@inline function update_bounds_preserving_limiters!(advection::NamedTuple, model)
    foreach_name(model.tracers) do _, val_name
        update_tracer_bounds_preserving_limiter!(advection, model, val_name)
    end

    return nothing
end

@inline update_tracer_bounds_preserving_limiter!(advection, model, val_name::Val{name}) where name =
    update_bounds_preserving_limiters!(advection[name], model, val_name)

@inline function update_advection!(scheme, model, tracer)
    update_adaptive_timestep!(scheme, model)
    update_bounds_preserving_limiter!(scheme, model, tracer)
    update_flux_limiter!(scheme, model, tracer)
    return nothing
end

update_adaptive_timestep!(scheme, model) = nothing

update_adaptive_timestep!(scheme::FluxFormAdvection, model) = update_adaptive_timestep!(scheme.z, model)

@inline function update_adaptive_timestep!(scheme::AdaptiveImplicitVerticalAdvection, model)
    td = TimeSteppers.time_discretization(scheme)
    set_adaptive_timestep!(td.Δt, flux_limiter_timestep(model.timestepper, model.clock))
    return nothing
end

# An architecture that keeps the step on a device decides how a new one replaces it
@inline set_adaptive_timestep!(Δt, new_Δt) = Δt[] = new_Δt

"""
    flux_limiter_timestep(timestepper, clock)

The forward Euler step of the coming stage, which both the bounds-preserving limiters and the explicit/implicit
split of `AdaptiveImplicitVerticalAdvection` use, so that the explicit part's Courant cap holds over the step the
limiters bound. For a stage written as a convex combination of forward Euler steps (an SSP Runge–Kutta or a
convex multirate stage), this is `Δt` times the largest ratio `βᵢₖ / αᵢₖ` with which the coming tendency enters.
Time steppers extend this; the default is the step of `adaptive_advection_timestep`.
"""
@inline flux_limiter_timestep(timestepper, clock) = adaptive_advection_timestep(timestepper, clock)

# Δτ of the *next* substep, so that wᵉ in Gⁿ matches the next wⁱ.
@inline adaptive_advection_timestep(timestepper, clock) = clock.last_Δt

@inline function adaptive_advection_timestep(timestepper::SplitRungeKuttaTimeStepper, clock)
    stage  = clock.stage
    Δt     = clock.last_stage_Δt * timestepper.β[stage]
    nstage = ifelse(stage < timestepper.Nstages, stage + 1, 1)
    return Δt / timestepper.β[nstage]
end

@inline adaptive_advection_timestep(timestepper::SSPRungeKutta3TimeStepper, clock) = clock.last_stage_Δt

@inline sum_rk3_coefficients(ts, ::Val{1}) = ts.γ¹
@inline sum_rk3_coefficients(ts, ::Val{2}) = ts.γ² + ts.ζ²
@inline sum_rk3_coefficients(ts, ::Val{3}) = ts.γ³ + ts.ζ³

# `RungeKutta3TimeStepper` ticks the clock *before* `update_state!`, so here `clock.stage` is the stage
# about to be taken and `clock.last_stage_Δt` is the Δt of the stage that just finished.
@inline function adaptive_advection_timestep(timestepper::RungeKutta3TimeStepper, clock)
    stage = clock.stage

    if stage == 1
        Δt = clock.last_Δt
    else
        Δt = clock.last_stage_Δt / sum_rk3_coefficients(timestepper, Val(stage - 1))
    end

    return Δt * sum_rk3_coefficients(timestepper, Val(stage))
end
