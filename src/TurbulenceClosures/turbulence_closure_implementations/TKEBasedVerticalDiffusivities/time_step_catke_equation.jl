using Oceananigans: fields
using Oceananigans.Grids: bottommost_active_node
using Oceananigans.Operators: σ⁻, σ⁻¹ⁿ, σⁿ
using Oceananigans.TimeSteppers: QuasiAdamsBashforth2TimeStepper, MultiStageTimeStepper, SplitRungeKuttaTimeStepper, SSPRungeKutta3TimeStepper,
                                 _ssp_blend_tracer_field!, implicit_step!

get_time_step(closure::CATKEVerticalDiffusivity) = closure.tke_time_step

function time_step_catke_equation!(model, ::QuasiAdamsBashforth2TimeStepper, Δt)

    # TODO: properly handle closure tuples
    if model.closure isa Tuple
        closure = first(model.closure)
        closure_fields = first(model.closure_fields)
    else
        closure = model.closure
        closure_fields = model.closure_fields
    end

    e = model.tracers.e
    arch = model.architecture
    grid = model.grid
    Gⁿe = model.timestepper.Gⁿ.e
    G⁻e = model.timestepper.G⁻.e

    κe = closure_fields.κe
    Le = closure_fields.Le
    previous_velocities = closure_fields.previous_velocities
    tracer_index = findfirst(k -> k == :e, keys(model.tracers))
    implicit_solver = model.timestepper.implicit_solver

    Δτ = get_time_step(closure)

    if isnothing(Δτ)
        Δτ = Δt
        M = 1
    else
        M = ceil(Int, Δt / Δτ) # number of substeps
        Δτ = Δt / M
    end

    FT = eltype(grid)

    for m = 1:M # substep
        if m == 1 && M != 1
            χ = convert(FT, -0.5) # Euler step for the first substep
        else
            χ = model.timestepper.χ
        end

        tracers = buoyancy_tracers(model)
        buoyancy = buoyancy_force(model)

        # Compute the linear implicit component of the RHS (closure_fields, L)...
        launch!(arch, grid, :xyz,
                compute_TKE_diffusivity!,
                κe, grid, closure,
                model.velocities, tracers, buoyancy, closure_fields)

        # ... and step forward.
        launch!(arch, grid, :xyz,
                _ab2_substep_turbulent_kinetic_energy!,
                Le, grid, closure,
                model.velocities, previous_velocities,
                tracers, buoyancy, closure_fields,
                Δτ, χ, Gⁿe, G⁻e)

        implicit_step!(e, implicit_solver, closure,
                       closure_fields, Val(tracer_index),
                       model.clock,
                       fields(model),
                       Δτ, model.advection.e, tracer_advecting_velocities(model, Val(:e)), nothing, model.forcing.e)
    end

    return nothing
end

function time_step_catke_equation!(model, timestepper::MultiStageTimeStepper, Δt)

    # TODO: properly handle closure tuples
    if model.closure isa Tuple
        closure = first(model.closure)
        closure_fields = first(model.closure_fields)
    else
        closure = model.closure
        closure_fields = model.closure_fields
    end

    e = model.tracers.e
    arch = model.architecture
    grid = model.grid
    Gⁿ  = model.timestepper.Gⁿ.e
    σe⁻ = model.timestepper.Ψ⁻.e

    κe = closure_fields.κe
    Le = closure_fields.Le
    previous_velocities = closure_fields.previous_velocities
    tracer_index = findfirst(k -> k == :e, keys(model.tracers))
    implicit_solver = model.timestepper.implicit_solver

    Δτ = get_time_step(closure)

    if isnothing(Δτ)
        Δτ = Δt
        M = 1
    else
        M = ceil(Int, Δt / Δτ) # number of substeps
        Δτ = Δt / M
    end

    tracers = buoyancy_tracers(model)
    buoyancy = buoyancy_force(model)

    for m = 1:M
        # Compute the linear implicit component of the RHS (closure_fields, L)...
        launch!(arch, grid, :xyz,
                compute_TKE_diffusivity!,
                κe, grid, closure,
                model.velocities, tracers, buoyancy, closure_fields)

        if m == 1
            first_tke_substep!(timestepper, arch, grid, Le, σe⁻, closure,
                               model.velocities, previous_velocities,
                               tracers, buoyancy, closure_fields,
                               Δτ, Gⁿ)
        else
            # Subsequent substeps: Euler increment from current state
            launch!(arch, grid, :xyz,
                    _rk_euler_substep_turbulent_kinetic_energy!,
                    Le, grid, closure,
                    model.velocities, previous_velocities,
                    tracers, buoyancy, closure_fields,
                    Δτ, Gⁿ)
        end

        implicit_step!(e, implicit_solver, closure,
                       closure_fields, Val(tracer_index),
                       model.clock,
                       fields(model),
                       Δτ, model.advection.e, tracer_advecting_velocities(model, Val(:e)), nothing, model.forcing.e)
    end

    blend_tke_stage!(timestepper, arch, e, σe⁻, model.clock)

    return nothing
end

first_tke_substep!(::SplitRungeKuttaTimeStepper, arch, grid, Le, σe⁻, args...) = launch!(arch, grid, :xyz, _rk_substep_turbulent_kinetic_energy!,  Le, σe⁻, grid, args...)
first_tke_substep!(::SSPRungeKutta3TimeStepper,  arch, grid, Le, σe⁻, args...) = launch!(arch, grid, :xyz, _ssp_substep_turbulent_kinetic_energy!, Le, grid, args...)

blend_tke_stage!(timestepper, arch, e, σe⁻, clock) = nothing

function blend_tke_stage!(ts::SSPRungeKutta3TimeStepper, arch, e, σe⁻, clock)
    grid = e.grid
    a, b = convert.(eltype(grid), ts.coefficients[clock.stage])
    launch!(arch, grid, :xyz, _ssp_blend_tracer_field!, e, grid, σe⁻, a, b)
    return nothing
end

const c = Center()

@kernel function compute_TKE_diffusivity!(κe, grid, closure,
                                          next_velocities, tracers, buoyancy, closure_fields)
    i, j, k = @index(Global, NTuple)

    # Compute TKE diffusivity.
    closure_ij = getclosure(i, j, closure)
    κe★ = κeᶜᶜᶠ(i, j, k, grid, closure_ij, next_velocities, tracers, buoyancy, closure_fields)
    κe★ = mask_diffusivity(i, j, k, grid, κe★)
    @inbounds κe[i, j, k] = κe★
end

@inline function fast_tke_tendency(i, j, k, grid, Le, closure,
                                   next_velocities, previous_velocities,
                                   tracers, buoyancy, closure_fields)

    e = tracers.e
    closure_ij = getclosure(i, j, closure)

    # Compute additional diagonal component of the linear TKE operator
    wb = explicit_buoyancy_flux(i, j, k, grid, closure_ij, next_velocities, tracers, buoyancy, closure_fields)
    wb⁻ = min(zero(grid), wb)
    wb⁺ = max(zero(grid), wb)

    eⁱʲᵏ = @inbounds e[i, j, k]
    eᵐⁱⁿ = closure_ij.minimum_tke
    wb⁻_e = wb⁻ / eⁱʲᵏ * (eⁱʲᵏ > eᵐⁱⁿ)

    # Treat the divergence of TKE flux at solid bottoms implicitly.
    # This will damp TKE near boundaries. The bottom-localized TKE flux may be written
    #
    #       ∂t e = - δ(z + h) ∇ ⋅ Jᵉ + ⋯
    #       ∂t e = + δ(z + h) Jᵉ / Δz + ⋯
    #
    # where δ(z + h) is a δ-function that is 0 everywhere except adjacent to the bottom boundary
    # at $z = -h$ and Δz is the grid spacing at the bottom
    #
    # Thus if
    #
    #       Jᵉ ≡ - Cᵂϵ * √e³
    #          = - (Cᵂϵ * √e) e
    #
    # Then the contribution of Jᵉ to the implicit flux is
    #
    #       Lᵂ = - Cᵂϵ * √e / Δz.

    on_bottom = bottommost_active_node(i, j, k, grid, c, c, c)
    active = !inactive_cell(i, j, k, grid)
    Δz⁻¹ = Δz⁻¹ᶜᶜᶜ(i, j, k, grid)
    Cᵂϵ = closure_ij.turbulent_kinetic_energy_equation.Cᵂϵ
    e⁺ = clip(eⁱʲᵏ)
    w★ = sqrt(e⁺)
    div_Jᵉ_e = - on_bottom * Cᵂϵ * w★ * Δz⁻¹

    # Implicit TKE dissipation
    ω = dissipation_rate(i, j, k, grid, closure_ij, next_velocities, tracers, buoyancy, closure_fields)

    # The interior contributions to the linear implicit term `L` are defined via
    #
    #       ∂t e = Lⁱ e + ⋯,
    #
    # So
    #
    #       Lⁱ e = wb - ϵ
    #            = (wb / e - ω) e,
    #               ↖--------↗
    #                  = Lⁱ
    #
    # where ω = ϵ / e ∼ √e / ℓ.
    @inbounds Le[i, j, k] = (wb⁻_e - ω + div_Jᵉ_e) * active

    # Compute fast TKE RHS
    u⁺ = next_velocities.u
    v⁺ = next_velocities.v
    u⁻ = previous_velocities.u
    v⁻ = previous_velocities.v
    κu = closure_fields.κu

    # TODO: correctly handle closure / diffusivity tuples
    P = shear_production(i, j, k, grid, κu, u⁻, u⁺, v⁻, v⁺)
    ϵ = dissipation(i, j, k, grid, closure_ij, next_velocities, tracers, buoyancy, closure_fields)

    # Conversions from mean kinetic and potential energy, and the rest of the fast tendency
    return P + wb⁺, - ϵ
end

@kernel function _ab2_substep_turbulent_kinetic_energy!(Le, grid, closure,
                                                        next_velocities, previous_velocities,
                                                        tracers, buoyancy, closure_fields,
                                                        Δτ, χ, slow_Gⁿe, G⁻e)

    i, j, k = @index(Global, NTuple)

    conversion, fast_Gⁿe = fast_tke_tendency(i, j, k, grid, Le, closure,
                                             next_velocities, previous_velocities,
                                             tracers, buoyancy, closure_fields)

    # Advance TKE and store tendency
    FT = eltype(χ)
    e  = tracers.e

    # See below.
    α = convert(FT, 1.5) + χ
    β = convert(FT, 0.5) + χ

    σᶜᶜⁿ = σⁿ(i, j, k, grid, Center(), Center(), Center())
    σᶜᶜ⁻ = σ⁻(i, j, k, grid, Center(), Center(), Center())
    σ⁻¹ᶜᶜⁿ = σ⁻¹ⁿ(i, j, k, grid, Center(), Center(), Center())
    active = !inactive_cell(i, j, k, grid)

    @inbounds begin
        total_Gⁿe = slow_Gⁿe[i, j, k] + fast_Gⁿe * σᶜᶜⁿ
        # Forward-Euler weight for the conversions, which match the mean energy lost in this step
        e[i, j, k] += Δτ * (α * total_Gⁿe - β * G⁻e[i, j, k] + conversion * σᶜᶜⁿ) * active * σ⁻¹ᶜᶜⁿ
        G⁻e[i, j, k] = total_Gⁿe * active
    end
end

@kernel function _rk_substep_turbulent_kinetic_energy!(Le, σe⁻, grid, closure,
                                                       next_velocities, previous_velocities,
                                                       tracers, buoyancy, closure_fields,
                                                       Δt, slow_Gⁿe)

    i, j, k = @index(Global, NTuple)

    e = tracers.e

    conversion, fast_Gⁿe = fast_tke_tendency(i, j, k, grid, Le, closure,
                                             next_velocities, previous_velocities,
                                             tracers, buoyancy, closure_fields)

    σᶜᶜⁿ = σⁿ(i, j, k, grid, Center(), Center(), Center())
    σ⁻¹ᶜᶜⁿ = σ⁻¹ⁿ(i, j, k, grid, Center(), Center(), Center())
    active = !inactive_cell(i, j, k, grid)

    @inbounds begin
        total_Gⁿ = slow_Gⁿe[i, j, k] + (conversion + fast_Gⁿe) * σᶜᶜⁿ
        e[i, j, k] = (σe⁻[i, j, k] + Δt * total_Gⁿ * active) * σ⁻¹ᶜᶜⁿ
    end
end

# The SSP stage advances the previous stage σᵐ⁻¹ eᵐ⁻¹, where σ⁻ holds σᵐ⁻¹ once the grid has moved to σᵐ
@kernel function _ssp_substep_turbulent_kinetic_energy!(Le, grid, closure,
                                                        next_velocities, previous_velocities,
                                                        tracers, buoyancy, closure_fields,
                                                        Δt, slow_Gⁿe)

    i, j, k = @index(Global, NTuple)

    e = tracers.e

    fast_Gⁿe = fast_tke_tendency(i, j, k, grid, Le, closure,
                                 next_velocities, previous_velocities,
                                 tracers, buoyancy, closure_fields)

    σᶜᶜ⁻   = σ⁻(i, j, k, grid, Center(), Center(), Center())
    σᶜᶜⁿ   = σⁿ(i, j, k, grid, Center(), Center(), Center())
    σ⁻¹ᶜᶜⁿ = σ⁻¹ⁿ(i, j, k, grid, Center(), Center(), Center())
    active = !inactive_cell(i, j, k, grid)

    @inbounds begin
        total_Gⁿ = slow_Gⁿe[i, j, k] + fast_Gⁿe * σᶜᶜⁿ
        e[i, j, k] = (σᶜᶜ⁻ * e[i, j, k] + Δt * total_Gⁿ * active) * σ⁻¹ᶜᶜⁿ
    end
end

@kernel function _rk_euler_substep_turbulent_kinetic_energy!(Le, grid, closure,
                                                             next_velocities, previous_velocities,
                                                             tracers, buoyancy, closure_fields,
                                                             Δτ, slow_Gⁿe)

    i, j, k = @index(Global, NTuple)

    e = tracers.e

    conversion, fast_Gⁿe = fast_tke_tendency(i, j, k, grid, Le, closure,
                                             next_velocities, previous_velocities,
                                             tracers, buoyancy, closure_fields)

    σᶜᶜⁿ = σⁿ(i, j, k, grid, Center(), Center(), Center())
    σ⁻¹ᶜᶜⁿ = σ⁻¹ⁿ(i, j, k, grid, Center(), Center(), Center())
    active = !inactive_cell(i, j, k, grid)

    @inbounds begin
        total_Gⁿ = slow_Gⁿe[i, j, k] + (conversion + fast_Gⁿe) * σᶜᶜⁿ
        e[i, j, k] += Δτ * total_Gⁿ * active * σ⁻¹ᶜᶜⁿ
    end
end

@inline function TurbulenceClosures.implicit_linear_coefficient(i, j, k, grid, closure::FlavorOfCATKE{<:VITD}, K, ::Val{id}, args...) where id
    L = K._tupled_implicit_linear_coefficients[id]
    return @inbounds L[i, j, k]
end

#=
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: FlavorOfCATKE

@inline tracer_tendency_kernel_function(model::HFSM, name, c, K)                     = compute_hydrostatic_free_surface_Gc!, c, K
@inline tracer_tendency_kernel_function(model::HFSM, ::Val{:e}, c::FlavorOfCATKE, K) = compute_hydrostatic_free_surface_Ge!, c, K

function tracer_tendency_kernel_function(model::HFSM, ::Val{:e}, closures::Tuple, closure_fields::Tuple)
    catke_index = findfirst(c -> c isa FlavorOfCATKE, closures)

    if isnothing(catke_index)
        return compute_hydrostatic_free_surface_Gc!, closures, closure_fields
    else
        catke_closure = closures[catke_index]
        catke_closure_fields = closure_fields[catke_index]
        return compute_hydrostatic_free_surface_Ge!, catke_closure, catke_closure_fields
    end
end

@inline function top_tracer_boundary_conditions(grid, tracers)
    names = propertynames(tracers)
    values = Tuple(tracers[c].boundary_conditions.top for c in names)

    # Some shenanigans for type stability?
    return NamedTuple{tuple(names...)}(tuple(values...))
end
=#
