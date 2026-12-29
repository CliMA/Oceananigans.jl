# The barotropic tendency is the rate of change of `∫u dz` over the step. It has two parts: the velocity change
# the step realized, `(∫u dz - ∫u⁻ dz)/Δt`, and the change of the thickness that carries the velocity, `∫u ∂t(dz)`.
# The second is nonzero only where the grid moves. `uᶜ` is the velocity the tendencies were computed from.
@kernel function _compute_realized_barotropic_tendency!(Gᵁ, Gⱽ, grid, u, v, u⁻, v⁻, uᶜ, vᶜ, Δt)
    i, j = @index(Global, NTuple)

    locU = (Face(), Center(), Center())
    locV = (Center(), Face(), Center())

    δU = zero(grid)
    δV = zero(grid)

    for k in 1:grid.Nz
        @inbounds δU += Δzᶠᶜᶜ(i, j, k, grid) * (u[i, j, k] - u⁻[i, j, k]) * !peripheral_node(i, j, k, grid, locU...)
        @inbounds δV += Δzᶜᶠᶜ(i, j, k, grid) * (v[i, j, k] - v⁻[i, j, k]) * !peripheral_node(i, j, k, grid, locV...)
    end

    @inbounds Gᵁ[i, j, 1] = δU / Δt + thickness_change_transport_tendencyᶠᶜ(i, j, grid, uᶜ)
    @inbounds Gⱽ[i, j, 1] = δV / Δt + thickness_change_transport_tendencyᶜᶠ(i, j, grid, vᶜ)
end

# Rate of change of the column depth at velocity points, `∂t H`, from `∂t_σ = ∂t η / h` at cell centers
@inline rate_of_column_depthᶜᶜ(i, j, k, grid) = static_column_depthᶜᶜᵃ(i, j, grid) * ∂t_σ(i, j, k, grid)

@inline ∂t_column_depthᶠᶜ(i, j, grid) = ℑxᶠᵃᵃ(i, j, 1, grid, rate_of_column_depthᶜᶜ)
@inline ∂t_column_depthᶜᶠ(i, j, grid) = ℑyᵃᶠᵃ(i, j, 1, grid, rate_of_column_depthᶜᶜ)

# Beneath an immersed top a face stretches with the mean of its two columns, `H = h (σ⁻ + σ⁺) / 2`
@inline ∂t_column_depthᶠᶜ(i, j, grid::MutableImmersedTopGrid) = static_column_depthᶠᶜᵃ(i, j, grid) * ℑxᶠᵃᵃ(i, j, 1, grid, ∂t_σ)
@inline ∂t_column_depthᶜᶠ(i, j, grid::MutableImmersedTopGrid) = static_column_depthᶜᶠᵃ(i, j, grid) * ℑyᵃᶠᵃ(i, j, 1, grid, ∂t_σ)

# `∫u ∂t(dz) = (∫u dz) ∂t H / H`, since z★ stretches every cell of a column by the same factor
@inline thickness_change_transport_tendencyᶠᶜ(i, j, grid, u) = zero(grid)
@inline thickness_change_transport_tendencyᶜᶠ(i, j, grid, v) = zero(grid)

@inline function thickness_change_transport_tendencyᶠᶜ(i, j, grid::MutableGridOfSomeKind, u)
    U = zero(grid)
    for k in 1:grid.Nz
        @inbounds U += Δzᶠᶜᶜ(i, j, k, grid) * u[i, j, k] * !peripheral_node(i, j, k, grid, Face(), Center(), Center())
    end
    H = column_depthᶠᶜᵃ(i, j, grid)
    return ifelse(H == 0, zero(grid), U * ∂t_column_depthᶠᶜ(i, j, grid) / H)
end

@inline function thickness_change_transport_tendencyᶜᶠ(i, j, grid::MutableGridOfSomeKind, v)
    V = zero(grid)
    for k in 1:grid.Nz
        @inbounds V += Δzᶜᶠᶜ(i, j, k, grid) * v[i, j, k] * !peripheral_node(i, j, k, grid, Center(), Face(), Center())
    end
    H = column_depthᶜᶠᵃ(i, j, grid)
    return ifelse(H == 0, zero(grid), V * ∂t_column_depthᶜᶠ(i, j, grid) / H)
end

# The state the step's increment is added to: stashed in `transport_velocities`, or the cached `Ψ⁻` for split Runge-Kutta stages
@inline baseline_velocities(model, timestepper) = model.transport_velocities
@inline baseline_velocities(model, ::SplitRungeKuttaTimeStepper) = model.timestepper.Ψ⁻

function HydrostaticFreeSurfaceModels.compute_free_surface_tendency!(grid, model, free_surface::SplitExplicitFreeSurface, Δt)
    GUⁿ = model.timestepper.Gⁿ.U
    GVⁿ = model.timestepper.Gⁿ.V

    u,  v,  _ = model.velocities
    baseline  = baseline_velocities(model, model.timestepper)
    u⁻, v⁻    = baseline.u, baseline.v
    uᶜ, vᶜ    = model.transport_velocities.u, model.transport_velocities.v # the velocities before this step

    @apply_regionally launch!(architecture(grid), grid, :xy, _compute_realized_barotropic_tendency!, GUⁿ, GVⁿ, grid, u, v, u⁻, v⁻, uᶜ, vᶜ, Δt)

    fill_halo_regions!((GUⁿ, GVⁿ); async=true)

    @apply_regionally store_stage_slow_forcing!(free_surface.slow_forcing, grid, GUⁿ, GVⁿ, model.pressure.pHY′, model.clock.stage)

    return nothing
end
