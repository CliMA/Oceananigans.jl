using Oceananigans.Operators: Δzᶜᶜᶜ, Δzᶜᶜᶠ, ℑzᵃᵃᶜ
using Oceananigans.StokesDrifts: z_curl_Uˢ_cross_U, ∂t_wˢ

#####
##### Stokes drift contribution to the hydrostatic pressure
#####

# Vertical momentum balance with the Craik-Leibovich vortex force:
#
#     0 = - ∂z p + b + [(∇ × uˢ) × u]ᶻ + ∂t wˢ
#
# so the hydrostatic pressure gains the downward integral of the vertical vortex force and ∂t wˢ,
# discretized like the buoyancy in `_update_hydrostatic_pressure!`.

@inline vertical_stokes_forceᶜᶜᶠ(i, j, k, grid, stokes_drift, velocities, time) =
    z_curl_Uˢ_cross_U(i, j, k, grid, stokes_drift, velocities, time) + ∂t_wˢ(i, j, k, grid, stokes_drift, time)

@kernel function _add_stokes_drift_hydrostatic_pressure!(pHY′, grid, stokes_drift, velocities, time)
    i, j = @index(Global, NTuple)
    Nz = grid.Nz

    Fᴺ = ℑzᵃᵃᶜ(i, j, Nz, grid, vertical_stokes_forceᶜᶜᶠ, stokes_drift, velocities, time)
    pᵏ = - Fᴺ * Δzᶜᶜᶜ(i, j, Nz, grid) / 2
    @inbounds pHY′[i, j, Nz] += pᵏ

    for k in Nz-1 : -1 : 1
        pᵏ -= vertical_stokes_forceᶜᶜᶠ(i, j, k+1, grid, stokes_drift, velocities, time) * Δzᶜᶜᶠ(i, j, k+1, grid)
        @inbounds pHY′[i, j, k] += pᵏ
    end

    @inbounds pHY′[i, j, 0]      = pHY′[i, j, 1]
    @inbounds pHY′[i, j, Nz + 1] = pHY′[i, j, Nz]
end

add_stokes_drift_hydrostatic_pressure!(pHY′, arch, grid, ::Nothing, velocities, time; kw...) = nothing
add_stokes_drift_hydrostatic_pressure!(::Nothing, arch, grid, stokes_drift, velocities, time; kw...) = nothing
add_stokes_drift_hydrostatic_pressure!(::Nothing, arch, grid, ::Nothing, velocities, time; kw...) = nothing

function add_stokes_drift_hydrostatic_pressure!(pHY′, arch, grid, stokes_drift, velocities, time; parameters)
    launch!(arch, grid, parameters, _add_stokes_drift_hydrostatic_pressure!, pHY′, grid, stokes_drift, velocities, time)
    return nothing
end

function update_hydrostatic_pressure_with_stokes_drift!(model, arch, grid; parameters)
    update_hydrostatic_pressure!(model.pressure.pHY′, arch, grid, model.buoyancy, model.tracers,
                                 model.pressure.top_pressure; parameters)

    add_stokes_drift_hydrostatic_pressure!(model.pressure.pHY′, arch, grid, model.stokes_drift,
                                           model.velocities, model.clock.time; parameters)
    return nothing
end
