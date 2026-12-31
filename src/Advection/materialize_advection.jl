"""
$(TYPEDSIGNATURES)

Return a fully materialized advection scheme appropriate for `grid`.
It exists to allow advection schemes to defer specialising settings until
additional information about the backend from grid is available.

For example it allows to set per-backend defaults for WENO weight computation
setting.
"""
materialize_advection(advection, grid) = advection

# These defer nothing but where their time discretization keeps its state
materialize_advection(advection::Union{Centered, UpwindBiased}, grid) = on_architecture(architecture(grid), advection)

materialize_advection(advection::FluxFormAdvection, grid) = FluxFormAdvection(
    materialize_advection(advection.x, grid),
    materialize_advection(advection.y, grid),
    materialize_advection(advection.z, grid),
)

# Upwinding treatments hold a cross_scheme that may contain deferred WENO weight computation
materialize_advection(u::OnlySelfUpwinding, grid) = OnlySelfUpwinding(materialize_advection(u.cross_scheme, grid),
                                                                      u.δU_stencil, u.δV_stencil, u.δu²_stencil, u.δv²_stencil)

materialize_advection(u::CrossAndSelfUpwinding, grid) = CrossAndSelfUpwinding(materialize_advection(u.cross_scheme, grid),
                                                                              u.divergence_stencil, u.δu²_stencil, u.δv²_stencil)

materialize_advection(a::EnergyConservingUpwinding{N, FT, TD}, grid) where {N, FT, TD} =
    EnergyConservingUpwinding{N, FT, TD}(materialize_advection(a.scheme, grid))

# VectorInvariant wraps multiple sub-schemes; recurse into each
function materialize_advection(vi::VectorInvariant{N, FT, TD}, grid) where {N, FT, TD}
    return VectorInvariant{N, FT, TD}(materialize_advection(vi.vorticity_scheme, grid),
                                      vi.vorticity_stencil,
                                      materialize_advection(vi.vertical_advection_scheme, grid),
                                      materialize_advection(vi.kinetic_energy_gradient_scheme, grid),
                                      materialize_advection(vi.divergence_scheme, grid),
                                      materialize_advection(vi.upwinding, grid))
end

materialize_bounds(bounds, grid) = bounds
materialize_bounds(bounds::BoundsPreservation, grid) =
    BoundsPreservation(bounds.minimum_value, bounds.maximum_value, bounds.maximum_cfl, bounds.minimum_weight,
                       materialize_rescaling(bounds.reconstruction_limiter, grid),
                       materialize_flux_limiter(bounds.flux_limiter, grid),
                       materialize_upwind_face_values(bounds.reconstruction_limiter, grid))

materialize_rescaling(::NoRescaling, grid) = NoRescaling()
materialize_rescaling(θ, grid) = CenterField(grid)

materialize_upwind_face_values(::NoRescaling, grid) = nothing
materialize_upwind_face_values(θ, grid) = (x = XFaceField(grid), y = YFaceField(grid), z⁻ = CenterField(grid), z⁺ = CenterField(grid))

materialize_flux_limiter(::Nothing, grid) = nothing

function materialize_flux_limiter(limiter::FluxLimiter, grid)
    outgoing_fraction = CenterField(grid)
    incoming_fraction = CenterField(grid)
    fill!(outgoing_fraction, 1)
    fill!(incoming_fraction, 1)
    antidiffusive_fluxes = (x = XFaceField(grid), y = YFaceField(grid), z = ZFaceField(grid))
    return FluxLimiter(outgoing_fraction, incoming_fraction, antidiffusive_fluxes)
end

materialize_advection(weno::WENO{N, FT, WCT}, grid) where {N, FT, WCT} =
    WENO{N, FT, WCT}(materialize_bounds(weno.bounds, grid),
                     weno.boundary_extrapolation,
                     materialize_advection(weno.advecting_velocity_scheme, grid),
                     on_architecture(architecture(grid), weno.time_discretization))

function materialize_advection(weno::WENO{N, FT, Nothing}, grid) where {N, FT}
    WTC = default_weno_weight_computation(architecture(grid))
    return WENO{N, FT, WTC}(materialize_bounds(weno.bounds, grid),
                            weno.boundary_extrapolation,
                            materialize_advection(weno.advecting_velocity_scheme, grid),
                            on_architecture(architecture(grid), weno.time_discretization))
end
