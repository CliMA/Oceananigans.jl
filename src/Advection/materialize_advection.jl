"""
$(TYPEDSIGNATURES)

Return a fully materialized advection scheme appropriate for `grid`.
It exists to allow advection schemes to defer specialising settings until
additional information about the backend from grid is available.

For example it allows to set per-backend defaults for WENO weight computation
setting.
"""
materialize_advection(advection, grid) = advection
materialize_advection(::Nothing, grid) = nothing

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

materialize_advection(u::VelocityUpwinding, grid) = VelocityUpwinding(materialize_advection(u.cross_scheme, grid))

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
materialize_bounds(bounds::BoundsPreservation, grid) = BoundsPreservation(bounds.minimum_value, bounds.maximum_value, bounds.maximum_courant_number, CenterField(grid))

materialize_advection(weno::WENO{N, FT, WCT}, grid) where {N, FT, WCT} =
    WENO{N, FT, WCT}(materialize_bounds(weno.bounds, grid),
                     weno.boundary_extrapolation,
                     materialize_advection(weno.advecting_velocity_scheme, grid),
                     weno.time_discretization)

function materialize_advection(weno::WENO{N, FT, Nothing}, grid) where {N, FT}
    WTC = default_weno_weight_computation(architecture(grid))
    return WENO{N, FT, WTC}(materialize_bounds(weno.bounds, grid),
                            weno.boundary_extrapolation,
                            materialize_advection(weno.advecting_velocity_scheme, grid),
                            weno.time_discretization)
end

function materialize_advection(s::THINCBVD{N, FT, TD}, grid) where {N, FT, TD}
    edges = map(d -> topology(grid, d) === Flat ? nothing : (CenterField(grid), CenterField(grid)), (1, 2, 3))
    R⁺, R⁻ = CenterField(grid), CenterField(grid)
    fill!(R⁺, 1)
    fill!(R⁻, 1)
    empty_range = Ref((convert(FT, Inf), convert(FT, -Inf)))
    return THINCBVD{N, FT, TD}(materialize_advection(s.weno, grid), s.steepnesses, s.base_steepness, edges, (R⁺, R⁻), empty_range)
end
