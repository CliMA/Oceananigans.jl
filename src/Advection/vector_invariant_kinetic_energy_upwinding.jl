#####
##### Upwinding of the whole kinetic energy, with one value per cell
#####

const VectorInvariantCellKineticEnergy = VectorInvariant{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:KineticEnergyUpwinding}

# The kinetic energy is reconstructed with the scheme of the vorticity
@inline vorticity_reconstruction(scheme) = scheme
@inline vorticity_reconstruction(scheme::EnergyConservingUpwinding) = scheme.scheme

validate_upwinding(upwinding, vorticity_scheme) = nothing

validate_upwinding(::KineticEnergyUpwinding, vorticity_scheme) =
    vorticity_reconstruction(vorticity_scheme) isa AbstractUpwindBiasedAdvectionScheme ||
        throw(ArgumentError(string("KineticEnergyUpwinding reconstructs the kinetic energy with the vorticity scheme, which must be ",
                                   "upwind-biased, for example WENO(), and not ", summary(vorticity_scheme))))

@inline function upwinded_kinetic_energyᶜᶜᶜ(i, j, k, grid, scheme, u, v)
    reconstruction = vorticity_reconstruction(scheme.vorticity_scheme)
    Ku = biased_interpolate_xᶜᶜᶜ(i, j, k, grid, reconstruction, bias(ℑxᶜᵃᵃ(i, j, k, grid, u)), half_ϕ², u)
    Kv = biased_interpolate_yᶜᶜᶜ(i, j, k, grid, reconstruction, bias(ℑyᵃᶜᵃ(i, j, k, grid, v)), half_ϕ², v)
    return Ku + Kv
end

@inline cell_bernoulli_head_U(i, j, k, grid, scheme, u, v) = δxᶠᶜᶜ(i, j, k, grid, upwinded_kinetic_energyᶜᶜᶜ, scheme, u, v) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline cell_bernoulli_head_V(i, j, k, grid, scheme, u, v) = δyᶜᶠᶜ(i, j, k, grid, upwinded_kinetic_energyᶜᶜᶜ, scheme, u, v) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)

# Whatever the scheme for the kinetic energy gradient (one method for each of the methods for other upwinding treatments)
for K in (:Any, :EnergyConserving, :AbstractUpwindBiasedAdvectionScheme)
    @eval begin
        @inline bernoulli_head_U(i, j, k, grid, scheme::VectorInvariant{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:$K, <:Any, <:KineticEnergyUpwinding}, u, v) =
            cell_bernoulli_head_U(i, j, k, grid, scheme, u, v)

        @inline bernoulli_head_V(i, j, k, grid, scheme::VectorInvariant{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:$K, <:Any, <:KineticEnergyUpwinding}, u, v) =
            cell_bernoulli_head_V(i, j, k, grid, scheme, u, v)
    end
end

#####
##### Vertical advection as w ∂z u = ∂z(w u) - u ∂z w, so that the horizontal divergence does not enter
#####

@inline function vertical_advection_U(i, j, k, grid, scheme::VectorInvariantCellKineticEnergy, U)
    flux_divergence = δzᵃᵃᶜ(i, j, k, grid, vector_invariant_flux_Wu, scheme, U.w, U.u)
    transport_divergence = δzᵃᵃᶜ(i, j, k, grid, ℑxᶠᵃᵃ, Az_qᶜᶜᶠ, U.w)
    return @inbounds (flux_divergence - U.u[i, j, k] * transport_divergence) * V⁻¹ᶠᶜᶜ(i, j, k, grid)
end

@inline function vertical_advection_V(i, j, k, grid, scheme::VectorInvariantCellKineticEnergy, U)
    flux_divergence = δzᵃᵃᶜ(i, j, k, grid, vector_invariant_flux_Wv, scheme, U.w, U.v)
    transport_divergence = δzᵃᵃᶜ(i, j, k, grid, ℑyᵃᶠᵃ, Az_qᶜᶜᶠ, U.w)
    return @inbounds (flux_divergence - U.v[i, j, k] * transport_divergence) * V⁻¹ᶜᶠᶜ(i, j, k, grid)
end

# The energy-conserving vertical advection has this form already
const VectorInvariantCellKineticEnergyVerticalEnergyConserving =
    VectorInvariant{<:Any, <:Any, <:Any, <:Any, <:Any, <:EnergyConserving, <:Any, <:Any, <:KineticEnergyUpwinding}

@inline vertical_advection_U(i, j, k, grid, ::VectorInvariantCellKineticEnergyVerticalEnergyConserving, U) =
    ℑzᵃᵃᶜ(i, j, k, grid, Az_w_δz_uᶠᶜᶠ, U.u, U.w) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid) * Ax⁻¹ᶠᶜᶜ(i, j, k, grid)

@inline vertical_advection_V(i, j, k, grid, ::VectorInvariantCellKineticEnergyVerticalEnergyConserving, U) =
    ℑzᵃᵃᶜ(i, j, k, grid, Az_w_δz_vᶜᶠᶠ, U.v, U.w) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid) * Ay⁻¹ᶜᶠᶜ(i, j, k, grid)
