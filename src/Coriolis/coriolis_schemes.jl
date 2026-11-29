using Oceananigans.Advection: EnergyConserving, EnstrophyConserving
using Oceananigans.Grids: peripheral_node
using Oceananigans.ImmersedBoundaries: immersed_peripheral_node, IBG, LaterallyVaryingΔzGrid

# Typically zero!
@inline z_f_cross_U(i, j, k, grid, ::AbstractRotation, U) = zero(grid)

"""
    ActiveWeightedEnstrophyConserving

Enstrophy-conserving Coriolis scheme with the wet-point correction
of [Jamart and Ozer (1986)](@cite JamartOzer1986).
Near immersed boundaries, the interpolation weights are divided by the number
of active (non-masked) nodes to compensate for missing neighbors.

References
==========
* Jamart, B. M., & Ozer, J. (1986). "Numerical boundary layers and spurious residual flows."
  Journal of Geophysical Research: Oceans, 91(C9), 10621-10631.
"""
struct ActiveWeightedEnstrophyConserving end

"""
    ActiveWeightedEnergyConserving

Energy-conserving Coriolis scheme with the wet-point correction
of [Jamart and Ozer (1986)](@cite JamartOzer1986).
Near immersed boundaries, the interpolation weights are divided by the number
of active (non-masked) nodes to compensate for missing neighbors.

References
==========
* Jamart, B. M., & Ozer, J. (1986). "Numerical boundary layers and spurious residual flows."
  Journal of Geophysical Research: Oceans, 91(C9), 10621-10631.
"""
struct ActiveWeightedEnergyConserving end

"""
    TriadScheme

Energy- and enstrophy-conserving Coriolis scheme based on the triad formulation
of [Arakawa and Lamb (1981)](@cite ArakawaLamb1981).
Each triad at a tracer point sums three of the four surrounding vorticity
values, paired with transports at diagonally adjacent velocity points.

References
==========
* Arakawa, A., & Lamb, V. R. (1981). "A potential enstrophy and energy conserving scheme for the
  shallow water equations." Monthly Weather Review, 109(1), 18-36.
"""
struct TriadScheme end

Base.summary(::EnstrophyConserving) = "EnstrophyConserving"
Base.summary(::EnergyConserving) = "EnergyConserving"
Base.summary(::ActiveWeightedEnstrophyConserving) = "ActiveWeightedEnstrophyConserving"
Base.summary(::ActiveWeightedEnergyConserving) = "ActiveWeightedEnergyConserving"
Base.summary(::TriadScheme) = "TriadScheme"

# Helpers for counting active velocity nodes in the 4-point stencil
@inline not_peripheral_nodeᶜᶠᶜ(i, j, k, grid) = !peripheral_node(i, j, k, grid, Center(), Face(), Center())
@inline not_peripheral_nodeᶠᶜᶜ(i, j, k, grid) = !peripheral_node(i, j, k, grid, Face(), Center(), Center())

@inline masked_Ax_qᶠᶜᶜ(i, j, k, grid, q) = Ax_qᶠᶜᶜ(i, j, k, grid, q)
@inline masked_Ay_qᶜᶠᶜ(i, j, k, grid, q) = Ay_qᶜᶠᶜ(i, j, k, grid, q)

@inline function masked_Ax_qᶠᶜᶜ(i, j, k, grid::IBG, q)
    active = !immersed_peripheral_node(i, j, k, grid, Face(), Center(), Center())
    return ifelse(active, Ax_qᶠᶜᶜ(i, j, k, grid, q), zero(grid))
end

@inline function masked_Ay_qᶜᶠᶜ(i, j, k, grid::IBG, q)
    active = !immersed_peripheral_node(i, j, k, grid, Center(), Face(), Center())
    return ifelse(active, Ay_qᶜᶠᶜ(i, j, k, grid, q), zero(grid))
end

#####
##### Active Point Enstrophy-conserving scheme
#####

const ESC = AbstractRotation{<:EnstrophyConserving}

@inline x_f_cross_U(i, j, k, grid, coriolis::ESC, U) = @inbounds - ℑyᵃᶜᵃ(i, j, k, grid, fᶠᶠᵃ, coriolis) * ℑxyᶠᶜᵃ(i, j, k, grid, masked_Ay_qᶜᶠᶜ, U[2]) * Ay⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline y_f_cross_U(i, j, k, grid, coriolis::ESC, U) = @inbounds + ℑxᶜᵃᵃ(i, j, k, grid, fᶠᶠᵃ, coriolis) * ℑxyᶜᶠᵃ(i, j, k, grid, masked_Ax_qᶠᶜᶜ, U[1]) * Ax⁻¹ᶜᶠᶜ(i, j, k, grid)

#####
##### Energy-conserving scheme
#####

const ENC = AbstractRotation{<:EnergyConserving}

@inline f_ℑx_Ay_vᶠᶠᶜ(i, j, k, grid, coriolis::AbstractRotation, v) = fᶠᶠᵃ(i, j, k, grid, coriolis) * ℑxᶠᵃᵃ(i, j, k, grid, masked_Ay_qᶜᶠᶜ, v)
@inline f_ℑy_Ax_uᶠᶠᶜ(i, j, k, grid, coriolis::AbstractRotation, u) = fᶠᶠᵃ(i, j, k, grid, coriolis) * ℑyᵃᶠᵃ(i, j, k, grid, masked_Ax_qᶠᶜᶜ, u)

@inline x_f_cross_U(i, j, k, grid, coriolis::ENC, U) = @inbounds - energy_conserving_f_flux_xᶠᶜᶜ(i, j, k, grid, coriolis, U[2])
@inline y_f_cross_U(i, j, k, grid, coriolis::ENC, U) = @inbounds + energy_conserving_f_flux_yᶜᶠᶜ(i, j, k, grid, coriolis, U[1])

@inline energy_conserving_f_flux_xᶠᶜᶜ(i, j, k, grid, coriolis, v) = ℑyᵃᶜᵃ(i, j, k, grid, f_ℑx_Ay_vᶠᶠᶜ, coriolis, v) * Ay⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline energy_conserving_f_flux_yᶜᶠᶜ(i, j, k, grid, coriolis, u) = ℑxᶜᵃᵃ(i, j, k, grid, f_ℑy_Ax_uᶠᶠᶜ, coriolis, u) * Ax⁻¹ᶜᶠᶜ(i, j, k, grid)

# With partial cells or z-star Δz varies horizontally, and dividing by the thickness-weighted face area makes the
# Coriolis term do net work. Instead, use the energy-conserving flux of the transports with q = f / h, as the
# VectorInvariant vorticity term does with q = ζ / h. With uniform Δz the two forms are identical.
# We dispatch on the grid here, and not in x_f_cross_U, to avoid ambiguities with the NonhydrostaticSphericalCoriolis methods.
@inline energy_conserving_f_flux_xᶠᶜᶜ(i, j, k, grid::LaterallyVaryingΔzGrid, coriolis, v) = vorticity_flux_xᶠᶜᶜ(i, j, k, grid, v, fᶠᶠᵃ, coriolis)
@inline energy_conserving_f_flux_yᶜᶠᶜ(i, j, k, grid::LaterallyVaryingΔzGrid, coriolis, u) = vorticity_flux_yᶜᶠᶜ(i, j, k, grid, u, fᶠᶠᵃ, coriolis)

#####
##### Active-weighted schemes (Jamart & Ozer, 1986)
#####

const AESC = AbstractRotation{<:ActiveWeightedEnstrophyConserving}

@inline function x_f_cross_U(i, j, k, grid, coriolis::AESC, U)
    @inbounds begin
        active_nodes = ℑxyᶠᶜᵃ(i, j, k, grid, not_peripheral_nodeᶜᶠᶜ)
        result = - ℑyᵃᶜᵃ(i, j, k, grid, fᶠᶠᵃ, coriolis) * ℑxyᶠᶜᵃ(i, j, k, grid, masked_Ay_qᶜᶠᶜ, U[2])
        return ifelse(active_nodes == 0, zero(grid), result / active_nodes) * Ay⁻¹ᶠᶜᶜ(i, j, k, grid)
    end
end

@inline function y_f_cross_U(i, j, k, grid, coriolis::AESC, U)
    @inbounds begin
        active_nodes = ℑxyᶜᶠᵃ(i, j, k, grid, not_peripheral_nodeᶠᶜᶜ)
        result = ℑxᶜᵃᵃ(i, j, k, grid, fᶠᶠᵃ, coriolis) * ℑxyᶜᶠᵃ(i, j, k, grid, masked_Ax_qᶠᶜᶜ, U[1])
        return ifelse(active_nodes == 0, zero(grid), result / active_nodes) * Ax⁻¹ᶜᶠᶜ(i, j, k, grid)
    end
end

const AENC = AbstractRotation{<:ActiveWeightedEnergyConserving}

@inline function x_f_cross_U(i, j, k, grid, coriolis::AENC, U)
    @inbounds begin
        active_nodes = ℑxyᶠᶜᵃ(i, j, k, grid, not_peripheral_nodeᶜᶠᶜ)
        result = - ℑyᵃᶜᵃ(i, j, k, grid, f_ℑx_Ay_vᶠᶠᶜ, coriolis, U[2]) * Ay⁻¹ᶠᶜᶜ(i, j, k, grid)
        return ifelse(active_nodes == 0, zero(grid), result / active_nodes)
    end
end

@inline function y_f_cross_U(i, j, k, grid, coriolis::AENC, U)
    @inbounds begin
        active_nodes = ℑxyᶜᶠᵃ(i, j, k, grid, not_peripheral_nodeᶠᶜᶜ)
        result = ℑxᶜᵃᵃ(i, j, k, grid, f_ℑy_Ax_uᶠᶠᶜ, coriolis, U[1]) * Ax⁻¹ᶜᶠᶜ(i, j, k, grid)
        return ifelse(active_nodes == 0, zero(grid), result / active_nodes)
    end
end

#####
##### EEN (Energy and Enstrophy conserving, Arakawa & Lamb, 1981) scheme
#####

# Uses triads at the two Center points flanking u and v (respectively).
# Each triad multiplies the transport (Δx * v and Δy * u) at the diagonally-paired points.

# Triads at (Center, Center) each sums 3 of the 4 surrounding corner values of ω(i, j, k, grid, args...).
@inline 𝒯⁺⁺(i, j, k, grid, ω, args...) = ω(i,   j+1, k, grid, args...) + ω(i+1, j+1, k, grid, args...) + ω(i+1, j,   k, grid, args...)
@inline 𝒯⁻⁺(i, j, k, grid, ω, args...) = ω(i,   j,   k, grid, args...) + ω(i,   j+1, k, grid, args...) + ω(i+1, j+1, k, grid, args...)
@inline 𝒯⁺⁻(i, j, k, grid, ω, args...) = ω(i+1, j+1, k, grid, args...) + ω(i+1, j,   k, grid, args...) + ω(i,   j,   k, grid, args...)
@inline 𝒯⁻⁻(i, j, k, grid, ω, args...) = ω(i+1, j,   k, grid, args...) + ω(i,   j,   k, grid, args...) + ω(i,   j+1, k, grid, args...)

# Uses triads at (i-1,j) and (i,j), paired with v-transports (Δx * v).
@inline triad_flux_xᶠᶜᶜ(i, j, k, grid, v, ω, args...) =
    (𝒯⁺⁺(i-1, j, k, grid, ω, args...) * masked_Ay_qᶜᶠᶜ(i-1, j+1, k, grid, v) +
     𝒯⁻⁻(i,   j, k, grid, ω, args...) * masked_Ay_qᶜᶠᶜ(i,   j,   k, grid, v) +
     𝒯⁺⁻(i-1, j, k, grid, ω, args...) * masked_Ay_qᶜᶠᶜ(i-1, j,   k, grid, v) +
     𝒯⁻⁺(i,   j, k, grid, ω, args...) * masked_Ay_qᶜᶠᶜ(i,   j+1, k, grid, v)) / 12

# Uses triads at (i,j-1) and (i,j), paired with u-transports (Δy * u).
@inline triad_flux_yᶜᶠᶜ(i, j, k, grid, u, ω, args...) =
    (𝒯⁻⁻(i, j,   k, grid, ω, args...) * masked_Ax_qᶠᶜᶜ(i,   j,   k, grid, u) +
     𝒯⁺⁺(i, j-1, k, grid, ω, args...) * masked_Ax_qᶠᶜᶜ(i+1, j-1, k, grid, u) +
     𝒯⁻⁺(i, j-1, k, grid, ω, args...) * masked_Ax_qᶠᶜᶜ(i,   j-1, k, grid, u) +
     𝒯⁺⁻(i, j,   k, grid, ω, args...) * masked_Ax_qᶠᶜᶜ(i+1, j,   k, grid, u)) / 12

const TS = AbstractRotation{<:TriadScheme}

@inline x_f_cross_U(i, j, k, grid, coriolis::TS, U) = @inbounds - triad_f_flux_xᶠᶜᶜ(i, j, k, grid, coriolis, U[2])
@inline y_f_cross_U(i, j, k, grid, coriolis::TS, U) = @inbounds + triad_f_flux_yᶜᶠᶜ(i, j, k, grid, coriolis, U[1])

@inline triad_f_flux_xᶠᶜᶜ(i, j, k, grid, coriolis, v) = triad_flux_xᶠᶜᶜ(i, j, k, grid, v, fᶠᶠᵃ, coriolis) * Ay⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline triad_f_flux_yᶜᶠᶜ(i, j, k, grid, coriolis, u) = triad_flux_yᶜᶠᶜ(i, j, k, grid, u, fᶠᶠᵃ, coriolis) * Ax⁻¹ᶜᶠᶜ(i, j, k, grid)

# As for EnergyConserving, where Δz varies horizontally the triads use q = f / h and the flux divides by the
# horizontal spacing only, so that each u-v pair does equal and opposite work for any Δz (Arakawa & Lamb, 1981).
@inline triad_f_flux_xᶠᶜᶜ(i, j, k, grid::LaterallyVaryingΔzGrid, coriolis, v) =
    triad_flux_xᶠᶜᶜ(i, j, k, grid, v, corner_potential_vorticityᶠᶠᶜ, fᶠᶠᵃ, coriolis) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)

@inline triad_f_flux_yᶜᶠᶜ(i, j, k, grid::LaterallyVaryingΔzGrid, coriolis, u) =
    triad_flux_yᶜᶠᶜ(i, j, k, grid, u, corner_potential_vorticityᶠᶠᶜ, fᶠᶠᵃ, coriolis) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
