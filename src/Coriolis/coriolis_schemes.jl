using Oceananigans.Advection: EnergyConserving, EnstrophyConserving
using Oceananigans.Grids: peripheral_node
using Oceananigans.ImmersedBoundaries: immersed_peripheral_node, IBG, LaterallyVaryingΔzGrid

# Typically zero!
@inline z_f_cross_U(i, j, k, grid, ::AbstractRotation, U) = zero(grid)

"""
    ActiveWeightedEnstrophyConserving

Enstrophy-conserving Coriolis scheme with the wet-point correction
of [Jamart and Ozer (1986)](@cite JamartOzer1986).
Near walls and immersed boundaries, each pair of a u-face and a v-face is weighted by
``2 / (N^u + N^v)``, where ``N^u`` is the number of active v-faces around the u-face and
``N^v`` the number of active u-faces around the v-face. This compensates for missing neighbors
and reduces to the plain 1/4 average in open water. The weight is the same in both momentum
equations, so the scheme does no work on an f-plane.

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
Near walls and immersed boundaries, each pair of a u-face and a v-face is weighted by
``2 / (N^u + N^v)``, where ``N^u`` is the number of active v-faces around the u-face and
``N^v`` the number of active u-faces around the v-face. This compensates for missing neighbors
and reduces to the plain 1/4 average in open water. The weight is the same in both momentum
equations, so the scheme does no work for any ``f``.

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

# Number of active v-faces around a u-face, and of active u-faces around a v-face
@inline active_v_neighborsᶠᶜᶜ(i, j, k, grid) = not_peripheral_nodeᶜᶠᶜ(i-1, j,   k, grid) + not_peripheral_nodeᶜᶠᶜ(i, j,   k, grid) +
                                               not_peripheral_nodeᶜᶠᶜ(i-1, j+1, k, grid) + not_peripheral_nodeᶜᶠᶜ(i, j+1, k, grid)

@inline active_u_neighborsᶜᶠᶜ(i, j, k, grid) = not_peripheral_nodeᶠᶜᶜ(i, j-1, k, grid) + not_peripheral_nodeᶠᶜᶜ(i+1, j-1, k, grid) +
                                               not_peripheral_nodeᶠᶜᶜ(i, j,   k, grid) + not_peripheral_nodeᶠᶜᶜ(i+1, j,   k, grid)

# Same pair weight in both momentum equations, so each u-v pair does no net work; 1/4 in open water
@inline wet_point_weight(grid, Nᵃ, Nᵇ) = 2 * one(grid) / max(1, Nᵃ + Nᵇ)

@inline weighted_Ay_vᶜᶠᶜ(i, j, k, grid, Nᵘ, v) = wet_point_weight(grid, Nᵘ, active_u_neighborsᶜᶠᶜ(i, j, k, grid)) * masked_Ay_qᶜᶠᶜ(i, j, k, grid, v)
@inline weighted_Ax_uᶠᶜᶜ(i, j, k, grid, Nᵛ, u) = wet_point_weight(grid, Nᵛ, active_v_neighborsᶠᶜᶜ(i, j, k, grid)) * masked_Ax_qᶠᶜᶜ(i, j, k, grid, u)

# Weighted v-transports at the south (i, j) and north (i, j+1) corners of a u-face
@inline function wet_weighted_Ay_vᶠᶜᶜ(i, j, k, grid, v)
    Nᵘ = active_v_neighborsᶠᶜᶜ(i, j, k, grid)
    Vˢ = weighted_Ay_vᶜᶠᶜ(i-1, j,   k, grid, Nᵘ, v) + weighted_Ay_vᶜᶠᶜ(i, j,   k, grid, Nᵘ, v)
    Vⁿ = weighted_Ay_vᶜᶠᶜ(i-1, j+1, k, grid, Nᵘ, v) + weighted_Ay_vᶜᶠᶜ(i, j+1, k, grid, Nᵘ, v)
    return Vˢ, Vⁿ
end

# Weighted u-transports at the west (i, j) and east (i+1, j) corners of a v-face
@inline function wet_weighted_Ax_uᶜᶠᶜ(i, j, k, grid, u)
    Nᵛ = active_u_neighborsᶜᶠᶜ(i, j, k, grid)
    Uʷ = weighted_Ax_uᶠᶜᶜ(i,   j-1, k, grid, Nᵛ, u) + weighted_Ax_uᶠᶜᶜ(i,   j, k, grid, Nᵛ, u)
    Uᵉ = weighted_Ax_uᶠᶜᶜ(i+1, j-1, k, grid, Nᵛ, u) + weighted_Ax_uᶠᶜᶜ(i+1, j, k, grid, Nᵛ, u)
    return Uʷ, Uᵉ
end

# Where Δz varies horizontally, divide by the corner thickness shared by both momentum equations.
@inline pair_area⁻¹ᶠᶜᶜ(i, j, k, grid, jᶜ) = Ay⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline pair_area⁻¹ᶜᶠᶜ(i, j, k, grid, iᶜ) = Ax⁻¹ᶜᶠᶜ(i, j, k, grid)

@inline function pair_area⁻¹ᶠᶜᶜ(i, j, k, grid::LaterallyVaryingΔzGrid, jᶜ)
    h = corner_thicknessᶠᶠᶜ(i, jᶜ, k, grid)
    return Δx⁻¹ᶠᶜᶜ(i, j, k, grid) / ifelse(h == 0, one(h), h)
end

@inline function pair_area⁻¹ᶜᶠᶜ(i, j, k, grid::LaterallyVaryingΔzGrid, iᶜ)
    h = corner_thicknessᶠᶠᶜ(iᶜ, j, k, grid)
    return Δy⁻¹ᶜᶠᶜ(i, j, k, grid) / ifelse(h == 0, one(h), h)
end

const AESC = AbstractRotation{<:ActiveWeightedEnstrophyConserving}

@inline function x_f_cross_U(i, j, k, grid, coriolis::AESC, U)
    Vˢ, Vⁿ = wet_weighted_Ay_vᶠᶜᶜ(i, j, k, grid, U[2])
    return - ℑyᵃᶜᵃ(i, j, k, grid, fᶠᶠᵃ, coriolis) * (Vˢ * pair_area⁻¹ᶠᶜᶜ(i, j, k, grid, j) + Vⁿ * pair_area⁻¹ᶠᶜᶜ(i, j, k, grid, j+1))
end

@inline function y_f_cross_U(i, j, k, grid, coriolis::AESC, U)
    Uʷ, Uᵉ = wet_weighted_Ax_uᶜᶠᶜ(i, j, k, grid, U[1])
    return + ℑxᶜᵃᵃ(i, j, k, grid, fᶠᶠᵃ, coriolis) * (Uʷ * pair_area⁻¹ᶜᶠᶜ(i, j, k, grid, i) + Uᵉ * pair_area⁻¹ᶜᶠᶜ(i, j, k, grid, i+1))
end

const AENC = AbstractRotation{<:ActiveWeightedEnergyConserving}

@inline function x_f_cross_U(i, j, k, grid, coriolis::AENC, U)
    Vˢ, Vⁿ = wet_weighted_Ay_vᶠᶜᶜ(i, j, k, grid, U[2])
    return - (fᶠᶠᵃ(i, j,   k, grid, coriolis) * Vˢ * pair_area⁻¹ᶠᶜᶜ(i, j, k, grid, j) +
              fᶠᶠᵃ(i, j+1, k, grid, coriolis) * Vⁿ * pair_area⁻¹ᶠᶜᶜ(i, j, k, grid, j+1))
end

@inline function y_f_cross_U(i, j, k, grid, coriolis::AENC, U)
    Uʷ, Uᵉ = wet_weighted_Ax_uᶜᶠᶜ(i, j, k, grid, U[1])
    return + (fᶠᶠᵃ(i,   j, k, grid, coriolis) * Uʷ * pair_area⁻¹ᶜᶠᶜ(i, j, k, grid, i) +
              fᶠᶠᵃ(i+1, j, k, grid, coriolis) * Uᵉ * pair_area⁻¹ᶜᶠᶜ(i, j, k, grid, i+1))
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

# As for EnergyConserving, with laterally varying Δz use q = f / h and divide by the horizontal spacing only
@inline triad_f_flux_xᶠᶜᶜ(i, j, k, grid::LaterallyVaryingΔzGrid, coriolis, v) =
    triad_flux_xᶠᶜᶜ(i, j, k, grid, v, corner_potential_vorticityᶠᶠᶜ, fᶠᶠᵃ, coriolis) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)

@inline triad_f_flux_yᶜᶠᶜ(i, j, k, grid::LaterallyVaryingΔzGrid, coriolis, u) =
    triad_flux_yᶜᶠᶜ(i, j, k, grid, u, corner_potential_vorticityᶠᶠᶜ, fᶠᶠᵃ, coriolis) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
