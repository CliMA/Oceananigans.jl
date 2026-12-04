#####
##### Energy-conserving vorticity flux for grids whose Δz varies horizontally
#####

@inline active_Ax_qᶠᶜᶜ(i, j, k, grid, u) = ifelse(immersed_peripheral_node(i, j, k, grid, Face(), Center(), Center()), zero(grid), Ax_qᶠᶜᶜ(i, j, k, grid, u))
@inline active_Ay_qᶜᶠᶜ(i, j, k, grid, v) = ifelse(immersed_peripheral_node(i, j, k, grid, Center(), Face(), Center()), zero(grid), Ay_qᶜᶠᶜ(i, j, k, grid, v))

# Mean thickness of the active velocity faces meeting at the corner (i, j): u-faces at (i, j) and (i, j-1),
# v-faces at (i, j) and (i-1, j). If none is active, the mean thickness of the active cells around the corner,
# which the triads of TriadScheme pair with transports of those cells. Zero if no cell is active either.
@inline function corner_thicknessᶠᶠᶜ(i, j, k, grid)
    a₁ = !peripheral_node(i, j,   k, grid, Face(), Center(), Center())
    a₂ = !peripheral_node(i, j-1, k, grid, Face(), Center(), Center())
    a₃ = !peripheral_node(i,   j, k, grid, Center(), Face(), Center())
    a₄ = !peripheral_node(i-1, j, k, grid, Center(), Face(), Center())

    Σh = a₁ * Δzᶠᶜᶜ(i, j,   k, grid) + a₂ * Δzᶠᶜᶜ(i, j-1, k, grid) +
         a₃ * Δzᶜᶠᶜ(i,   j, k, grid) + a₄ * Δzᶜᶠᶜ(i-1, j, k, grid)

    c₁ = !inactive_node(i,   j,   k, grid, Center(), Center(), Center())
    c₂ = !inactive_node(i-1, j,   k, grid, Center(), Center(), Center())
    c₃ = !inactive_node(i,   j-1, k, grid, Center(), Center(), Center())
    c₄ = !inactive_node(i-1, j-1, k, grid, Center(), Center(), Center())

    Σhᶜ = c₁ * Δzᶜᶜᶜ(i,   j,   k, grid) + c₂ * Δzᶜᶜᶜ(i-1, j,   k, grid) +
          c₃ * Δzᶜᶜᶜ(i,   j-1, k, grid) + c₄ * Δzᶜᶜᶜ(i-1, j-1, k, grid)

    Nᵃ = a₁ + a₂ + a₃ + a₄
    return ifelse(Nᵃ > 0, Σh / max(1, Nᵃ), Σhᶜ / max(1, c₁ + c₂ + c₃ + c₄))
end

# Potential vorticity q = ω / h at the corner, where ω(i, j, k, grid, args...) is the relative vorticity ζ or the planetary vorticity f
@inline function corner_potential_vorticityᶠᶠᶜ(i, j, k, grid, ω, args...)
    h = corner_thicknessᶠᶠᶜ(i, j, k, grid)
    return ifelse(h == 0, zero(grid), ω(i, j, k, grid, args...) / ifelse(h == 0, one(h), h))
end

@inline q_ℑx_Ay_vᶠᶠᶜ(i, j, k, grid, v, ω, args...) = corner_potential_vorticityᶠᶠᶜ(i, j, k, grid, ω, args...) * ℑxᶠᵃᵃ(i, j, k, grid, active_Ay_qᶜᶠᶜ, v)
@inline q_ℑy_Ax_uᶠᶠᶜ(i, j, k, grid, u, ω, args...) = corner_potential_vorticityᶠᶠᶜ(i, j, k, grid, ω, args...) * ℑyᵃᶠᵃ(i, j, k, grid, active_Ax_qᶠᶜᶜ, u)

# Sadourny (1975) energy-conserving flux of q = ω / h for the transports 𝒰 = Aˣ u and 𝒱 = Aʸ v:
# the work Σ Δx Aˣ u ℑʸ(q ℑˣ𝒱) / Δx - Σ Δy Aʸ v ℑˣ(q ℑʸ𝒰) / Δy cancels corner by corner for any Δz.
@inline vorticity_flux_xᶠᶜᶜ(i, j, k, grid, v, ω, args...) = ℑyᵃᶜᵃ(i, j, k, grid, q_ℑx_Ay_vᶠᶠᶜ, v, ω, args...) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)

@inline vorticity_flux_yᶜᶠᶜ(i, j, k, grid, u, ω, args...) = ℑxᶜᵃᵃ(i, j, k, grid, q_ℑy_Ax_uᶠᶠᶜ, u, ω, args...) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
