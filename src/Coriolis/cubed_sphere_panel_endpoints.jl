# Panel endpoint fixes of the Coriolis stencils (cs-cgrid notes 12 and 15).
using Oceananigans.OrthogonalSphericalShellGrids: ConformalCubedSpherePanelGridOfSomeKind
using Oceananigans.Operators: Operators, ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ℑyᵃᶜᵃ

const CubePanel = ConformalCubedSpherePanelGridOfSomeKind

# On cube panels average in y to centers first, then in x to faces
for f in (:masked_Ay_qᶜᶠᶜ, :not_peripheral_nodeᶜᶠᶜ)
    @eval @inline Operators.ℑxyᶠᶜᵃ(i, j, k, grid::CubePanel, q::typeof($f), args...) =
        Operators.ℑxᶠᵃᵃ(i, j, k, grid, Operators.ℑyᵃᶜᵃ, q, args...)
end

# Face-to-vertex endpoints are panel edges, not halo rows
@inline function f_ℑx_Ay_vᶠᶠᶜ(i, j, k, grid::CubePanel, coriolis::AbstractRotation, v)
    endpoint = ((i == 1) | (i == grid.Nx+1)) & (j == grid.Ny+1)
    V = ifelse(endpoint,
               (masked_Ay_qᶜᶠᶜ(i, j, k, grid, v) + masked_Ay_qᶜᶠᶜ(i-1, j, k, grid, v)) / 2,
               ℑxᶠᵃᵃ(i, j, k, grid, masked_Ay_qᶜᶠᶜ, v))
    return fᶠᶠᵃ(i, j, k, grid, coriolis) * V
end

@inline function f_ℑy_Ax_uᶠᶠᶜ(i, j, k, grid::CubePanel, coriolis::AbstractRotation, u)
    endpoint = (i == grid.Nx+1) & ((j == 1) | (j == grid.Ny+1))
    U = ifelse(endpoint,
               (masked_Ax_qᶠᶜᶜ(i, j, k, grid, u) + masked_Ax_qᶠᶜᶜ(i, j-1, k, grid, u)) / 2,
               ℑyᵃᶠᵃ(i, j, k, grid, masked_Ax_qᶠᶜᶜ, u))
    return fᶠᶠᵃ(i, j, k, grid, coriolis) * U
end
