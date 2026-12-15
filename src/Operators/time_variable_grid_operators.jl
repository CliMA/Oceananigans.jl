using Oceananigans.Grids: Grids, AbstractMutableGrid, MutableVerticalDiscretization,
                          rnode

#####
##### MutableVerticalDiscretization-specific vertical spacing functions
#####

const AMG = AbstractMutableGrid

# Fallbacks
@inline σⁿ(i, j, k, grid, ℓx, ℓy, ℓz) = one(grid)
@inline σ⁻(i, j, k, grid, ℓx, ℓy, ℓz) = one(grid)

@inline σⁿ(i, j, k, grid::AMG, ::C, ::C, ℓz) = @inbounds grid.z.σᶜᶜⁿ[i, j, 1]
@inline σⁿ(i, j, k, grid::AMG, ::F, ::C, ℓz) = @inbounds grid.z.σᶠᶜⁿ[i, j, 1]
@inline σⁿ(i, j, k, grid::AMG, ::C, ::F, ℓz) = @inbounds grid.z.σᶜᶠⁿ[i, j, 1]
@inline σⁿ(i, j, k, grid::AMG, ::F, ::F, ℓz) = @inbounds grid.z.σᶠᶠⁿ[i, j, 1]

@inline σ⁻¹ⁿ(i, j, k, grid, ℓx, ℓy, ℓz) = one(grid)

@inline σ⁻¹ⁿ(i, j, k, grid::AMG, ::C, ::C, ℓz) = @inbounds grid.z.σ⁻¹ᶜᶜⁿ[i, j, 1]
@inline σ⁻¹ⁿ(i, j, k, grid::AMG, ::F, ::C, ℓz) = @inbounds grid.z.σ⁻¹ᶠᶜⁿ[i, j, 1]
@inline σ⁻¹ⁿ(i, j, k, grid::AMG, ::C, ::F, ℓz) = @inbounds grid.z.σ⁻¹ᶜᶠⁿ[i, j, 1]
@inline σ⁻¹ⁿ(i, j, k, grid::AMG, ::F, ::F, ℓz) = @inbounds grid.z.σ⁻¹ᶠᶠⁿ[i, j, 1]

# The stretching perturbation ε = η / h = σ - 1, stored so that it is never recovered from σ
@inline εⁿ(i, j, k, grid, ℓx, ℓy, ℓz) = zero(grid)
@inline ε⁻(i, j, k, grid, ℓx, ℓy, ℓz) = zero(grid)
@inline ε⁰(i, j, k, grid, ℓx, ℓy, ℓz) = zero(grid)

@inline εⁿ(i, j, k, grid::AMG, ::C, ::C, ℓz) = @inbounds grid.z.εᶜᶜⁿ[i, j, 1]
@inline εⁿ(i, j, k, grid::AMG, ::F, ::C, ℓz) = @inbounds grid.z.εᶠᶜⁿ[i, j, 1]
@inline εⁿ(i, j, k, grid::AMG, ::C, ::F, ℓz) = @inbounds grid.z.εᶜᶠⁿ[i, j, 1]
@inline εⁿ(i, j, k, grid::AMG, ::F, ::F, ℓz) = @inbounds grid.z.εᶠᶠⁿ[i, j, 1]

# The previous and the step-start values are needed only at centers
@inline ε⁻(i, j, k, grid::AMG, ::C, ::C, ℓz) = @inbounds grid.z.εᶜᶜ⁻[i, j, 1]
@inline ε⁰(i, j, k, grid::AMG, ::C, ::C, ℓz) = @inbounds grid.z.εᶜᶜ⁰[i, j, 1]
@inline σ⁻(i, j, k, grid::AMG, ::C, ::C, ℓz) = @inbounds 1 + grid.z.εᶜᶜ⁻[i, j, 1]

@inline ∂t_σ(i, j, k, grid)      = zero(grid)
@inline ∂t_σ(i, j, k, grid::AMG) = @inbounds grid.z.∂t_σ[i, j, 1]

####
#### Vertical spacing functions
####

const MRG = RectilinearGrid{<:Any, <:Any, <:Any, <:Any, <:MutableVerticalDiscretization}
const MLLG = LatitudeLongitudeGrid{<:Any, <:Any, <:Any, <:Any, <:MutableVerticalDiscretization}
const MOSG = OrthogonalSphericalShellGrid{<:Any, <:Any, <:Any, <:Any, <:MutableVerticalDiscretization}

superscript_location(s::Symbol) = s == :ᶜ ? :Center : :Face

for LX in (:ᶠ, :ᶜ), LY in (:ᶠ, :ᶜ), LZ in (:ᶠ, :ᶜ)
    zspacing = Symbol(:Δz, LX, LY, LZ)
    rspacing = Symbol(:Δr, LX, LY, LZ)

    rcp_zspacing = Symbol(:Δz⁻¹, LX, LY, LZ)
    rcp_rspacing = Symbol(:Δr⁻¹, LX, LY, LZ)

    ℓx = superscript_location(LX)
    ℓy = superscript_location(LY)
    ℓz = superscript_location(LZ)

    @eval begin
        @inline $zspacing(i, j, k, grid::MRG)  = $rspacing(i, j, k, grid) * σⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())
        @inline $zspacing(i, j, k, grid::MLLG) = $rspacing(i, j, k, grid) * σⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())
        @inline $zspacing(i, j, k, grid::MOSG) = $rspacing(i, j, k, grid) * σⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())

        @inline $rcp_zspacing(i, j, k, grid::MRG)  = $rcp_rspacing(i, j, k, grid) * σ⁻¹ⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())
        @inline $rcp_zspacing(i, j, k, grid::MLLG) = $rcp_rspacing(i, j, k, grid) * σ⁻¹ⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())
        @inline $rcp_zspacing(i, j, k, grid::MOSG) = $rcp_rspacing(i, j, k, grid) * σ⁻¹ⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())
    end
end

# znode for an AbstractMutableGrid grid is the reference node (`rnode`) scaled by the derivative with respect to the reference (σⁿ)
# added to the surface value of `z` (which we here call ηⁿ)
@inline Grids.znode(i, j, k, grid::AMG, ::C, ::C, ℓz) = rnode(i, j, k, grid, C(), C(), ℓz) * σⁿ(i, j, k, grid, C(), C(), ℓz) + @inbounds grid.z.ηⁿ[i, j, 1]
@inline Grids.znode(i, j, k, grid::AMG, ::F, ::C, ℓz) = rnode(i, j, k, grid, F(), C(), ℓz) * σⁿ(i, j, k, grid, F(), C(), ℓz) +  ℑxᶠᵃᵃ(i, j, 1, grid, grid.z.ηⁿ)
@inline Grids.znode(i, j, k, grid::AMG, ::C, ::F, ℓz) = rnode(i, j, k, grid, C(), F(), ℓz) * σⁿ(i, j, k, grid, C(), F(), ℓz) +  ℑyᵃᶠᵃ(i, j, 1, grid, grid.z.ηⁿ)
@inline Grids.znode(i, j, k, grid::AMG, ::F, ::F, ℓz) = rnode(i, j, k, grid, F(), F(), ℓz) * σⁿ(i, j, k, grid, F(), F(), ℓz) + ℑxyᶠᶠᵃ(i, j, 1, grid, grid.z.ηⁿ)
