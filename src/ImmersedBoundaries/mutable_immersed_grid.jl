using Oceananigans.Grids: AbstractUnderlyingGrid, Bounded, Center, Closed, Face, FaceFolded,
                          MutableVerticalDiscretization, Periodic, TwoSided, column_depthᶜᶜᵃ, column_depthᶜᶠᵃ,
                          column_depthᶠᶜᵃ, column_depthᶠᶠᵃ, znode
using Oceananigans.Operators
using Oceananigans.Operators: MLLG, MOSG, MRG, north_fold_index, superscript_location, Δx⁻¹ᶜᶜᶜ, Δx⁻¹ᶜᶜᶠ, Δx⁻¹ᶜᶠᶜ,
                              Δx⁻¹ᶜᶠᶠ, Δx⁻¹ᶠᶜᶜ, Δx⁻¹ᶠᶜᶠ, Δx⁻¹ᶠᶠᶜ, Δy⁻¹ᶜᶜᶜ, Δy⁻¹ᶜᶜᶠ, Δy⁻¹ᶜᶠᶜ, Δy⁻¹ᶜᶠᶠ, Δy⁻¹ᶠᶜᶜ, Δy⁻¹ᶠᶜᶠ,
                              Δy⁻¹ᶠᶠᶜ, δxᶜᶜᶜ, δxᶜᶜᶠ, δxᶜᶠᶜ, δxᶜᶠᶠ, δxᶠᶜᶜ, δxᶠᶜᶠ, δxᶠᶠᶜ, δyᶜᶜᶜ, δyᶜᶜᶠ, δyᶜᶠᶜ, δyᶜᶠᶠ,
                              δyᶠᶜᶜ, δyᶠᶜᶠ, δyᶠᶠᶜ, ε⁰, ε⁻, εⁿ, σ⁻, σ⁻¹ⁿ, σⁿ, ℑxzᶜᵃᶜ, ℑxzᶠᵃᶜ, ℑxzᶠᵃᶠ, ℑyzᵃᶜᶜ, ℑyzᵃᶠᶜ,
                              ℑyzᵃᶠᶠ, not_peripheral_node, ∂t_σ,
                              ∂x_zᶜᶜᶜ, ∂x_zᶜᶠᶜ, ∂x_zᶠᶜᶜ, ∂x_zᶠᶜᶠ, ∂x_zᶠᶠᶜ, ∂y_zᶜᶜᶜ, ∂y_zᶜᶠᶜ, ∂y_zᶜᶠᶠ, ∂y_zᶠᶜᶜ, ∂y_zᶠᶠᶜ,
                              ∂zᶜᶜᶜ, ∂zᶜᶜᶠ, ∂zᶜᶠᶠ, ∂zᶠᶜᶠ, ∂zᶠᶠᶠ

const UnderlyingMutableGrid{FT, TX, TY} = AbstractUnderlyingGrid{FT, TX, TY, <:Bounded, <:MutableVerticalDiscretization}
const MutableImmersedGrid{FT, TX, TY}   = ImmersedBoundaryGrid{FT, TX, TY, <:Bounded, <:UnderlyingMutableGrid}
const MutableGridOfSomeKind{FT, TX, TY} = Union{MutableImmersedGrid{FT, TX, TY}, UnderlyingMutableGrid{FT, TX, TY}}

# Grids whose Δz varies horizontally: partial cells, or z-star under a varying free surface
const LaterallyVaryingΔzGrid = Union{PCBIBG, MutableGridOfSomeKind}

@inline mutable_column_depth(h, η) = ifelse(h == 0, zero(h), h + η)

@inline Grids.column_depthᶜᶜᵃ(i, j, k, grid::MutableGridOfSomeKind, η) = mutable_column_depth(static_column_depthᶜᶜᵃ(i, j, grid), @inbounds η[i, j, k])
@inline Grids.column_depthᶠᶜᵃ(i, j, k, grid::MutableGridOfSomeKind, η) = mutable_column_depth(static_column_depthᶠᶜᵃ(i, j, grid),  ℑxᶠᵃᵃ(i, j, k, grid, η))
@inline Grids.column_depthᶜᶠᵃ(i, j, k, grid::MutableGridOfSomeKind, η) = mutable_column_depth(static_column_depthᶜᶠᵃ(i, j, grid),  ℑyᵃᶠᵃ(i, j, k, grid, η))
@inline Grids.column_depthᶠᶠᵃ(i, j, k, grid::MutableGridOfSomeKind, η) = mutable_column_depth(static_column_depthᶠᶠᵃ(i, j, grid), ℑxyᶠᶠᵃ(i, j, k, grid, η))

# The stretching perturbation ε = η / h = σ - 1. Dry columns (h = 0) have σ = 1, so that ε = 0.
@inline stretching_perturbation(h, η) = ifelse(h == 0, zero(h), η / h)

@inline stretching_perturbationᶜᶜᵃ(i, j, k, grid, η) = stretching_perturbation(static_column_depthᶜᶜᵃ(i, j, grid), @inbounds η[i, j, k])
@inline stretching_perturbationᶠᶜᵃ(i, j, k, grid, η) = stretching_perturbation(static_column_depthᶠᶜᵃ(i, j, grid),  ℑxᶠᵃᵃ(i, j, k, grid, η))
@inline stretching_perturbationᶜᶠᵃ(i, j, k, grid, η) = stretching_perturbation(static_column_depthᶜᶠᵃ(i, j, grid),  ℑyᵃᶠᵃ(i, j, k, grid, η))
@inline stretching_perturbationᶠᶠᵃ(i, j, k, grid, η) = stretching_perturbation(static_column_depthᶠᶠᵃ(i, j, grid), ℑxyᶠᶠᵃ(i, j, k, grid, η))

@inline stretching_perturbationᶜᶜᵃ(i, j, k, grid::MutableGridOfSomeKind) = εⁿ(i, j, k, grid, c, c, c)

const MutableImmersedTopGrid = ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Bounded, <:UnderlyingMutableGrid,
                                                    <:Union{GridFittedWithTop, PartialCellWithTop}}

# The moving depth of a face with static depth `h` between columns (i⁻, j⁻) and (i, j)
@inline mutable_column_depth(h, i⁻, j⁻, i, j, k, grid, η) = @inbounds mutable_column_depth(h, (η[i⁻, j⁻, k] + η[i, j, k]) / 2)

# Beneath a top, adjacent columns can differ in depth by far more than their face, which then stretches with its columns
@inline mutable_column_depth(h, i⁻, j⁻, i, j, k, grid::MutableImmersedTopGrid, η) =
    h * (σⁿ(i⁻, j⁻, k, grid, η) + σⁿ(i, j, k, grid, η)) / 2

# The thin-face rule H = h · mean(σ), as a method of the existing `σⁿ`
@inline function Operators.σⁿ(i, j, k, grid, η)
    h = static_column_depthᶜᶜᵃ(i, j, grid)
    return @inbounds ifelse(h == 0, one(grid), (h + η[i, j, k]) / h)
end

@inline Grids.column_depthᶠᶜᵃ(i, j, k, grid::MutableImmersedTopGrid, η) = static_column_depthᶠᶜᵃ(i, j, grid) * ℑxᶠᵃᵃ(i, j, k, grid, σⁿ, η)
@inline Grids.column_depthᶜᶠᵃ(i, j, k, grid::MutableImmersedTopGrid, η) = static_column_depthᶜᶠᵃ(i, j, grid) * ℑyᵃᶠᵃ(i, j, k, grid, σⁿ, η)
@inline Grids.column_depthᶠᶠᵃ(i, j, k, grid::MutableImmersedTopGrid, η) = static_column_depthᶠᶠᵃ(i, j, grid) * ℑxyᶠᶠᵃ(i, j, k, grid, σⁿ, η)

# The same rule for the stretching perturbation: a wet face takes the mean of its columns
@inline stretching_perturbationᶠᶜᵃ(i, j, k, grid::MutableImmersedTopGrid, η) = ifelse(static_column_depthᶠᶜᵃ(i, j, grid) == 0, zero(grid),  ℑxᶠᵃᵃ(i, j, k, grid, stretching_perturbationᶜᶜᵃ, η))
@inline stretching_perturbationᶜᶠᵃ(i, j, k, grid::MutableImmersedTopGrid, η) = ifelse(static_column_depthᶜᶠᵃ(i, j, grid) == 0, zero(grid),  ℑyᵃᶠᵃ(i, j, k, grid, stretching_perturbationᶜᶜᵃ, η))
@inline stretching_perturbationᶠᶠᵃ(i, j, k, grid::MutableImmersedTopGrid, η) = ifelse(static_column_depthᶠᶠᵃ(i, j, grid) == 0, zero(grid), ℑxyᶠᶠᵃ(i, j, k, grid, stretching_perturbationᶜᶜᵃ, η))

# With z = r σ + η and σ = 1 + ε, a surface of constant `r` is displaced by z - r = ε r + η
@inline Grids.level_displacementᶜᶜᵃ(i, j, r, grid::MutableGridOfSomeKind) = @inbounds grid.z.εᶜᶜⁿ[i, j, 1] * r + grid.z.ηⁿ[i, j, 1]

# Convenience methods
@inline Grids.column_depthᶜᶜᵃ(i, j, grid) = static_column_depthᶜᶜᵃ(i, j, grid)
@inline Grids.column_depthᶜᶠᵃ(i, j, grid) = static_column_depthᶜᶠᵃ(i, j, grid)
@inline Grids.column_depthᶠᶜᵃ(i, j, grid) = static_column_depthᶠᶜᵃ(i, j, grid)
@inline Grids.column_depthᶠᶠᵃ(i, j, grid) = static_column_depthᶠᶠᵃ(i, j, grid)

@inline Grids.column_depthᶜᶜᵃ(i, j, grid::MutableGridOfSomeKind) = column_depthᶜᶜᵃ(i, j, 1, grid, grid.z.ηⁿ)
@inline Grids.column_depthᶜᶠᵃ(i, j, grid::MutableGridOfSomeKind) = column_depthᶜᶠᵃ(i, j, 1, grid, grid.z.ηⁿ)
@inline Grids.column_depthᶠᶜᵃ(i, j, grid::MutableGridOfSomeKind) = column_depthᶠᶜᵃ(i, j, 1, grid, grid.z.ηⁿ)
@inline Grids.column_depthᶠᶠᵃ(i, j, grid::MutableGridOfSomeKind) = column_depthᶠᶠᵃ(i, j, 1, grid, grid.z.ηⁿ)

# Three dimensional column_depth methods for use in `KernelOperations`
@inline Grids.column_depthᶜᶜᵃ(i, j, k, grid) = static_column_depthᶜᶜᵃ(i, j, grid)
@inline Grids.column_depthᶜᶠᵃ(i, j, k, grid) = static_column_depthᶜᶠᵃ(i, j, grid)
@inline Grids.column_depthᶠᶜᵃ(i, j, k, grid) = static_column_depthᶠᶜᵃ(i, j, grid)
@inline Grids.column_depthᶠᶠᵃ(i, j, k, grid) = static_column_depthᶠᶠᵃ(i, j, grid)

@inline Grids.column_depthᶜᶜᵃ(i, j, k, grid::MutableGridOfSomeKind) = column_depthᶜᶜᵃ(i, j, 1, grid, grid.z.ηⁿ)
@inline Grids.column_depthᶜᶠᵃ(i, j, k, grid::MutableGridOfSomeKind) = column_depthᶜᶠᵃ(i, j, 1, grid, grid.z.ηⁿ)
@inline Grids.column_depthᶠᶜᵃ(i, j, k, grid::MutableGridOfSomeKind) = column_depthᶠᶜᵃ(i, j, 1, grid, grid.z.ηⁿ)
@inline Grids.column_depthᶠᶠᵃ(i, j, k, grid::MutableGridOfSomeKind) = column_depthᶠᶠᵃ(i, j, 1, grid, grid.z.ηⁿ)

# Topology - aware column height (used for the SplitExplicitFreeSurface)

@inline column_depthTᶠᶜᵃ(i, j, k, grid::AbstractGrid, η) = column_depthᶠᶜᵃ(i, j, k, grid, η)
@inline column_depthTᶜᶠᵃ(i, j, k, grid::AbstractGrid, η) = column_depthᶜᶠᵃ(i, j, k, grid, η)

const AMGXP = MutableGridOfSomeKind{<:Any, Periodic}
const AMGXB = MutableGridOfSomeKind{<:Any, <:TwoSided{Closed}}

const AMGYP = MutableGridOfSomeKind{<:Any, <:Any, Periodic}
const AMGYS = MutableGridOfSomeKind{<:Any, <:Any, TwoSided{L, R}} where {L, R}
const AMGYF = MutableGridOfSomeKind{<:Any, <:Any, TwoSided{L, FaceFolded}} where L

# Enforce Periodic conditions for column depth
@inline column_depthTᶠᶜᵃ(i, j, k, grid::AMGXP, η) = mutable_column_depth(static_column_depthᶠᶜᵃ(i, j, grid), ifelse(i == 1, grid.Nx, i - 1), j, i, j, k, grid, η)
@inline column_depthTᶜᶠᵃ(i, j, k, grid::AMGYP, η) = mutable_column_depth(static_column_depthᶜᶠᵃ(i, j, grid), i, ifelse(j == 1, grid.Ny, j - 1), i, j, k, grid, η)

# Enforce boundary conditions on a left wall
@inline column_depthTᶠᶜᵃ(i, j, k, grid::AMGXB, η) = mutable_column_depth(static_column_depthᶠᶜᵃ(i, j, grid), ifelse(i == 1, i, i - 1), j, i, j, k, grid, η)
@inline column_depthTᶜᶠᵃ(i, j, k, grid::AMGYS{L}, η) where L = mutable_column_depth(static_column_depthᶜᶠᵃ(i, j, grid), i, ifelse((L === Closed) & (j == 1), j, j - 1), i, j, k, grid, η)

@inline function column_depthTᶜᶠᵃ(i, j, k, grid::AMGYF{L}, η) where L
    fold = j == grid.Ny + 1
    i⁺ = ifelse(fold, north_fold_index(i, grid), i)
    j⁺ = ifelse(fold, grid.Ny, j)
    return mutable_column_depth(static_column_depthᶜᶠᵃ(i, j, grid), i, ifelse((L === Closed) & (j == 1), j, j - 1), i⁺, j⁺, k, grid, η)
end

# Fallbacks
@inline Operators.σⁿ(i, j, k, ibg::IBG, ℓx, ℓy, ℓz) = σⁿ(i, j, k, ibg.underlying_grid, ℓx, ℓy, ℓz)
@inline Operators.σ⁻(i, j, k, ibg::IBG, ℓx, ℓy, ℓz) = σ⁻(i, j, k, ibg.underlying_grid, ℓx, ℓy, ℓz)
@inline Operators.σ⁻¹ⁿ(i, j, k, ibg::IBG, ℓx, ℓy, ℓz) = σ⁻¹ⁿ(i, j, k, ibg.underlying_grid, ℓx, ℓy, ℓz)

@inline Operators.εⁿ(i, j, k, ibg::IBG, ℓx, ℓy, ℓz) = εⁿ(i, j, k, ibg.underlying_grid, ℓx, ℓy, ℓz)
@inline Operators.ε⁻(i, j, k, ibg::IBG, ℓx, ℓy, ℓz) = ε⁻(i, j, k, ibg.underlying_grid, ℓx, ℓy, ℓz)
@inline Operators.ε⁰(i, j, k, ibg::IBG, ℓx, ℓy, ℓz) = ε⁰(i, j, k, ibg.underlying_grid, ℓx, ℓy, ℓz)

@inline Operators.∂t_σ(i, j, k, ibg::IBG) = ∂t_σ(i, j, k, ibg.underlying_grid)

# Extend the 3D vertical spacing operators on an Immersed Mutable grid
const IMRG  = ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:MRG}
const IMLLG = ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:MLLG}
const IMOSG = ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:MOSG}

for LX in (:ᶠ, :ᶜ), LY in (:ᶠ, :ᶜ), LZ in (:ᶠ, :ᶜ)
    zspacing = Symbol(:Δz, LX, LY, LZ)
    rspacing = Symbol(:Δr, LX, LY, LZ)

    rcp_zspacing = Symbol(:Δz⁻¹, LX, LY, LZ)
    rcp_rspacing = Symbol(:Δr⁻¹, LX, LY, LZ)

    ℓx = superscript_location(LX)
    ℓy = superscript_location(LY)
    ℓz = superscript_location(LZ)

    @eval begin
        using Oceananigans.Operators: $rspacing, $rcp_rspacing

        @inline Operators.$zspacing(i, j, k, grid::IMRG)  = $rspacing(i, j, k, grid) * σⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())
        @inline Operators.$zspacing(i, j, k, grid::IMLLG) = $rspacing(i, j, k, grid) * σⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())
        @inline Operators.$zspacing(i, j, k, grid::IMOSG) = $rspacing(i, j, k, grid) * σⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())

        @inline Operators.$rcp_zspacing(i, j, k, grid::IMRG)  = $rcp_rspacing(i, j, k, grid) * σ⁻¹ⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())
        @inline Operators.$rcp_zspacing(i, j, k, grid::IMLLG) = $rcp_rspacing(i, j, k, grid) * σ⁻¹ⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())
        @inline Operators.$rcp_zspacing(i, j, k, grid::IMOSG) = $rcp_rspacing(i, j, k, grid) * σ⁻¹ⁿ(i, j, k, grid, $ℓx(), $ℓy(), $ℓz())
    end
end

#####
##### Chain-rule-correct horizontal derivatives for MutableImmersedGrid
#####
##### Forward to underlying grid which has the actual chain-rule implementation.
#####

#####
##### Generalized coordinate derivatives for mutable vertical grids
#####
##### For z-star coordinates where z(ξ, η, r, t) = η_fs + σ·r, derivatives transform as:
#####
##### Horizontal derivatives (chain rule):
#####   ∂ϕ/∂x|_z = ∂ϕ/∂x|_r - (∂z/∂x|_r)(∂ϕ/∂z)
#####   ∂ϕ/∂y|_z = ∂ϕ/∂y|_r - (∂z/∂y|_r)(∂ϕ/∂z)
#####
##### Vertical derivatives (stretching):
#####   ∂ϕ/∂z = (1/σ)(∂ϕ/∂r)
#####
##### Note: Vertical derivatives are already correct because Δz = σ·Δr is used
##### in the spacing operators for mutable grids (see time_variable_grid_operators.jl).
#####
##### The grid slopes ∂z/∂x|_r and ∂z/∂y|_r are computed using difference operators
##### (not derivatives) to avoid recursion.
#####

const AMG = MutableGridOfSomeKind
const C = Center
const F = Face

# z★ stretches about the top height
@inline top_height(i, j, k, grid) = top_height(i, j, grid)

@inline function Grids.znode(i, j, k, grid::MutableImmersedTopGrid, ::C, ::C, ℓz)
    zᵗ = top_height(i, j, grid)
    η  = @inbounds grid.z.ηⁿ[i, j, 1]
    σ  = σⁿ(i, j, k, grid, C(), C(), ℓz)
    r  = rnode(i, j, k, grid, C(), C(), ℓz)
    return zᵗ + η + σ * (r - zᵗ)
end

@inline function Grids.znode(i, j, k, grid::MutableImmersedTopGrid, ::F, ::C, ℓz)
    zᵗ = ℑxᶠᵃᵃ(i, j, 1, grid, top_height)
    η  = ℑxᶠᵃᵃ(i, j, 1, grid, grid.z.ηⁿ)
    σ  = σⁿ(i, j, k, grid, F(), C(), ℓz)
    r  = rnode(i, j, k, grid, F(), C(), ℓz)
    return zᵗ + η + σ * (r - zᵗ)
end

@inline function Grids.znode(i, j, k, grid::MutableImmersedTopGrid, ::C, ::F, ℓz)
    zᵗ = ℑyᵃᶠᵃ(i, j, 1, grid, top_height)
    η  = ℑyᵃᶠᵃ(i, j, 1, grid, grid.z.ηⁿ)
    σ  = σⁿ(i, j, k, grid, C(), F(), ℓz)
    r  = rnode(i, j, k, grid, C(), F(), ℓz)
    return zᵗ + η + σ * (r - zᵗ)
end

@inline function Grids.znode(i, j, k, grid::MutableImmersedTopGrid, ::F, ::F, ℓz)
    zᵗ = ℑxyᶠᶠᵃ(i, j, 1, grid, top_height)
    η  = ℑxyᶠᶠᵃ(i, j, 1, grid, grid.z.ηⁿ)
    σ  = σⁿ(i, j, k, grid, F(), F(), ℓz)
    r  = rnode(i, j, k, grid, F(), F(), ℓz)
    return zᵗ + η + σ * (r - zᵗ)
end

#####
##### Grid slope functions: ∂z/∂x|_r and ∂z/∂y|_r at various staggerings
#####
##### A surface of constant `r` lies at z = r + ε r + s, where s = z(r = 0) is the displacement of the
##### surface r = 0, so that its height changes by δz|_r = r δε + δs between two columns.
#####

@inline surface_displacement(i, j, k, grid, ::C, ::C) = @inbounds grid.z.ηⁿ[i, j, 1]
@inline surface_displacement(i, j, k, grid, ::F, ::C) = ℑxᶠᵃᵃ(i, j, 1, grid, grid.z.ηⁿ)
@inline surface_displacement(i, j, k, grid, ::C, ::F) = ℑyᵃᶠᵃ(i, j, 1, grid, grid.z.ηⁿ)
@inline surface_displacement(i, j, k, grid, ::F, ::F) = ℑxyᶠᶠᵃ(i, j, 1, grid, grid.z.ηⁿ)

# z★ stretches about the top height zᵗ, so that s = η - ε zᵗ
@inline surface_displacement(i, j, k, grid::MutableImmersedTopGrid, ::C, ::C) = @inbounds grid.z.ηⁿ[i, j, 1] - εⁿ(i, j, k, grid, C(), C(), C()) * top_height(i, j, grid)
@inline surface_displacement(i, j, k, grid::MutableImmersedTopGrid, ::F, ::C) = ℑxᶠᵃᵃ(i, j, 1, grid, grid.z.ηⁿ) - εⁿ(i, j, k, grid, F(), C(), C()) * ℑxᶠᵃᵃ(i, j, 1, grid, top_height)
@inline surface_displacement(i, j, k, grid::MutableImmersedTopGrid, ::C, ::F) = ℑyᵃᶠᵃ(i, j, 1, grid, grid.z.ηⁿ) - εⁿ(i, j, k, grid, C(), F(), C()) * ℑyᵃᶠᵃ(i, j, 1, grid, top_height)
@inline surface_displacement(i, j, k, grid::MutableImmersedTopGrid, ::F, ::F) = ℑxyᶠᶠᵃ(i, j, 1, grid, grid.z.ηⁿ) - εⁿ(i, j, k, grid, F(), F(), C()) * ℑxyᶠᶠᵃ(i, j, 1, grid, top_height)

# δz|_r between the nodes at (ℓx, ℓy, ℓz) that the difference operator `δ` takes
@inline level_height_difference(δ, i, j, k, grid, ℓx, ℓy, ℓz) = rnode(i, j, k, grid, ℓx, ℓy, ℓz) * δ(i, j, k, grid, εⁿ, ℓx, ℓy, ℓz) + δ(i, j, k, grid, surface_displacement, ℓx, ℓy)

# x-direction slopes at different staggerings
@inline Operators.∂x_zᶠᶜᶜ(i, j, k, grid::AMG) = level_height_difference(δxᶠᶜᶜ, i, j, k, grid, C(), C(), C()) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline Operators.∂x_zᶜᶜᶜ(i, j, k, grid::AMG) = level_height_difference(δxᶜᶜᶜ, i, j, k, grid, F(), C(), C()) * Δx⁻¹ᶜᶜᶜ(i, j, k, grid)
@inline Operators.∂x_zᶠᶜᶠ(i, j, k, grid::AMG) = level_height_difference(δxᶠᶜᶠ, i, j, k, grid, C(), C(), F()) * Δx⁻¹ᶠᶜᶠ(i, j, k, grid)
@inline Operators.∂x_zᶜᶠᶜ(i, j, k, grid::AMG) = level_height_difference(δxᶜᶠᶜ, i, j, k, grid, F(), F(), C()) * Δx⁻¹ᶜᶠᶜ(i, j, k, grid)
@inline Operators.∂x_zᶠᶠᶜ(i, j, k, grid::AMG) = level_height_difference(δxᶠᶠᶜ, i, j, k, grid, C(), F(), C()) * Δx⁻¹ᶠᶠᶜ(i, j, k, grid)
@inline Operators.∂x_zᶜᶜᶠ(i, j, k, grid::AMG) = level_height_difference(δxᶜᶜᶠ, i, j, k, grid, F(), C(), F()) * Δx⁻¹ᶜᶜᶠ(i, j, k, grid)
@inline Operators.∂x_zᶜᶠᶠ(i, j, k, grid::AMG) = level_height_difference(δxᶜᶠᶠ, i, j, k, grid, F(), F(), F()) * Δx⁻¹ᶜᶠᶠ(i, j, k, grid)

# y-direction slopes at different staggerings
@inline Operators.∂y_zᶜᶠᶜ(i, j, k, grid::AMG) = level_height_difference(δyᶜᶠᶜ, i, j, k, grid, C(), C(), C()) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
@inline Operators.∂y_zᶜᶜᶜ(i, j, k, grid::AMG) = level_height_difference(δyᶜᶜᶜ, i, j, k, grid, C(), F(), C()) * Δy⁻¹ᶜᶜᶜ(i, j, k, grid)
@inline Operators.∂y_zᶜᶠᶠ(i, j, k, grid::AMG) = level_height_difference(δyᶜᶠᶠ, i, j, k, grid, C(), C(), F()) * Δy⁻¹ᶜᶠᶠ(i, j, k, grid)
@inline Operators.∂y_zᶠᶜᶜ(i, j, k, grid::AMG) = level_height_difference(δyᶠᶜᶜ, i, j, k, grid, F(), F(), C()) * Δy⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline Operators.∂y_zᶠᶠᶜ(i, j, k, grid::AMG) = level_height_difference(δyᶠᶠᶜ, i, j, k, grid, F(), C(), C()) * Δy⁻¹ᶠᶠᶜ(i, j, k, grid)
@inline Operators.∂y_zᶜᶜᶠ(i, j, k, grid::AMG) = level_height_difference(δyᶜᶜᶠ, i, j, k, grid, C(), F(), F()) * Δy⁻¹ᶜᶜᶠ(i, j, k, grid)
@inline Operators.∂y_zᶠᶜᶠ(i, j, k, grid::AMG) = level_height_difference(δyᶠᶜᶠ, i, j, k, grid, F(), F(), F()) * Δy⁻¹ᶠᶜᶠ(i, j, k, grid)

#####
##### Disambiguation for Number arguments (derivative of a constant is zero)
#####

@inline Operators.∂xᶠᶜᶜ(i, j, k, grid::AMG, c::Number) = zero(grid)
@inline Operators.∂xᶜᶜᶜ(i, j, k, grid::AMG, c::Number) = zero(grid)
@inline Operators.∂xᶠᶜᶠ(i, j, k, grid::AMG, c::Number) = zero(grid)
@inline Operators.∂xᶜᶠᶜ(i, j, k, grid::AMG, c::Number) = zero(grid)
@inline Operators.∂xᶠᶠᶜ(i, j, k, grid::AMG, c::Number) = zero(grid)

@inline Operators.∂yᶜᶠᶜ(i, j, k, grid::AMG, c::Number) = zero(grid)
@inline Operators.∂yᶜᶜᶜ(i, j, k, grid::AMG, c::Number) = zero(grid)
@inline Operators.∂yᶜᶠᶠ(i, j, k, grid::AMG, c::Number) = zero(grid)
@inline Operators.∂yᶠᶜᶜ(i, j, k, grid::AMG, c::Number) = zero(grid)
@inline Operators.∂yᶠᶠᶜ(i, j, k, grid::AMG, c::Number) = zero(grid)

#####
##### Chain-rule-correct x-derivatives: ∂ϕ/∂x|_z = ∂ϕ/∂x|_r - (∂z/∂x|_r)(∂ϕ/∂z)
#####

# Pressure is integrated on the underlying grid, and ∂z vanishes on peripheral faces
@inline active_∂z(i, j, k, grid, args...) = ifelse(peripheral_node(i, j, k, grid, c, c, f), zero(grid), ∂zᶜᶜᶠ(i, j, k, grid.underlying_grid, args...))

@inline function Operators.ℑxzᶠᵃᶜ(i, j, k, grid::MutableImmersedTopGrid, ::typeof(∂zᶜᶜᶠ), args...)
    N = ℑxzᶠᵃᶜ(i, j, k, grid, not_peripheral_node, c, c, f)
    return ifelse(N == 0, zero(grid), ℑxzᶠᵃᶜ(i, j, k, grid, active_∂z, args...) / N)
end

# ∂xᶠᶜᶜ: tracer/buoyancy/pressure x-derivatives (most common)
@inline function Operators.∂xᶠᶜᶜ(i, j, k, grid::AMG, ϕ)
    ∂x_at_r = δxᶠᶜᶜ(i, j, k, grid, ϕ) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    ∂z_ϕ = ℑxzᶠᵃᶜ(i, j, k, grid, ∂zᶜᶜᶠ, ϕ)
    ∂x_z = ∂x_zᶠᶜᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Operators.∂xᶠᶜᶜ(i, j, k, grid::AMG, f::Function, args...)
    ∂x_at_r = δxᶠᶜᶜ(i, j, k, grid, f, args...) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    ∂z_ϕ = ℑxzᶠᵃᶜ(i, j, k, grid, ∂zᶜᶜᶠ, f, args...)
    ∂x_z = ∂x_zᶠᶜᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

# ∂xᶜᶜᶜ: filtered velocity derivatives (Smagorinsky)
@inline function Operators.∂xᶜᶜᶜ(i, j, k, grid::AMG, ϕ)
    ∂x_at_r = δxᶜᶜᶜ(i, j, k, grid, ϕ) * Δx⁻¹ᶜᶜᶜ(i, j, k, grid)
    ∂z_ϕ = ℑxzᶜᵃᶜ(i, j, k, grid, ∂zᶠᶜᶠ, ϕ)
    ∂x_z = ∂x_zᶜᶜᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Operators.∂xᶜᶜᶜ(i, j, k, grid::AMG, f::Function, args...)
    ∂x_at_r = δxᶜᶜᶜ(i, j, k, grid, f, args...) * Δx⁻¹ᶜᶜᶜ(i, j, k, grid)
    ∂z_ϕ = ℑxzᶜᵃᶜ(i, j, k, grid, ∂zᶠᶜᶠ, f, args...)
    ∂x_z = ∂x_zᶜᶜᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

# ∂xᶠᶜᶠ: w x-derivative
@inline function Operators.∂xᶠᶜᶠ(i, j, k, grid::AMG, ϕ)
    ∂x_at_r = δxᶠᶜᶠ(i, j, k, grid, ϕ) * Δx⁻¹ᶠᶜᶠ(i, j, k, grid)
    ∂z_ϕ = ℑxzᶠᵃᶠ(i, j, k, grid, ∂zᶜᶜᶜ, ϕ)
    ∂x_z = ∂x_zᶠᶜᶠ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Operators.∂xᶠᶜᶠ(i, j, k, grid::AMG, f::Function, args...)
    ∂x_at_r = δxᶠᶜᶠ(i, j, k, grid, f, args...) * Δx⁻¹ᶠᶜᶠ(i, j, k, grid)
    ∂z_ϕ = ℑxzᶠᵃᶠ(i, j, k, grid, ∂zᶜᶜᶜ, f, args...)
    ∂x_z = ∂x_zᶠᶜᶠ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

# ∂xᶜᶠᶜ: vorticity x-derivative (Leith)
@inline function Operators.∂xᶜᶠᶜ(i, j, k, grid::AMG, ϕ)
    ∂x_at_r = δxᶜᶠᶜ(i, j, k, grid, ϕ) * Δx⁻¹ᶜᶠᶜ(i, j, k, grid)
    ∂z_ϕ = ℑxzᶜᵃᶜ(i, j, k, grid, ∂zᶠᶠᶠ, ϕ)
    ∂x_z = ∂x_zᶜᶠᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Operators.∂xᶜᶠᶜ(i, j, k, grid::AMG, f::Function, args...)
    ∂x_at_r = δxᶜᶠᶜ(i, j, k, grid, f, args...) * Δx⁻¹ᶜᶠᶜ(i, j, k, grid)
    ∂z_ϕ = ℑxzᶜᵃᶜ(i, j, k, grid, ∂zᶠᶠᶠ, f, args...)
    ∂x_z = ∂x_zᶜᶠᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

# ∂xᶠᶠᶜ: filtered v x-derivative
@inline function Operators.∂xᶠᶠᶜ(i, j, k, grid::AMG, ϕ)
    ∂x_at_r = δxᶠᶠᶜ(i, j, k, grid, ϕ) * Δx⁻¹ᶠᶠᶜ(i, j, k, grid)
    ∂z_ϕ = ℑxzᶠᵃᶜ(i, j, k, grid, ∂zᶜᶠᶠ, ϕ)
    ∂x_z = ∂x_zᶠᶠᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

@inline function Operators.∂xᶠᶠᶜ(i, j, k, grid::AMG, f::Function, args...)
    ∂x_at_r = δxᶠᶠᶜ(i, j, k, grid, f, args...) * Δx⁻¹ᶠᶠᶜ(i, j, k, grid)
    ∂z_ϕ = ℑxzᶠᵃᶜ(i, j, k, grid, ∂zᶜᶠᶠ, f, args...)
    ∂x_z = ∂x_zᶠᶠᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_ϕ
end

#####
##### Chain-rule-correct y-derivatives: ∂ϕ/∂y|_z = ∂ϕ/∂y|_r - (∂z/∂y|_r)(∂ϕ/∂z)
#####

@inline function Operators.ℑyzᵃᶠᶜ(i, j, k, grid::MutableImmersedTopGrid, ::typeof(∂zᶜᶜᶠ), args...)
    N = ℑyzᵃᶠᶜ(i, j, k, grid, not_peripheral_node, c, c, f)
    return ifelse(N == 0, zero(grid), ℑyzᵃᶠᶜ(i, j, k, grid, active_∂z, args...) / N)
end

# ∂yᶜᶠᶜ: tracer/buoyancy/pressure y-derivatives (most common)
@inline function Operators.∂yᶜᶠᶜ(i, j, k, grid::AMG, ϕ)
    ∂y_at_r = δyᶜᶠᶜ(i, j, k, grid, ϕ) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    ∂z_ϕ = ℑyzᵃᶠᶜ(i, j, k, grid, ∂zᶜᶜᶠ, ϕ)
    ∂y_z = ∂y_zᶜᶠᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Operators.∂yᶜᶠᶜ(i, j, k, grid::AMG, f::Function, args...)
    ∂y_at_r = δyᶜᶠᶜ(i, j, k, grid, f, args...) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    ∂z_ϕ = ℑyzᵃᶠᶜ(i, j, k, grid, ∂zᶜᶜᶠ, f, args...)
    ∂y_z = ∂y_zᶜᶠᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

# ∂yᶜᶜᶜ: filtered velocity derivatives
@inline function Operators.∂yᶜᶜᶜ(i, j, k, grid::AMG, ϕ)
    ∂y_at_r = δyᶜᶜᶜ(i, j, k, grid, ϕ) * Δy⁻¹ᶜᶜᶜ(i, j, k, grid)
    ∂z_ϕ = ℑyzᵃᶜᶜ(i, j, k, grid, ∂zᶜᶠᶠ, ϕ)
    ∂y_z = ∂y_zᶜᶜᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Operators.∂yᶜᶜᶜ(i, j, k, grid::AMG, f::Function, args...)
    ∂y_at_r = δyᶜᶜᶜ(i, j, k, grid, f, args...) * Δy⁻¹ᶜᶜᶜ(i, j, k, grid)
    ∂z_ϕ = ℑyzᵃᶜᶜ(i, j, k, grid, ∂zᶜᶠᶠ, f, args...)
    ∂y_z = ∂y_zᶜᶜᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

# ∂yᶜᶠᶠ: w y-derivative
@inline function Operators.∂yᶜᶠᶠ(i, j, k, grid::AMG, ϕ)
    ∂y_at_r = δyᶜᶠᶠ(i, j, k, grid, ϕ) * Δy⁻¹ᶜᶠᶠ(i, j, k, grid)
    ∂z_ϕ = ℑyzᵃᶠᶠ(i, j, k, grid, ∂zᶜᶜᶜ, ϕ)
    ∂y_z = ∂y_zᶜᶠᶠ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Operators.∂yᶜᶠᶠ(i, j, k, grid::AMG, f::Function, args...)
    ∂y_at_r = δyᶜᶠᶠ(i, j, k, grid, f, args...) * Δy⁻¹ᶜᶠᶠ(i, j, k, grid)
    ∂z_ϕ = ℑyzᵃᶠᶠ(i, j, k, grid, ∂zᶜᶜᶜ, f, args...)
    ∂y_z = ∂y_zᶜᶠᶠ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

# ∂yᶠᶜᶜ: vorticity y-derivative
@inline function Operators.∂yᶠᶜᶜ(i, j, k, grid::AMG, ϕ)
    ∂y_at_r = δyᶠᶜᶜ(i, j, k, grid, ϕ) * Δy⁻¹ᶠᶜᶜ(i, j, k, grid)
    ∂z_ϕ = ℑyzᵃᶜᶜ(i, j, k, grid, ∂zᶠᶠᶠ, ϕ)
    ∂y_z = ∂y_zᶠᶜᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Operators.∂yᶠᶜᶜ(i, j, k, grid::AMG, f::Function, args...)
    ∂y_at_r = δyᶠᶜᶜ(i, j, k, grid, f, args...) * Δy⁻¹ᶠᶜᶜ(i, j, k, grid)
    ∂z_ϕ = ℑyzᵃᶜᶜ(i, j, k, grid, ∂zᶠᶠᶠ, f, args...)
    ∂y_z = ∂y_zᶠᶜᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

# ∂yᶠᶠᶜ: filtered u y-derivative
@inline function Operators.∂yᶠᶠᶜ(i, j, k, grid::AMG, ϕ)
    ∂y_at_r = δyᶠᶠᶜ(i, j, k, grid, ϕ) * Δy⁻¹ᶠᶠᶜ(i, j, k, grid)
    ∂z_ϕ = ℑyzᵃᶠᶜ(i, j, k, grid, ∂zᶠᶜᶠ, ϕ)
    ∂y_z = ∂y_zᶠᶠᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

@inline function Operators.∂yᶠᶠᶜ(i, j, k, grid::AMG, f::Function, args...)
    ∂y_at_r = δyᶠᶠᶜ(i, j, k, grid, f, args...) * Δy⁻¹ᶠᶠᶜ(i, j, k, grid)
    ∂z_ϕ = ℑyzᵃᶠᶜ(i, j, k, grid, ∂zᶠᶜᶠ, f, args...)
    ∂y_z = ∂y_zᶠᶠᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_ϕ
end

# Note: For z-reduced fields (fields with Nothing as z-location), the chain-rule
# correction term (∂z/∂x|_r)(∂ϕ/∂z) is automatically zero since ∂ϕ/∂z = 0 for such fields.
# Therefore, the general implementations above correctly return ∂ϕ/∂x|_z = ∂ϕ/∂x|_r.
