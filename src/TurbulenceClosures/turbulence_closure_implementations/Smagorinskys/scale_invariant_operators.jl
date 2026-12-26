using Oceananigans.Grids: BoundarySide, BoundaryTopology, Flat, TwoSided, XFlatGrid, YFlatGrid, ZFlatGrid, topology
using Oceananigans.Operators: ℑᵃᵃᵃ, volume, V⁻¹
using Oceananigans.TurbulenceClosures: Σ₁₁, Σ₂₂, Σ₃₃, Σ₁₂, Σ₁₃, Σ₂₃,
                                       tr_Σ², Σ₁₂², Σ₁₃², Σ₂₃²

#####
##### Double dot product of strain
#####

"Return the double dot product of strain at `ccc`."
@inline ΣᵢⱼΣᵢⱼᶜᶜᶜ(i, j, k, grid, u, v, w) =      tr_Σ²(i, j, k, grid, u, v, w) +
                                            2 * ℑxyᶜᶜᵃ(i, j, k, grid, Σ₁₂², u, v, w) +
                                            2 * ℑxzᶜᵃᶜ(i, j, k, grid, Σ₁₃², u, v, w) +
                                            2 * ℑyzᵃᶜᶜ(i, j, k, grid, Σ₂₃², u, v, w)

#####
##### Test filter
#####

# The test filter applies the three-point filter (¼, ½, ¼) along each direction. Away from
# boundaries it is the 27-point stencil ℑxyzᶜᶜᶜ(i, j, k, grid, ℑxyzᶠᶠᶠ, f, args...). Along each
# direction it has the second moment of a box filter √6 times as wide as the grid spacing (Lund 1997).
#
# Beyond a `Closed` or `Open` side the halos hold boundary data: `fill_halo_regions!` writes
# their first layer only, and nothing where two such sides meet. The three-point filter is
# therefore applied only where its stencil does not reach beyond such a side, which leaves cell
# centers next to the boundary and cell faces on it unfiltered in the boundary-normal direction.
# `ᾱ²` accounts for the directions that are not filtered.

const LeftBoundedTopology  = TwoSided{<:BoundarySide}
const RightBoundedTopology = TwoSided{<:Any, <:BoundarySide}

@inline test_filteredᶜ(i, topo, N) = true
@inline test_filteredᶜ(i, ::Type{Flat}, N) = false
@inline test_filteredᶜ(i, ::Type{<:LeftBoundedTopology}, N) = i > 1
@inline test_filteredᶜ(i, ::Type{<:RightBoundedTopology}, N) = i < N
@inline test_filteredᶜ(i, ::Type{<:BoundaryTopology}, N) = (i > 1) & (i < N)

@inline test_filteredᶠ(i, topo, N) = test_filteredᶜ(i, topo, N + 1)

@inline filter_weight(s, filtered) = ifelse(filtered, 2 - abs(s), 4 * (s == 0))

# The loop keeps a single call to `f`, so that nested filters do not triple the size of the kernels
@inline function three_point_filter(i, j, k, grid, (δi, δj, δk), filtered, f::F, args...) where F<:Function
    f̄ = zero(grid)
    for s in -1:1
        n = s * filtered
        f̄ += filter_weight(s, filtered) * f(i + n * δi, j + n * δj, k + n * δk, grid, args...)
    end
    return f̄ / 4
end

@inline filter_xᶜᵃᵃ(i, j, k, grid, f::F, args...) where F<:Function = three_point_filter(i, j, k, grid, (1, 0, 0), test_filteredᶜ(i, topology(grid, 1), size(grid, 1)), f, args...)
@inline filter_xᶠᵃᵃ(i, j, k, grid, f::F, args...) where F<:Function = three_point_filter(i, j, k, grid, (1, 0, 0), test_filteredᶠ(i, topology(grid, 1), size(grid, 1)), f, args...)
@inline filter_yᵃᶜᵃ(i, j, k, grid, f::F, args...) where F<:Function = three_point_filter(i, j, k, grid, (0, 1, 0), test_filteredᶜ(j, topology(grid, 2), size(grid, 2)), f, args...)
@inline filter_yᵃᶠᵃ(i, j, k, grid, f::F, args...) where F<:Function = three_point_filter(i, j, k, grid, (0, 1, 0), test_filteredᶠ(j, topology(grid, 2), size(grid, 2)), f, args...)
@inline filter_zᵃᵃᶜ(i, j, k, grid, f::F, args...) where F<:Function = three_point_filter(i, j, k, grid, (0, 0, 1), test_filteredᶜ(k, topology(grid, 3), size(grid, 3)), f, args...)
@inline filter_zᵃᵃᶠ(i, j, k, grid, f::F, args...) where F<:Function = three_point_filter(i, j, k, grid, (0, 0, 1), test_filteredᶠ(k, topology(grid, 3), size(grid, 3)), f, args...)

# There is nothing to filter along `Flat` directions
@inline filter_xᶜᵃᵃ(i, j, k, grid::XFlatGrid, f::F, args...) where F<:Function = f(i, j, k, grid, args...)
@inline filter_xᶠᵃᵃ(i, j, k, grid::XFlatGrid, f::F, args...) where F<:Function = f(i, j, k, grid, args...)
@inline filter_yᵃᶜᵃ(i, j, k, grid::YFlatGrid, f::F, args...) where F<:Function = f(i, j, k, grid, args...)
@inline filter_yᵃᶠᵃ(i, j, k, grid::YFlatGrid, f::F, args...) where F<:Function = f(i, j, k, grid, args...)
@inline filter_zᵃᵃᶜ(i, j, k, grid::ZFlatGrid, f::F, args...) where F<:Function = f(i, j, k, grid, args...)
@inline filter_zᵃᵃᶠ(i, j, k, grid::ZFlatGrid, f::F, args...) where F<:Function = f(i, j, k, grid, args...)

@inline filterᶜᶜᶜ(i, j, k, grid, f::F, args...) where F<:Function = filter_xᶜᵃᵃ(i, j, k, grid, filter_yᵃᶜᵃ, filter_zᵃᵃᶜ, f, args...)
@inline filterᶠᶜᶜ(i, j, k, grid, f::F, args...) where F<:Function = filter_xᶠᵃᵃ(i, j, k, grid, filter_yᵃᶜᵃ, filter_zᵃᵃᶜ, f, args...)
@inline filterᶜᶠᶜ(i, j, k, grid, f::F, args...) where F<:Function = filter_xᶜᵃᵃ(i, j, k, grid, filter_yᵃᶠᵃ, filter_zᵃᵃᶜ, f, args...)
@inline filterᶜᶜᶠ(i, j, k, grid, f::F, args...) where F<:Function = filter_xᶜᵃᵃ(i, j, k, grid, filter_yᵃᶜᵃ, filter_zᵃᵃᶠ, f, args...)

@inline filterᶜᶜᶜ(i, j, k, grid, c::AbstractArray) = filterᶜᶜᶜ(i, j, k, grid, ℑᵃᵃᵃ, c)
@inline filterᶠᶜᶜ(i, j, k, grid, u::AbstractArray) = filterᶠᶜᶜ(i, j, k, grid, ℑᵃᵃᵃ, u)
@inline filterᶜᶠᶜ(i, j, k, grid, v::AbstractArray) = filterᶜᶠᶜ(i, j, k, grid, ℑᵃᵃᵃ, v)
@inline filterᶜᶜᶠ(i, j, k, grid, w::AbstractArray) = filterᶜᶜᶠ(i, j, k, grid, ℑᵃᵃᵃ, w)

# Here the notation ⟨A⟩ is equivalent to Ā: the test filter, √6 Δᶠ wide away from boundaries, where Δᶠ is the grid scale.

@inline ΣΣ₁₁ᶜᶜᶜ(i, j, k, grid, u, v, w, Σᶜᶜᶜ) = @inbounds Σᶜᶜᶜ[i, j, k] * Σ₁₁(i, j, k, grid, u, v, w)
@inline ΣΣ₂₂ᶜᶜᶜ(i, j, k, grid, u, v, w, Σᶜᶜᶜ) = @inbounds Σᶜᶜᶜ[i, j, k] * Σ₂₂(i, j, k, grid, u, v, w)
@inline ΣΣ₃₃ᶜᶜᶜ(i, j, k, grid, u, v, w, Σᶜᶜᶜ) = @inbounds Σᶜᶜᶜ[i, j, k] * Σ₃₃(i, j, k, grid, u, v, w)

@inline ΣΣ₁₂ᶜᶜᶜ(i, j, k, grid, u, v, w, Σᶜᶜᶜ) = @inbounds Σᶜᶜᶜ[i, j, k] * ℑxyᶜᶜᵃ(i, j, k, grid, Σ₁₂, u, v, w)
@inline ΣΣ₁₃ᶜᶜᶜ(i, j, k, grid, u, v, w, Σᶜᶜᶜ) = @inbounds Σᶜᶜᶜ[i, j, k] * ℑxzᶜᵃᶜ(i, j, k, grid, Σ₁₃, u, v, w)
@inline ΣΣ₂₃ᶜᶜᶜ(i, j, k, grid, u, v, w, Σᶜᶜᶜ) = @inbounds Σᶜᶜᶜ[i, j, k] * ℑyzᵃᶜᶜ(i, j, k, grid, Σ₂₃, u, v, w)

@inline var"⟨ΣΣ₁₁⟩ᶜᶜᶜ"(i, j, k, grid, u, v, w, Σᶜᶜᶜ) = filterᶜᶜᶜ(i, j, k, grid, ΣΣ₁₁ᶜᶜᶜ, u, v, w, Σᶜᶜᶜ)
@inline var"⟨ΣΣ₂₂⟩ᶜᶜᶜ"(i, j, k, grid, u, v, w, Σᶜᶜᶜ) = filterᶜᶜᶜ(i, j, k, grid, ΣΣ₂₂ᶜᶜᶜ, u, v, w, Σᶜᶜᶜ)
@inline var"⟨ΣΣ₃₃⟩ᶜᶜᶜ"(i, j, k, grid, u, v, w, Σᶜᶜᶜ) = filterᶜᶜᶜ(i, j, k, grid, ΣΣ₃₃ᶜᶜᶜ, u, v, w, Σᶜᶜᶜ)

@inline var"⟨ΣΣ₁₂⟩ᶜᶜᶜ"(i, j, k, grid, u, v, w, Σᶜᶜᶜ) = filterᶜᶜᶜ(i, j, k, grid, ΣΣ₁₂ᶜᶜᶜ, u, v, w, Σᶜᶜᶜ)
@inline var"⟨ΣΣ₁₃⟩ᶜᶜᶜ"(i, j, k, grid, u, v, w, Σᶜᶜᶜ) = filterᶜᶜᶜ(i, j, k, grid, ΣΣ₁₃ᶜᶜᶜ, u, v, w, Σᶜᶜᶜ)
@inline var"⟨ΣΣ₂₃⟩ᶜᶜᶜ"(i, j, k, grid, u, v, w, Σᶜᶜᶜ) = filterᶜᶜᶜ(i, j, k, grid, ΣΣ₂₃ᶜᶜᶜ, u, v, w, Σᶜᶜᶜ)

const β = 1

# Square of the ratio α of the test-filter width to the grid-filter width Δᶠ. The three-point filter
# multiplies the filter width by √6 along the directions it is applied in, so that α² = 6^(n/d) where
# it is applied along n of the d directions that are not `Flat`. Away from boundaries n = d and α² = 6.
@inline function ᾱ²(i, j, k, grid)
    FT = eltype(grid)
    TX, TY, TZ = topology(grid)
    directions = (TX !== Flat) + (TY !== Flat) + (TZ !== Flat)

    Nx, Ny, Nz = size(grid)
    filtered_x = test_filteredᶜ(i, TX, Nx)
    filtered_y = test_filteredᶜ(j, TY, Ny)
    filtered_z = test_filteredᶜ(k, TZ, Nz)

    # Each filtered direction contributes a factor 6^(1/d), which is known at compile time
    directional_ᾱ² = convert(FT, 6)^(one(grid) / directions)

    partial_ᾱ² = ifelse(filtered_x, directional_ᾱ², one(grid)) *
                 ifelse(filtered_y, directional_ᾱ², one(grid)) *
                 ifelse(filtered_z, directional_ᾱ², one(grid))

    return ifelse(filtered_x + filtered_y + filtered_z == directions, convert(FT, 6), partial_ᾱ²)
end

@inline Δᶠ(i, j, k, grid) = ∛volume(i, j, k, grid, Center(), Center(), Center())
@inline Δᶠ⁻¹(i, j, k, grid) = ∛V⁻¹(i, j, k, grid, Center(), Center(), Center())
@inline M₁₁ᶜᶜᶜ(i, j, k, grid, u, v, w, ū, v̄, w̄, Σᶜᶜᶜ, Σ̄ᶜᶜᶜ) = 2*Δᶠ(i, j, k, grid)^2 * (var"⟨ΣΣ₁₁⟩ᶜᶜᶜ"(i, j, k, grid, u, v, w, Σᶜᶜᶜ) - ᾱ²(i, j, k, grid) * β * ΣΣ₁₁ᶜᶜᶜ(i, j, k, grid, ū, v̄, w̄, Σ̄ᶜᶜᶜ))
@inline M₂₂ᶜᶜᶜ(i, j, k, grid, u, v, w, ū, v̄, w̄, Σᶜᶜᶜ, Σ̄ᶜᶜᶜ) = 2*Δᶠ(i, j, k, grid)^2 * (var"⟨ΣΣ₂₂⟩ᶜᶜᶜ"(i, j, k, grid, u, v, w, Σᶜᶜᶜ) - ᾱ²(i, j, k, grid) * β * ΣΣ₂₂ᶜᶜᶜ(i, j, k, grid, ū, v̄, w̄, Σ̄ᶜᶜᶜ))
@inline M₃₃ᶜᶜᶜ(i, j, k, grid, u, v, w, ū, v̄, w̄, Σᶜᶜᶜ, Σ̄ᶜᶜᶜ) = 2*Δᶠ(i, j, k, grid)^2 * (var"⟨ΣΣ₃₃⟩ᶜᶜᶜ"(i, j, k, grid, u, v, w, Σᶜᶜᶜ) - ᾱ²(i, j, k, grid) * β * ΣΣ₃₃ᶜᶜᶜ(i, j, k, grid, ū, v̄, w̄, Σ̄ᶜᶜᶜ))

@inline M₁₂ᶜᶜᶜ(i, j, k, grid, u, v, w, ū, v̄, w̄, Σᶜᶜᶜ, Σ̄ᶜᶜᶜ) = 2*Δᶠ(i, j, k, grid)^2 * (var"⟨ΣΣ₁₂⟩ᶜᶜᶜ"(i, j, k, grid, u, v, w, Σᶜᶜᶜ) - ᾱ²(i, j, k, grid) * β * ΣΣ₁₂ᶜᶜᶜ(i, j, k, grid, ū, v̄, w̄, Σ̄ᶜᶜᶜ))
@inline M₁₃ᶜᶜᶜ(i, j, k, grid, u, v, w, ū, v̄, w̄, Σᶜᶜᶜ, Σ̄ᶜᶜᶜ) = 2*Δᶠ(i, j, k, grid)^2 * (var"⟨ΣΣ₁₃⟩ᶜᶜᶜ"(i, j, k, grid, u, v, w, Σᶜᶜᶜ) - ᾱ²(i, j, k, grid) * β * ΣΣ₁₃ᶜᶜᶜ(i, j, k, grid, ū, v̄, w̄, Σ̄ᶜᶜᶜ))
@inline M₂₃ᶜᶜᶜ(i, j, k, grid, u, v, w, ū, v̄, w̄, Σᶜᶜᶜ, Σ̄ᶜᶜᶜ) = 2*Δᶠ(i, j, k, grid)^2 * (var"⟨ΣΣ₂₃⟩ᶜᶜᶜ"(i, j, k, grid, u, v, w, Σᶜᶜᶜ) - ᾱ²(i, j, k, grid) * β * ΣΣ₂₃ᶜᶜᶜ(i, j, k, grid, ū, v̄, w̄, Σ̄ᶜᶜᶜ))

@inline uᵢ²(i, j, k, grid, uᵢ) = @inbounds uᵢ[i, j, k]^2
@inline u₁u₁ᶜᶜᶜ(i, j, k, grid, u, v, w) = ℑxᶜᵃᵃ(i, j, k, grid, uᵢ², u)
@inline u₂u₂ᶜᶜᶜ(i, j, k, grid, u, v, w) = ℑyᵃᶜᵃ(i, j, k, grid, uᵢ², v)
@inline u₃u₃ᶜᶜᶜ(i, j, k, grid, u, v, w) = ℑzᵃᵃᶜ(i, j, k, grid, uᵢ², w)

@inline u₁u₂ᶜᶜᶜ(i, j, k, grid, u, v, w) = ℑxᶜᵃᵃ(i, j, k, grid, u) * ℑyᵃᶜᵃ(i, j, k, grid, v)
@inline u₁u₃ᶜᶜᶜ(i, j, k, grid, u, v, w) = ℑxᶜᵃᵃ(i, j, k, grid, u) * ℑzᵃᵃᶜ(i, j, k, grid, w)
@inline u₂u₃ᶜᶜᶜ(i, j, k, grid, u, v, w) = ℑyᵃᶜᵃ(i, j, k, grid, v) * ℑzᵃᵃᶜ(i, j, k, grid, w)

@inline L₁₁ᶜᶜᶜ(i, j, k, grid, u, v, w, ū, v̄, w̄) = filterᶜᶜᶜ(i, j, k, grid, u₁u₁ᶜᶜᶜ, u, v, w) - u₁u₁ᶜᶜᶜ(i, j, k, grid, ū, v̄, w̄)
@inline L₂₂ᶜᶜᶜ(i, j, k, grid, u, v, w, ū, v̄, w̄) = filterᶜᶜᶜ(i, j, k, grid, u₂u₂ᶜᶜᶜ, u, v, w) - u₂u₂ᶜᶜᶜ(i, j, k, grid, ū, v̄, w̄)
@inline L₃₃ᶜᶜᶜ(i, j, k, grid, u, v, w, ū, v̄, w̄) = filterᶜᶜᶜ(i, j, k, grid, u₃u₃ᶜᶜᶜ, u, v, w) - u₃u₃ᶜᶜᶜ(i, j, k, grid, ū, v̄, w̄)

@inline L₁₂ᶜᶜᶜ(i, j, k, grid, u, v, w, ū, v̄, w̄) = filterᶜᶜᶜ(i, j, k, grid, u₁u₂ᶜᶜᶜ, u, v, w) - u₁u₂ᶜᶜᶜ(i, j, k, grid, ū, v̄, w̄)
@inline L₁₃ᶜᶜᶜ(i, j, k, grid, u, v, w, ū, v̄, w̄) = filterᶜᶜᶜ(i, j, k, grid, u₁u₃ᶜᶜᶜ, u, v, w) - u₁u₃ᶜᶜᶜ(i, j, k, grid, ū, v̄, w̄)
@inline L₂₃ᶜᶜᶜ(i, j, k, grid, u, v, w, ū, v̄, w̄) = filterᶜᶜᶜ(i, j, k, grid, u₂u₃ᶜᶜᶜ, u, v, w) - u₂u₃ᶜᶜᶜ(i, j, k, grid, ū, v̄, w̄)
