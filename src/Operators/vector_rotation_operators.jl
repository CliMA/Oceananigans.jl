using Oceananigans.Grids: λnode, φnode, rotated_basis_angle

# Grids whose intrinsic directions are rotated from the geographic ones
const RotatedSphericalGrid = Union{OrthogonalSphericalShellGrid, RotatedLLG}

"""
$(TYPEDSIGNATURES)

Convert the three-dimensional vector with components `uₑ, vₑ, wₑ` defined in an _extrinsic_
coordinate system associated with the domain, to the coordinate system _intrinsic_ to the grid.

_extrinsic_ coordinate systems are:

- Cartesian coordinates for any grid that discretizes a cartesian domain (e.g. a `RectilinearGrid`)
- Geographic coordinates for any grid that discretizes a spherical domain (e.g. an `AbstractCurvilinearGrid`)

Therefore, for the [`RectilinearGrid`](@ref) and the [`LatitudeLongitudeGrid`](@ref), the _extrinsic_ and the
_intrinsic_ coordinate system are equivalent. However, for other grids (e.g., for the
 [`ConformalCubedSphereGrid`](@ref)) that might not be the case.
"""
@inline intrinsic_vector(i, j, k, grid::AbstractGrid, uₑ, vₑ, wₑ) =
    getvalue(uₑ, i, j, k, grid), getvalue(vₑ, i, j, k, grid), getvalue(wₑ, i, j, k, grid)

"""
$(TYPEDSIGNATURES)

Convert the three-dimensional vector with components `uᵢ, vᵢ, wᵢ ` defined on the _intrinsic_ coordinate
system of the grid, to the _extrinsic_ coordinate system associated with the domain.

_extrinsic_ coordinate systems are:

- Cartesian coordinates for any grid that discretizes a cartesian domain (e.g. a `RectilinearGrid`)
- Geographic coordinates for any grid that discretizes a spherical domain (e.g. an `AbstractCurvilinearGrid`)

Therefore, for the [`RectilinearGrid`](@ref) and the [`LatitudeLongitudeGrid`](@ref), the _extrinsic_ and the
_intrinsic_ coordinate systems are equivalent. However, for other grids (e.g., for the
 [`ConformalCubedSphereGrid`](@ref)) that might not be the case.
"""
@inline extrinsic_vector(i, j, k, grid::AbstractGrid, uᵢ, vᵢ, wᵢ) =
    getvalue(uᵢ, i, j, k, grid), getvalue(vᵢ, i, j, k, grid), getvalue(wᵢ, i, j, k, grid)

# 2D vectors
@inline intrinsic_vector(i, j, k, grid::AbstractGrid, uₑ, vₑ) =
    getvalue(uₑ, i, j, k, grid), getvalue(vₑ, i, j, k, grid)

@inline extrinsic_vector(i, j, k, grid::AbstractGrid, uᵢ, vᵢ) =
    getvalue(uᵢ, i, j, k, grid), getvalue(vᵢ, i, j, k, grid)


# `R cos θ` and `R sin θ`, where `θ` is the `rotation_angle` and `R` is positive, or zero in a degenerate cell
@inline function scaled_rotation_cosine_and_sine(i, j, grid::RotatedSphericalGrid)

    φᶠᶠᵃ⁺⁺ = φnode(i+1, j+1, 1, grid, Face(), Face(), Center())
    φᶠᶠᵃ⁺⁻ = φnode(i+1, j,   1, grid, Face(), Face(), Center())
    φᶠᶠᵃ⁻⁺ = φnode(i,   j+1, 1, grid, Face(), Face(), Center())
    φᶠᶠᵃ⁻⁻ = φnode(i,   j,   1, grid, Face(), Face(), Center())

    Δy⁻¹ᶠᶜᵃ⁺ = Δy⁻¹ᶠᶜᶜ(i+1, j,   1, grid)
    Δy⁻¹ᶠᶜᵃ⁻ = Δy⁻¹ᶠᶜᶜ(i,   j,   1, grid)
    Δx⁻¹ᶜᶠᵃ⁺ = Δx⁻¹ᶜᶠᶜ(i,   j+1, 1, grid)
    Δx⁻¹ᶜᶠᵃ⁻ = Δx⁻¹ᶜᶠᶜ(i,   j,   1, grid)

    Rcosθ₁ = ifelse(isinf(Δy⁻¹ᶠᶜᵃ⁺), zero(grid), deg2rad(φᶠᶠᵃ⁺⁺ - φᶠᶠᵃ⁺⁻) * Δy⁻¹ᶠᶜᵃ⁺)
    Rcosθ₂ = ifelse(isinf(Δy⁻¹ᶠᶜᵃ⁻), zero(grid), deg2rad(φᶠᶠᵃ⁻⁺ - φᶠᶠᵃ⁻⁻) * Δy⁻¹ᶠᶜᵃ⁻)

    Rsinθ₁ = ifelse(isinf(Δx⁻¹ᶜᶠᵃ⁺), zero(grid), deg2rad(φᶠᶠᵃ⁺⁺ - φᶠᶠᵃ⁻⁺) * Δx⁻¹ᶜᶠᵃ⁺)
    Rsinθ₂ = ifelse(isinf(Δx⁻¹ᶜᶠᵃ⁻), zero(grid), deg2rad(φᶠᶠᵃ⁺⁻ - φᶠᶠᵃ⁻⁻) * Δx⁻¹ᶜᶠᵃ⁻)

    Rcosθ =   (Rcosθ₁ + Rcosθ₂) / 2
    Rsinθ = - (Rsinθ₁ + Rsinθ₂) / 2

    return Rcosθ, Rsinθ
end

"""
$(TYPEDSIGNATURES)

Return the rotation angle (in radians) of the `i, j`-th point of the `grid`.
The rotation angle is the angle (positive counter-clockwise) that we need to rotate
the grid's intrinsic coordinates in order to match the grid's extrinsic coordinates.
"""
@inline function rotation_angle(i, j, grid::RotatedSphericalGrid)
    Rcosθ, Rsinθ = scaled_rotation_cosine_and_sine(i, j, grid)
    return atan(Rsinθ, Rcosθ)
end

# Normalizing by `R` is much cheaper than `cos(atan(Rsinθ, Rcosθ))`. A degenerate cell is not rotated.
@inline function rotation_cosine_and_sine(i, j, grid::RotatedSphericalGrid)
    Rcosθ, Rsinθ = scaled_rotation_cosine_and_sine(i, j, grid)
    R = sqrt(Rcosθ^2 + Rsinθ^2)
    cosθ = ifelse(iszero(R), one(grid), Rcosθ / R)
    sinθ = ifelse(iszero(R), zero(grid), Rsinθ / R)
    return cosθ, sinθ
end

# The cell-centre angle, for grids without a location-aware method
@inline rotation_angle(i, j, grid::RotatedSphericalGrid, ℓx, ℓy) = rotation_angle(i, j, grid)

# Intrinsic and extrinsic conversion for `OrthogonalSphericalShellGrid`s,
# i.e. curvilinear grids defined on a sphere which are locally orthogonal.
# If the coordinates match with the coordinates of a latitude-longitude grid
# (i.e. globally orthogonal), these functions collapse to
# uₑ, vₑ, wₑ = uᵢ, vᵢ, wᵢ

# 2D vectors
@inline function intrinsic_vector(i, j, k, grid::RotatedSphericalGrid, uₑ, vₑ)

    u = getvalue(uₑ, i, j, k, grid)
    v = getvalue(vₑ, i, j, k, grid)

    cosθ, sinθ = rotation_cosine_and_sine(i, j, grid)

    uᵢ = u * cosθ - v * sinθ
    vᵢ = u * sinθ + v * cosθ

    return uᵢ, vᵢ
end

# 3D vectors
@inline function intrinsic_vector(i, j, k, grid::RotatedSphericalGrid, uₑ, vₑ, wₑ)

    uᵢ, vᵢ = intrinsic_vector(i, j, k, grid, uₑ, vₑ)
    wᵢ = getvalue(wₑ, i, j, k, grid)

    return uᵢ, vᵢ, wᵢ
end

# 2D vectors
@inline function extrinsic_vector(i, j, k, grid::RotatedSphericalGrid, uᵢ, vᵢ)

    u = getvalue(uᵢ, i, j, k, grid)
    v = getvalue(vᵢ, i, j, k, grid)

    cosθ, sinθ = rotation_cosine_and_sine(i, j, grid)

    uₑ = + u * cosθ + v * sinθ
    vₑ = - u * sinθ + v * cosθ

    return uₑ, vₑ
end

# 3D vectors
@inline function extrinsic_vector(i, j, k, grid::RotatedSphericalGrid, uᵢ, vᵢ, wᵢ)

    uₑ, vₑ = extrinsic_vector(i, j, k, grid, uᵢ, vᵢ)
    wₑ = getvalue(wᵢ, i, j, k, grid)

    return uₑ, vₑ, wₑ
end

# The closed-form angle between the intrinsic and geographic bases at the node `(i, j)` at `(ℓx, ℓy)`
@inline function rotation_angle(i, j, grid::RotatedLLG, ℓx, ℓy)
    λ = λnode(i, j, grid, ℓx, ℓy)
    φ = φnode(i, j, grid, ℓx, ℓy)
    λ₀, φ₀ = grid.orientation.north_pole
    return rotated_basis_angle(λ, φ, λ₀, φ₀)
end
