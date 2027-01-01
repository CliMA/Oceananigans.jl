using Oceananigans.Grids: LatitudeLongitudeGrid, OrthogonalSphericalShellGrid, λnode, φnode, hack_sind, hack_cosd
using Oceananigans.Operators: Δz_qᶠᶜᶜ, Δz_qᶜᶠᶜ, Az_qᶜᶜᶠ, Δz⁻¹ᶜᶜᶠ, Az⁻¹ᶠᶜᶜ, Az⁻¹ᶜᶠᶜ, rotation_angle, Δzᶠᶜᶜ, Δzᶜᶠᶜ, Azᶠᶜᶜ, Azᶜᶠᶜ, Azᶜᶜᶠ
using Oceananigans.OrthogonalSphericalShellGrids: ConformalCubedSpherePanelGridOfSomeKind

"""
    HydrostaticFormulation

Tag indicating that the Coriolis force uses only the locally vertical component
of the rotation vector (the "traditional" approximation).
"""
struct HydrostaticFormulation end

"""
    NonhydrostaticFormulation

Tag indicating that the Coriolis force uses both the locally vertical and
horizontal components of the rotation vector.
"""
struct NonhydrostaticFormulation end

Base.summary(::HydrostaticFormulation) = "HydrostaticFormulation"
Base.summary(::NonhydrostaticFormulation) = "NonhydrostaticFormulation"

"""
    struct SphericalCoriolis{S, FT, F} <: AbstractRotation{S}

A Coriolis implementation for a sphere with latitude-dependent Coriolis parameter
`f = 2Ω sin(φ)`.
"""
struct SphericalCoriolis{S, FT, F} <: AbstractRotation{S}
    rotation_rate :: FT
    scheme :: S
    formulation :: F
end

"""
$(SIGNATURES)

Return a parameter object for Coriolis forces on a sphere rotating at `rotation_rate`.

With the `NonhydrostaticFormulation` the Coriolis acceleration is the full `2Ω × U`: the traditional part
`f ẑ × U` with `f = 2Ω sin φ`, discretized with the horizontal stencil of `scheme`, plus the nontraditional
terms of the horizontal rotation vector `2Ω cos φ n̂`. With the `HydrostaticFormulation` only the traditional
part is included.

Keyword arguments
=================

- `rotation_rate`: Sphere's rotation rate; default: Earth's rotation rate.
- `scheme`: Discretization scheme. Options include `EnstrophyConserving()` (default),
  `EnergyConserving()`, `ActiveWeightedEnstrophyConserving()`,
  `ActiveWeightedEnergyConserving()`, and `TriadScheme()`.
- `formulation`: Either `NonhydrostaticFormulation()` (default) or `HydrostaticFormulation()`.

Example
=======

```jldoctest
julia> using Oceananigans

julia> SphericalCoriolis()
SphericalCoriolis
├─ rotation rate: 7.29e-05 s⁻¹ = 1.00 Ω_Earth
├─ formulation: NonhydrostaticFormulation
└─ scheme: EnstrophyConserving
```
"""
function SphericalCoriolis(FT::DataType = Oceananigans.defaults.FloatType;
                           rotation_rate = Oceananigans.defaults.planet_rotation_rate,
                           scheme = EnstrophyConserving(),
                           formulation = NonhydrostaticFormulation())
    rotation_rate = convert(FT, rotation_rate)

    return SphericalCoriolis(rotation_rate, scheme, formulation)
end

const HydrostaticSphericalCoriolis{S, FT}      = SphericalCoriolis{S, FT, <:HydrostaticFormulation} where {S, FT}
const NonhydrostaticSphericalCoriolis{S, FT}   = SphericalCoriolis{S, FT, <:NonhydrostaticFormulation} where {S, FT}

"""
$(SIGNATURES)

Return a `SphericalCoriolis` with `HydrostaticFormulation`. This is a convenience
constructor that sets `formulation = HydrostaticFormulation()` and defaults to the
`EnstrophyConserving` scheme.

Example
=======

```jldoctest
julia> using Oceananigans

julia> HydrostaticSphericalCoriolis()
SphericalCoriolis
├─ rotation rate: 7.29e-05 s⁻¹ = 1.00 Ω_Earth
├─ formulation: HydrostaticFormulation
└─ scheme: EnstrophyConserving
```
"""
function HydrostaticSphericalCoriolis(FT::DataType = Oceananigans.defaults.FloatType;
                                      rotation_rate = Oceananigans.defaults.planet_rotation_rate,
                                      scheme = EnstrophyConserving())
    return SphericalCoriolis(FT; rotation_rate, scheme, formulation=HydrostaticFormulation())
end

@inline φᶠᶠᵃ(i, j, k, grid::LatitudeLongitudeGrid)        = φnode(j, grid, face)
@inline φᶠᶠᵃ(i, j, k, grid::OrthogonalSphericalShellGrid) = φnode(i, j, grid, face, face)
@inline φᶠᶠᵃ(i, j, k, grid::ImmersedBoundaryGrid)         = φᶠᶠᵃ(i, j, k, grid.underlying_grid)

@inline φᶠᶜᵃ(i, j, k, grid::LatitudeLongitudeGrid)        = φnode(j, grid, center)
@inline φᶠᶜᵃ(i, j, k, grid::OrthogonalSphericalShellGrid) = φnode(i, j, grid, face, center)
@inline φᶠᶜᵃ(i, j, k, grid::ImmersedBoundaryGrid)         = φᶠᶜᵃ(i, j, k, grid.underlying_grid)

@inline φᶜᶠᵃ(i, j, k, grid::LatitudeLongitudeGrid)        = φnode(j, grid, face)
@inline φᶜᶠᵃ(i, j, k, grid::OrthogonalSphericalShellGrid) = φnode(i, j, grid, center, face)
@inline φᶜᶠᵃ(i, j, k, grid::ImmersedBoundaryGrid)         = φᶜᶠᵃ(i, j, k, grid.underlying_grid)

@inline φᶜᶜᵃ(i, j, k, grid::LatitudeLongitudeGrid)        = φnode(j, grid, center)
@inline φᶜᶜᵃ(i, j, k, grid::OrthogonalSphericalShellGrid) = φnode(i, j, grid, center, center)
@inline φᶜᶜᵃ(i, j, k, grid::ImmersedBoundaryGrid)         = φᶜᶜᵃ(i, j, k, grid.underlying_grid)

@inline fᶠᶠᵃ(i, j, k, grid, coriolis::SphericalCoriolis) = 2 * coriolis.rotation_rate * hack_sind(φᶠᶠᵃ(i, j, k, grid))
@inline fᶜᶜᵃ(i, j, k, grid, coriolis::SphericalCoriolis) = 2 * coriolis.rotation_rate * hack_sind(φᶜᶜᵃ(i, j, k, grid))
@inline f̃ᶠᶜᵃ(i, j, k, grid, coriolis::SphericalCoriolis) = 2 * coriolis.rotation_rate * hack_cosd(φᶠᶜᵃ(i, j, k, grid))
@inline f̃ᶜᶠᵃ(i, j, k, grid, coriolis::SphericalCoriolis) = 2 * coriolis.rotation_rate * hack_cosd(φᶜᶠᵃ(i, j, k, grid))

const OrthogonalSphericalShellGridOfSomeKind =
    Union{OrthogonalSphericalShellGrid, ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:OrthogonalSphericalShellGrid}}

# The nontraditional terms (f̃ʸ w, -f̃ˣ w, f̃ˣ v - f̃ʸ u) of the horizontal rotation vector f̃ n̂ = 2Ω cos φ n̂, where
# n̂ points north, use its components (f̃ˣ, f̃ʸ) = f̃ (-sin θ, cos θ) along the grid's axes, with θ the angle
# from the grid's ŷ to north (`Operators.rotation_angle`), which vanishes on a `LatitudeLongitudeGrid`.
@inline north_angle(i, j, grid, ℓx, ℓy) = zero(grid)
@inline north_angle(i, j, grid::OrthogonalSphericalShellGridOfSomeKind, ℓx, ℓy) = rotation_angle(i, j, grid, ℓx, ℓy)

@inline f̃ʸᶠᶜᵃ(i, j, k, grid, coriolis) = + f̃ᶠᶜᵃ(i, j, k, grid, coriolis) * cos(north_angle(i, j, grid, face, center))
@inline f̃ˣᶜᶠᵃ(i, j, k, grid, coriolis) = - f̃ᶜᶠᵃ(i, j, k, grid, coriolis) * sin(north_angle(i, j, grid, center, face))

@inline f̃ʸ_ℑz_uᶠᶜᶠ(i, j, k, grid, coriolis, u) = f̃ʸᶠᶜᵃ(i, j, k, grid, coriolis) * ℑzᵃᵃᶠ(i, j, k, grid, Δz_qᶠᶜᶜ, u)
@inline f̃ʸ_ℑx_wᶠᶜᶠ(i, j, k, grid, coriolis, w) = f̃ʸᶠᶜᵃ(i, j, k, grid, coriolis) * ℑxᶠᵃᵃ(i, j, k, grid, Az_qᶜᶜᶠ, w)
@inline f̃ˣ_ℑz_vᶜᶠᶠ(i, j, k, grid, coriolis, v) = f̃ˣᶜᶠᵃ(i, j, k, grid, coriolis) * ℑzᵃᵃᶠ(i, j, k, grid, Δz_qᶜᶠᶜ, v)
@inline f̃ˣ_ℑy_wᶜᶠᶠ(i, j, k, grid, coriolis, w) = f̃ˣᶜᶠᵃ(i, j, k, grid, coriolis) * ℑyᵃᶠᵃ(i, j, k, grid, Az_qᶜᶜᶠ, w)

@inline x_f̃_cross_U(i, j, k, grid, coriolis, U) =
    @inbounds + ℑzᵃᵃᶜ(i, j, k, grid, f̃ʸ_ℑx_wᶠᶜᶠ, coriolis, U[3]) * Az⁻¹ᶠᶜᶜ(i, j, k, grid)

@inline y_f̃_cross_U(i, j, k, grid, coriolis, U) =
    @inbounds - ℑzᵃᵃᶜ(i, j, k, grid, f̃ˣ_ℑy_wᶜᶠᶠ, coriolis, U[3]) * Az⁻¹ᶜᶠᶜ(i, j, k, grid)

@inline z_f̃_cross_U(i, j, k, grid, coriolis, U) =
    @inbounds (ℑyᵃᶜᵃ(i, j, k, grid, f̃ˣ_ℑz_vᶜᶠᶠ, coriolis, U[2]) -
               ℑxᶜᵃᵃ(i, j, k, grid, f̃ʸ_ℑz_uᶠᶜᶠ, coriolis, U[1])) * Δz⁻¹ᶜᶜᶠ(i, j, k, grid)

#####
##### Nontraditional terms on cubed sphere panels
#####

# `rotation_angle` at a staggered location falls back to the cell-center value, and `ℑ(Az w) / Az_face` does not
# return a constant `w` where neighboring areas differ. On cube panels the horizontal rotation vector is instead
# projected on the unit tangent along the face, taken from the chord between the two vertices the face joins
# (+j for a u face, +i for a v face), and w is averaged with the areas of the two cells the face separates.
# `z_f̃_cross_U` is minus the transpose of the w -> (u, v) map in the inner products with weights `Azᶠᶜ Δz`,
# `Azᶜᶠ Δz` and `Azᶜᶜ Δz`, so the pair does no work.
const CubePanel = ConformalCubedSpherePanelGridOfSomeKind

@inline function unit_position(i, j, grid, ℓx, ℓy)
    λ = λnode(i, j, 1, grid, ℓx, ℓy, center)
    φ = φnode(i, j, 1, grid, ℓx, ℓy, center)
    return (hack_cosd(φ) * hack_cosd(λ), hack_cosd(φ) * hack_sind(λ), hack_sind(φ))
end

# z component of the unit tangent at `x` along the chord from the point `a` to the point `b`
@inline function chord_tangent_z(a, b, x)
    c = (b[1] - a[1], b[2] - a[2], b[3] - a[3])
    r = c[1] * x[1] + c[2] * x[2] + c[3] * x[3]
    t = (c[1] - r * x[1], c[2] - r * x[2], c[3] - r * x[3])
    return t[3] / sqrt(t[1]^2 + t[2]^2 + t[3]^2)
end

# z component of the unit tangent at `x` along the chord from vertex `(i, j)` to vertex `(i′, j′)`
@inline chord_tangent_z(i, j, i′, j′, grid, x) =
    chord_tangent_z(unit_position(i, j, grid, face, face), unit_position(i′, j′, grid, face, face), x)

# Grid components of the horizontal rotation vector, `f̃ n̂ ⋅ t`, along the face normal of the other velocity
@inline tilt_uᶠᶜᵃ(i, j, grid, coriolis) = + 2 * coriolis.rotation_rate * chord_tangent_z(i, j, i, j+1, grid, unit_position(i, j, grid, face, center))
@inline tilt_vᶜᶠᵃ(i, j, grid, coriolis) = - 2 * coriolis.rotation_rate * chord_tangent_z(i, j, i+1, j, grid, unit_position(i, j, grid, center, face))

# Sum of the areas of the two cells a face separates (plain two-point, on filled halos)
@inline cell_areasᶠᶜ(i, j, k, grid) = Azᶜᶜᶠ(i-1, j, k, grid) + Azᶜᶜᶠ(i, j, k, grid)
@inline cell_areasᶜᶠ(i, j, k, grid) = Azᶜᶜᶠ(i, j-1, k, grid) + Azᶜᶜᶠ(i, j, k, grid)

@inline x_mean_wᶠᶜᶠ(i, j, k, grid, w) = (Az_qᶜᶜᶠ(i-1, j, k, grid, w) + Az_qᶜᶜᶠ(i, j, k, grid, w)) / cell_areasᶠᶜ(i, j, k, grid)
@inline y_mean_wᶜᶠᶠ(i, j, k, grid, w) = (Az_qᶜᶜᶠ(i, j-1, k, grid, w) + Az_qᶜᶜᶠ(i, j, k, grid, w)) / cell_areasᶜᶠ(i, j, k, grid)

@inline x_f̃_cross_U(i, j, k, grid::CubePanel, coriolis, U) =
    tilt_uᶠᶜᵃ(i, j, grid, coriolis) * ℑzᵃᵃᶜ(i, j, k, grid, x_mean_wᶠᶜᶠ, U[3])

@inline y_f̃_cross_U(i, j, k, grid::CubePanel, coriolis, U) =
    tilt_vᶜᶠᵃ(i, j, grid, coriolis) * ℑzᵃᵃᶜ(i, j, k, grid, y_mean_wᶜᶠᶠ, U[3])

# The transpose: `T u Δz Az_face / (areas)` on the two u faces and two v faces of the cell, at one cell level
@inline x_tilt_transposeᶠᶜᶜ(i, j, k, grid, tilt, u) =
    @inbounds tilt * u[i, j, k] * Δzᶠᶜᶜ(i, j, k, grid) * Azᶠᶜᶜ(i, j, k, grid) / cell_areasᶠᶜ(i, j, k, grid)

@inline y_tilt_transposeᶜᶠᶜ(i, j, k, grid, tilt, v) =
    @inbounds tilt * v[i, j, k] * Δzᶜᶠᶜ(i, j, k, grid) * Azᶜᶠᶜ(i, j, k, grid) / cell_areasᶜᶠ(i, j, k, grid)

# The tilts of the west, east, south and north faces of the cell `(i, j)`. They do not depend on the level,
# and the faces share the four vertices, so each position is evaluated once.
@inline function cell_face_tilts(i, j, grid, coriolis)
    sw = unit_position(i,   j,   grid, face, face)
    se = unit_position(i+1, j,   grid, face, face)
    nw = unit_position(i,   j+1, grid, face, face)
    ne = unit_position(i+1, j+1, grid, face, face)
    Ω = coriolis.rotation_rate

    west  = + 2 * Ω * chord_tangent_z(sw, nw, unit_position(i,   j,   grid, face, center))
    east  = + 2 * Ω * chord_tangent_z(se, ne, unit_position(i+1, j,   grid, face, center))
    south = - 2 * Ω * chord_tangent_z(sw, se, unit_position(i,   j,   grid, center, face))
    north = - 2 * Ω * chord_tangent_z(nw, ne, unit_position(i,   j+1, grid, center, face))

    return west, east, south, north
end

@inline tilt_transposeᶜᶜᶜ(i, j, k, grid, (west, east, south, north), u, v) =
    x_tilt_transposeᶠᶜᶜ(i, j, k, grid, west, u)  + x_tilt_transposeᶠᶜᶜ(i+1, j, k, grid, east, u) +
    y_tilt_transposeᶜᶠᶜ(i, j, k, grid, south, v) + y_tilt_transposeᶜᶠᶜ(i, j+1, k, grid, north, v)

@inline function z_f̃_cross_U(i, j, k, grid::CubePanel, coriolis, U)
    tilts = cell_face_tilts(i, j, grid, coriolis)
    return - (tilt_transposeᶜᶜᶜ(i, j, k-1, grid, tilts, U[1], U[2]) +
              tilt_transposeᶜᶜᶜ(i, j, k,   grid, tilts, U[1], U[2])) / 2 * Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
end

# The traditional part is the scheme's stencil, with one method per scheme to avoid ambiguities with the
# `AbstractRotation{<:Scheme}` methods
@inline hydrostatic(coriolis::SphericalCoriolis) =
    SphericalCoriolis(coriolis.rotation_rate, coriolis.scheme, HydrostaticFormulation())

for Scheme in (:EnstrophyConserving, :EnergyConserving, :TriadScheme,
               :ActiveWeightedEnstrophyConserving, :ActiveWeightedEnergyConserving, :DualGridScheme)
    @eval begin
        @inline x_f_cross_U(i, j, k, grid, coriolis::NonhydrostaticSphericalCoriolis{<:$Scheme}, U) =
            x_f_cross_U(i, j, k, grid, hydrostatic(coriolis), U) + x_f̃_cross_U(i, j, k, grid, coriolis, U)

        @inline y_f_cross_U(i, j, k, grid, coriolis::NonhydrostaticSphericalCoriolis{<:$Scheme}, U) =
            y_f_cross_U(i, j, k, grid, hydrostatic(coriolis), U) + y_f̃_cross_U(i, j, k, grid, coriolis, U)
    end
end

@inline z_f_cross_U(i, j, k, grid, coriolis::NonhydrostaticSphericalCoriolis, U) =
    z_f̃_cross_U(i, j, k, grid, coriolis, U)

Adapt.adapt_structure(to, coriolis::SphericalCoriolis) =
    SphericalCoriolis(Adapt.adapt(to, coriolis.rotation_rate),
                      Adapt.adapt(to, coriolis.scheme),
                      Adapt.adapt(to, coriolis.formulation))

#####
##### Show
#####

function Base.show(io::IO, spherical_coriolis::SphericalCoriolis)
    coriolis_scheme = spherical_coriolis.scheme
    coriolis_formulation = spherical_coriolis.formulation
    rotation_rate   = spherical_coriolis.rotation_rate
    rotation_rate_Earth = Oceananigans.defaults.planet_rotation_rate
    rotation_rate_str = @sprintf("%.2e s⁻¹ = %.2f Ω_Earth", rotation_rate, rotation_rate / rotation_rate_Earth)

    return print(io, "SphericalCoriolis", '\n',
                 "├─ rotation rate: ", rotation_rate_str, '\n',
                 "├─ formulation: ", summary(coriolis_formulation), '\n',
                 "└─ scheme: ", summary(coriolis_scheme))
end
