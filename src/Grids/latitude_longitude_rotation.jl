using StaticArrays: @SMatrix, SVector

"""
$(TYPEDEF)

The rotation of a grid whose north pole lies at the geographic longitude and latitude `north_pole = (λ₀, φ₀)`,
in degrees, so that the grid's own longitude and latitude are rotated relative to the geographic ones.
"""
struct LatitudeLongitudeRotation{FT}
    north_pole :: FT
end

# The rotation of a `LatitudeLongitudeGrid` with the trigonometric functions of the latitude of its north pole and of the
# grid's own coordinates, from which the sine of the geographic latitude of its nodes follows without them. Every kernel
# receives the grid, whose size adds to the cost of compiling it, so they are held in one vector: sin φ₀ and cos φ₀, then
# sin φ′ and cos φ′ at the `Nφᶜ` centers and the `Nφᶠ` faces, then cos λ′ at the `Nλᶜ` centers and at the faces, which
# start at the grid's indices `j = φ_offset + 1` and `i = λ_offset + 1`.
struct PrecomputedRotation{P, V}
    north_pole :: P
    trigonometry :: V
    φ_offset :: Int
    λ_offset :: Int
    Nφᶜ :: Int
    Nφᶠ :: Int
    Nλᶜ :: Int
end

precompute_rotation(::Nothing, args...) = nothing
precompute_rotation(rotation::PrecomputedRotation, args...) = rotation

function precompute_rotation(rotation::LatitudeLongitudeRotation, FT, arch, λᶠᵃᵃ, λᶜᵃᵃ, φᵃᶠᵃ, φᵃᶜᵃ)
    φ, φᶠ, λ, λᶠ = map(ξ -> on_architecture(CPU(), ξ), (φᵃᶜᵃ, φᵃᶠᵃ, λᶜᵃᵃ, λᶠᵃᵃ))
    first(axes(φ, 1)) == first(axes(φᶠ, 1)) && first(axes(λ, 1)) == first(axes(λᶠ, 1)) ||
        throw(ArgumentError("The center and face coordinates of a rotated grid must start at the same index."))
    nodes(ξ) = [ξ[i] for i in first(axes(ξ, 1)):last(axes(ξ, 1))]
    sine(ξ) = sinpi(ξ / 180)
    cosine(ξ) = cospi(ξ / 180)
    φ₀ = convert(FT, last(rotation.north_pole))
    trigonometry = vcat(sine(φ₀), cosine(φ₀), sine.(nodes(φ)), cosine.(nodes(φ)), sine.(nodes(φᶠ)), cosine.(nodes(φᶠ)),
                        cosine.(nodes(λ)), cosine.(nodes(λᶠ)))
    return PrecomputedRotation(rotation.north_pole, on_architecture(arch, trigonometry),
                               first(axes(φ, 1)) - 1, first(axes(λ, 1)) - 1, length(φ), length(φᶠ), length(λ))
end

with_trigonometry(r::PrecomputedRotation, trigonometry) = PrecomputedRotation(r.north_pole, trigonometry, r.φ_offset, r.λ_offset, r.Nφᶜ, r.Nφᶠ, r.Nλᶜ)

Adapt.adapt_structure(to, r::PrecomputedRotation) = with_trigonometry(r, Adapt.adapt(to, r.trigonometry))
Architectures.on_architecture(arch::AbstractSerialArchitecture, r::PrecomputedRotation) = with_trigonometry(r, on_architecture(arch, r.trigonometry))

# The trigonometric functions of the latitude of the north pole, and of the grid's own latitude at row `j` and longitude
# at column `i`
@inline pole_sine_latitude(r::PrecomputedRotation) = @inbounds r.trigonometry[1]
@inline pole_cosine_latitude(r::PrecomputedRotation) = @inbounds r.trigonometry[2]
@inline sine_latitude(r::PrecomputedRotation, j, ::Center) = @inbounds r.trigonometry[2 + j - r.φ_offset]
@inline cosine_latitude(r::PrecomputedRotation, j, ::Center) = @inbounds r.trigonometry[2 + r.Nφᶜ + j - r.φ_offset]
@inline sine_latitude(r::PrecomputedRotation, j, ::Face) = @inbounds r.trigonometry[2 + 2r.Nφᶜ + j - r.φ_offset]
@inline cosine_latitude(r::PrecomputedRotation, j, ::Face) = @inbounds r.trigonometry[2 + 2r.Nφᶜ + r.Nφᶠ + j - r.φ_offset]
@inline cosine_longitude(r::PrecomputedRotation, i, ::Center) = @inbounds r.trigonometry[2 + 2r.Nφᶜ + 2r.Nφᶠ + i - r.λ_offset]
@inline cosine_longitude(r::PrecomputedRotation, i, ::Face) = @inbounds r.trigonometry[2 + 2r.Nφᶜ + 2r.Nφᶠ + r.Nλᶜ + i - r.λ_offset]

# Convert from Spherical to Cartesian
function spherical_to_cartesian(φ, λ; radius = 1, check_latitude_bounds = true)
    check_latitude_bounds && abs(φ) > π/2 && error("Latitude φ must be within -90 ≤ φ ≤ 90 degrees.")
    x = radius * cos(λ) * cos(φ)
    y = radius * sin(λ) * cos(φ)
    z = radius * sin(φ)
    return x, y, z
end

# Convert from Cartesian to Spherical
function cartesian_to_spherical(x, y, z)
    φ = atan(z, sqrt(x*x + y*y))
    λ = atan(y, x)
    return φ, λ
end

function cartesian_to_spherical(X)
    x, y, z = X
    return cartesian_to_spherical(x, y, z)
end

# Rotation about y-axis by dφ (Change in Latitude)
y_rotation_matrix(dφ) = @SMatrix [ cos(dφ)  0  sin(dφ)
                                   0        1  0
                                  -sin(dφ)  0  cos(dφ)]

# Rotation about z-axis by dλ (Change in Longitude)
z_rotation_matrix(dλ) = @SMatrix [cos(dλ) -sin(dλ) 0
                                  sin(dλ)  cos(dλ) 0
                                  0        0       1]

"""
$(TYPEDSIGNATURES)

Return the geographic longitude and latitude `(λ, φ)` corresponding to the rotated
coordinates `(λ′, φ′)` on a grid whose north pole is located at `(λ₀, φ₀)`. All
arguments are interpreted in degrees. The rotation aligns the grid pole with the
geographic pole, then maps the rotated point back to geographic coordinates.
"""
function rotate_coordinates(λ′, φ′, λ₀, φ₀)
    FT = typeof(float(λ′))
    λ′, φ′, dλ, φ₀ = deg2rad(convert(FT, λ′)), deg2rad(convert(FT, φ′)), deg2rad(convert(FT, λ₀)), deg2rad(convert(FT, φ₀))
    dφ = convert(FT, π) / 2 - φ₀
    X′ = SVector(spherical_to_cartesian(φ′, λ′; check_latitude_bounds = false)...)
    X = z_rotation_matrix(dλ) * y_rotation_matrix(dφ) * X′
    φ, λ = cartesian_to_spherical(X)
    return rad2deg(λ), rad2deg(φ)
end

# The angle θ (radians) from the geographic basis at the geographic point `(λ, φ)` to the basis of a frame whose north
# pole is at `(λ₀, φ₀)` (degrees), with the convention of `Operators.rotation_angle`: the bearing of the frame's pole.
@inline function rotated_basis_angle(λ, φ, λ₀, φ₀)
    FT = typeof(deg2rad(λ))
    λ, φ, λ₀, φ₀ = deg2rad(convert(FT, λ)), deg2rad(convert(FT, φ)), deg2rad(convert(FT, λ₀)), deg2rad(convert(FT, φ₀))
    sinθ = cos(φ₀) * sin(λ₀ - λ)
    cosθ = cos(φ) * sin(φ₀) - sin(φ) * cos(φ₀) * cos(λ - λ₀)
    return atan(sinθ, cosθ)
end
