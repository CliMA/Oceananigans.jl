using StaticArrays: @SMatrix, SVector

"""
$(TYPEDEF)

The rotation of a grid whose north pole lies at the geographic longitude and latitude `north_pole = (λ₀, φ₀)`,
in degrees, so that the grid's own longitude and latitude are rotated relative to the geographic ones.
"""
struct LatitudeLongitudeRotation{FT}
    north_pole :: FT
end

# The rotation held by a `LatitudeLongitudeGrid`: its north pole, in degrees, and the sine and cosine of the pole's latitude
struct GridRotation{FT}
    north_pole :: Tuple{FT, FT}
    sinφ₀ :: FT
    cosφ₀ :: FT
end

function GridRotation(FT, rotation::LatitudeLongitudeRotation)
    λ₀, φ₀ = convert.(FT, rotation.north_pole)
    sinφ₀, cosφ₀ = sincospi(φ₀ / 180)
    return GridRotation((λ₀, φ₀), sinφ₀, cosφ₀)
end

grid_orientation(FT, ::Nothing) = nothing
grid_orientation(FT, rotation::GridRotation) = GridRotation(FT, LatitudeLongitudeRotation(rotation.north_pole))
grid_orientation(FT, rotation::LatitudeLongitudeRotation) = GridRotation(FT, rotation)

# The `rotation` keyword argument that rebuilds a grid with the given orientation
rotation_argument(::Nothing) = nothing
rotation_argument(orientation::GridRotation) = LatitudeLongitudeRotation(orientation.north_pole)

# The sine of the geographic latitude of the point at the grid's own longitude λ′ and latitude φ′ (degrees),
# sin φ = sin φ₀ sin φ′ - cos φ₀ cos φ′ cos λ′
@inline function geographic_sine_latitude(r::GridRotation, λ′, φ′)
    sinφ′, cosφ′ = sincospi(φ′ / 180)
    cosλ′ = cospi(λ′ / 180)
    return r.sinφ₀ * sinφ′ - r.cosφ₀ * cosφ′ * cosλ′
end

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
