include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Utils: getregion

cartesian(λ, φ) = (cosd(φ) * cosd(λ), cosd(φ) * sind(λ), sind(φ))

# Geographic components of solid-body rotation with unit speed about the unit vector `n`
function geographic_velocity(λ, φ, n)
    V = cross(collect(n), collect(cartesian(λ, φ)))
    east = [-sind(λ), cosd(λ), 0]
    north = [-sind(φ) * cosd(λ), -sind(φ) * sind(λ), cosd(φ)]
    return dot(V, east), dot(V, north)
end

# Largest difference between the model's face velocities after `set!` with geographic components and the
# control from the streamfunction ψ = -a n ⋅ x, whose differences along the face edges need no rotation
function geographic_set_error(grid, n)
    model = HydrostaticFreeSurfaceModel(grid; free_surface = SplitExplicitFreeSurface(grid; substeps = 5, extend_halos = false))
    set!(model, u = (λ, φ, z) -> geographic_velocity(λ, φ, n)[1], v = (λ, φ, z) -> geographic_velocity(λ, φ, n)[2])
    Nx, Ny, _ = size(grid)
    error = 0.0
    for region in 1:6
        panel = getregion(grid, region)
        u = getregion(model.velocities.u, region)
        v = getregion(model.velocities.v, region)
        ψ(i, j) = -panel.radius * dot(collect(n), collect(cartesian(panel.λᶠᶠᵃ[i, j], panel.φᶠᶠᵃ[i, j])))
        for j in 1:Ny, i in 1:Nx
            error = max(error,
                        abs(u[i, j, 1] + (ψ(i, j+1) - ψ(i, j)) / panel.Δyᶠᶜᵃ[i, j]),
                        abs(v[i, j, 1] - (ψ(i+1, j) - ψ(i, j)) / panel.Δxᶜᶠᵃ[i, j]))
        end
    end
    return error
end

@testset "set! with geographic velocities on the conformal cubed sphere" begin
    n = (0.36, 0.48, 0.8) # an axis tilted against every panel
    for non_uniform_conformal_mapping in (false, true)
        errors = map((12, 24, 48)) do N
            grid = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, 1), z = (-1, 0), non_uniform_conformal_mapping)
            geographic_set_error(grid, n)
        end
        @info "  set! geographic velocity errors" non_uniform_conformal_mapping n errors
        @test errors[2] < 0.01
        @test errors[3] < errors[2] / 1.8
    end
end

# The bearing, in radians, of the chord from the point `a` to the point `b` (both `(λ, φ)` in degrees) seen from `p`
function chord_bearing(p, a, b)
    λ, φ = Float64.(p)
    east = [-sind(λ), cosd(λ), 0]
    north = [-sind(φ) * cosd(λ), -sind(φ) * sind(λ), cosd(φ)]
    chord = collect(cartesian(Float64.(b)...)) .- collect(cartesian(Float64.(a)...))
    return atan(dot(chord, east), dot(chord, north))
end

@testset "Face angles of the conformal cubed sphere keep their precision in Float32" begin
    N = 90
    grid = ConformalCubedSphereGrid(CPU(), Float32; panel_size = (N, N, 1), z = (-1, 0))
    error = 0.0
    for region in 1:6
        g = getregion(grid, region)
        for j in 1:N, i in 1:N
            θ = Oceananigans.Operators.rotation_angle(i, j, g, Face(), Center())
            reference = chord_bearing((g.λᶠᶜᵃ[i, j], g.φᶠᶜᵃ[i, j]),
                                      (g.λᶠᶠᵃ[i, j], g.φᶠᶠᵃ[i, j]), (g.λᶠᶠᵃ[i, j+1], g.φᶠᶠᵃ[i, j+1]))
            error = max(error, abs(rem2pi(Float64(θ) - reference, RoundNearest)))
        end
    end
    @info "  Float32 face angle error" error
    @test error < 2e-6
end
