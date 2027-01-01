include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Architectures: on_architecture
using Oceananigans.Coriolis: NonhydrostaticFormulation, x_f̃_cross_U, y_f̃_cross_U, z_f̃_cross_U
using Oceananigans.Grids: halo_size
using Oceananigans.MultiRegion: StarVolumeFlux, set_line_mean_velocity!
using Oceananigans.Operators: Azᶠᶜᶜ, Azᶜᶠᶜ, Azᶜᶜᶜ, Δzᶜᶜᶜ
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
        panel = on_architecture(CPU(), getregion(grid, region))
        u = Array(interior(getregion(model.velocities.u, region)))
        v = Array(interior(getregion(model.velocities.v, region)))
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
    for arch in archs, non_uniform_conformal_mapping in (false, true)
        errors = map((12, 24, 48)) do N
            grid = ConformalCubedSphereGrid(arch; panel_size = (N, N, 1), z = (-1, 0), non_uniform_conformal_mapping)
            geographic_set_error(grid, n)
        end
        @info "  set! geographic velocity errors [$(typeof(arch))]" non_uniform_conformal_mapping n errors
        @test errors[2] < 0.01
        @test errors[3] < errors[2] / 1.8
    end
end

# With a StarVolumeFlux, u and v are means along the lines between cell centers, which `set_line_mean_velocity!` computes
@testset "set! with geographic velocities on a cubed sphere with a StarVolumeFlux" begin
    n = (0.36, 0.48, 0.8)
    for arch in archs
        grid = ConformalCubedSphereGrid(arch; panel_size = (16, 16, 2), z = (-1, 0), horizontal_direction_halo = 4, volume_flux_operator = StarVolumeFlux())
        model = HydrostaticFreeSurfaceModel(grid; free_surface = SplitExplicitFreeSurface(grid; substeps = 5, extend_halos = false))
        reference = (u = XFaceField(grid), v = YFaceField(grid))
        set_line_mean_velocity!(reference, r -> Tuple(cross(collect(n), collect(r))))

        Hz = halo_size(grid)[3]

        # largest difference at level k from `factor` times the reference, in halos too
        difference(k, factor) = maximum(1:6) do region
            maximum((:u, :v)) do name
                values, expected = [Array(parent(getregion(U[name], region)))[2:end-1, 2:end-1, k + Hz] for U in (model.velocities, reference)]
                maximum(abs, values .- factor .* expected)
            end
        end

        geographic(component) = (λ, φ, z) -> geographic_velocity(λ, φ, n)[component]
        set!(model, u = geographic(1), v = geographic(2))
        @test difference(1, 1) < 1e-12
        @test difference(2, 1) < 1e-12

        sheared(component) = (λ, φ, z) -> z * geographic_velocity(λ, φ, n)[component]
        set!(model, u = sheared(1), v = sheared(2))
        @test difference(1, -3/4) < 1e-12
        @test difference(2, -1/4) < 1e-12

        set!(model, u = 1) # eastward
        set_line_mean_velocity!(reference, r -> (-r[2], r[1], 0) ./ hypot(r[1], r[2]))
        @test difference(1, 1) < 1e-12

        @test_throws ArgumentError set!(model, u = XFaceField(grid), v = YFaceField(grid))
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

# The unit tangent of the sphere at `x`, `(λ, φ)` in degrees, along the chord from vertex `a` to vertex `b` of a panel
function edge_tangent(panel, a, b, x)
    A, B = [collect(cartesian(panel.λᶠᶠᵃ[c...], panel.φᶠᶠᵃ[c...])) for c in (a, b)]
    r = collect(cartesian(x...))
    return normalize((B - A) - dot(B - A, r) * r)
end

@testset "Nontraditional Coriolis terms on the conformal cubed sphere" begin
    Random.seed!(123)
    N, Nz = 12, 4
    coriolis = SphericalCoriolis(rotation_rate = 1/2, formulation = NonhydrostaticFormulation()) # 2Ω = 1

    for non_uniform_conformal_mapping in (false, true)
        grid = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, Nz), z = (-1, 0), radius = 1, non_uniform_conformal_mapping)
        u, v, w = XFaceField(grid), YFaceField(grid), ZFaceField(grid)

        # A constant w is accelerated along each face's normal. With the vertical r̂, the normal of an x-face is t̂ × r̂ for the
        # tangent t̂ along its edge (toward +j), and -2Ω ẑ × w r̂ ⋅ (t̂ × r̂) = -2Ω w t̂ ⋅ ẑ. For a y-face, r̂ × t̂ (t̂ toward +i).
        set!(w, 1)
        foreach(region -> parent(getregion(w, region)) .= 1, 1:6)
        errors = Float64[]
        for region in 1:6
            G = getregion(grid, region)
            U = map(c -> getregion(c, region), (u, v, w))
            for j in 1:N, i in 1:N
                push!(errors, abs(x_f̃_cross_U(i, j, 2, G, coriolis, U) - edge_tangent(G, (i, j), (i, j+1), (G.λᶠᶜᵃ[i, j], G.φᶠᶜᵃ[i, j]))[3]),
                              abs(y_f̃_cross_U(i, j, 2, G, coriolis, U) + edge_tangent(G, (i, j), (i+1, j), (G.λᶜᶠᵃ[i, j], G.φᶜᶠᵃ[i, j]))[3]))
            end
        end
        @info "  Nontraditional acceleration of a constant w" non_uniform_conformal_mapping maximum(errors)
        @test maximum(errors) < 1e-12

        # The terms do no work on any velocity without flow through the top and bottom
        for c in (u, v, w), region in 1:6
            interior(getregion(c, region)) .= randn.()
        end
        for region in 1:6, k in (1, Nz+1)
            interior(getregion(w, region), :, :, k) .= 0
        end
        fill_halo_regions!((u, v))
        fill_halo_regions!(w)

        work, magnitude = 0.0, 0.0
        for region in 1:6
            G = getregion(grid, region)
            U = map(c -> getregion(c, region), (u, v, w))
            for k in 1:Nz, j in 1:N, i in 1:N
                W = (Azᶠᶜᶜ(i, j, k, G) * U[1][i, j, k] * x_f̃_cross_U(i, j, k, G, coriolis, U),
                     Azᶜᶠᶜ(i, j, k, G) * U[2][i, j, k] * y_f̃_cross_U(i, j, k, G, coriolis, U),
                     Azᶜᶜᶜ(i, j, k, G) * U[3][i, j, k] * z_f̃_cross_U(i, j, k, G, coriolis, U))
                work += sum(W)
                magnitude += sum(abs, W)
            end
        end
        @info "  Nontraditional work" non_uniform_conformal_mapping work / magnitude
        @test abs(work) / magnitude < 1e-12
    end
end
