# Immersed boundaries at the corners of cubed sphere panels, where a corner halo index stands for a different cell
# along x and along y.
using Test
using Random: MersenneTwister
using Oceananigans
using Oceananigans.Utils: getregion
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Operators: Δrᶠᶜᶜ, Δrᶜᶠᶜ, Δr⁻¹ᶠᶜᶜ, Δr⁻¹ᶜᶠᶜ, Δrᶠᶠᶜ, Azᶠᶜᶜ, Azᶜᶠᶜ, Azᶜᶜᶜ, Δzᶠᶜᶜ, Δzᶜᶠᶜ
using Oceananigans.Grids: peripheral_node, inactive_node, static_column_depthᶠᶜᵃ, static_column_depthᶜᶠᵃ, Center, Face

const Ω = 7.292e-5; const G = 9.80665; const R = 6.37122e6; const H = 5960.0; const Halo = 6

cube(N, Nz = 1; z = (-H, 0)) = ConformalCubedSphereGrid(CPU(), Float64; panel_size = (N, N, Nz), z, radius = R,
                                                        horizontal_direction_halo = Halo, z_halo = 4)

# A random depth in each cell, with some land, the same on every run
function random_bottom(N)
    rng = MersenneTwister(7)
    return [(h = -H * rand(rng); rand(rng) < 0.2 ? 0.0 : h) for i in 1:N, j in 1:N, p in 1:6]
end

function set_interior!(grid, bottom)
    field = Field{Center, Center, Nothing}(grid)
    for p in 1:6
        data = getregion(field, p).data
        for j in axes(bottom, 2), i in axes(bottom, 1)
            data[i, j, 1] = bottom[i, j, p]
        end
    end
    return field
end

function immersed_random(N, Nz, Bottom)
    under = cube(N, Nz)
    heights = random_bottom(N)
    λφ(p, i, j) = (getregion(under, p).λᶜᶜᵃ[i, j], getregion(under, p).φᶜᶜᵃ[i, j])
    lookup = Dict(round.(λφ(p, i, j); digits = 6) => heights[i, j, p] for p in 1:6, i in 1:N, j in 1:N)
    return ImmersedBoundaryGrid(under, Bottom((λ, φ) -> get(lookup, round.((λ, φ); digits = 6), -H)))
end

# A face quantity computed by each panel in its halos must be the value the neighboring panel computes on that face
function halo_mismatches(grid, fx, fy, N, k)
    u, v = XFaceField(grid), YFaceField(grid)
    for p in 1:6
        g = getregion(grid, p)
        ud, vd = getregion(u, p).data, getregion(v, p).data
        fill!(parent(ud), NaN); fill!(parent(vd), NaN)
        for j in 1:N, i in 1:N, kk in axes(ud, 3)
            ud[i, j, kk] = fx(i, j, k, g); vd[i, j, kk] = fy(i, j, k, g)
        end
    end
    fill_halo_regions!((u, v); signed = false)
    bad = 0; checked = 0
    for p in 1:6, (field, f) in ((u, fx), (v, fy))
        g = getregion(grid, p); d = getregion(field, p).data
        for j in 1-Halo+1:N+Halo-1, i in 1-Halo+1:N+Halo-1
            (1 <= i <= N && 1 <= j <= N) && continue
            isnan(d[i, j, 1]) && continue
            checked += 1
            isapprox(d[i, j, 1], f(i, j, k, g); atol = 1e-8, rtol = 1e-10) || (bad += 1)
        end
    end
    return bad, checked
end

@testset "Cubed sphere halo faces see the neighbor's columns [$Bottom]" for Bottom in (GridFittedBottom, PartialCellBottom)
    N, Nz = 8, 3
    grid = immersed_random(N, Nz, Bottom)
    quantities = (
        ("peripheral", (i, j, k, g) -> Float64(peripheral_node(i, j, k, g, Face(), Center(), Center())),
                       (i, j, k, g) -> Float64(peripheral_node(i, j, k, g, Center(), Face(), Center()))),
        ("inactive",   (i, j, k, g) -> Float64(inactive_node(i, j, k, g, Face(), Center(), Center())),
                       (i, j, k, g) -> Float64(inactive_node(i, j, k, g, Center(), Face(), Center()))),
        ("spacing",    Δrᶠᶜᶜ, Δrᶜᶠᶜ),
        ("reciprocal", Δr⁻¹ᶠᶜᶜ, Δr⁻¹ᶜᶠᶜ),
        ("depth",      (i, j, k, g) -> static_column_depthᶠᶜᵃ(i, j, g), (i, j, k, g) -> static_column_depthᶜᶠᵃ(i, j, g)))
    for (name, fx, fy) in quantities, k in 1:Nz
        bad, checked = halo_mismatches(grid, fx, fy, N, k)
        @test (name, k, bad) == (name, k, 0)
        @test checked > 6 * 4 * N
    end
end

@testset "Flat immersed bottom leaves no land at the panel corners [$Bottom]" for Bottom in (GridFittedBottom, PartialCellBottom)
    N = 8
    grid = ImmersedBoundaryGrid(cube(N), Bottom((λ, φ) -> -H))
    for p in 1:6
        g = getregion(grid, p)
        for j in 2-Halo:N+Halo-1, i in 2-Halo:N+Halo-1
            @test !peripheral_node(i, j, 1, g, Face(), Center(), Center())
            @test !peripheral_node(i, j, 1, g, Center(), Face(), Center())
            @test Δrᶠᶜᶜ(i, j, 1, g) ≈ H
            @test Δrᶜᶠᶜ(i, j, 1, g) ≈ H
            @test Δrᶠᶠᶜ(i, j, 1, g) ≈ H
            @test static_column_depthᶠᶜᵃ(i, j, g) ≈ H
            @test static_column_depthᶜᶠᵃ(i, j, g) ≈ H
        end
    end
end

# Balanced zonal flow u0 cos φ, with an optional Williamson 5 mountain or land
function run_flow(N, grid, under; u0 = 20.0, days = 1, momentum_advection = WENOVectorInvariant(order = 5))
    model = HydrostaticFreeSurfaceModel(grid; momentum_advection, tracers = (), buoyancy = nothing,
        coriolis = HydrostaticSphericalCoriolis(rotation_rate = Ω),
        free_surface = SplitExplicitFreeSurface(grid; substeps = 30, extend_halos = false, gravitational_acceleration = G))
    for p in 1:6
        g = getregion(under, p); ψ(i, j) = -R * u0 * sind(g.φᶠᶠᵃ[i, j])
        u, v = getregion(model.velocities.u, p), getregion(model.velocities.v, p)
        η = getregion(model.free_surface.displacement, p)
        gi = getregion(grid, p)
        for j in 1:N, i in 1:N
            open_u = !peripheral_node(i, j, size(under, 3), gi, Face(), Center(), Center())
            open_v = !peripheral_node(i, j, size(under, 3), gi, Center(), Face(), Center())
            for k in 1:size(under, 3)
                u[i, j, k] = open_u * -(ψ(i, j+1) - ψ(i, j)) / g.Δyᶠᶜᵃ[i, j]
                v[i, j, k] = open_v *  (ψ(i+1, j) - ψ(i, j)) / g.Δxᶜᶠᵃ[i, j]
            end
            η[i, j, size(under, 3)+1] = -(R * Ω * u0 + u0^2 / 2) * sind(g.φᶜᶜᵃ[i, j])^2 / G
        end
    end
    fill_halo_regions!((model.velocities.u, model.velocities.v)); fill_halo_regions!(model.free_surface.displacement)
    Oceananigans.TimeSteppers.reconcile_state!(model); Oceananigans.TimeSteppers.update_state!(model)
    energy() = sum(Δzᶠᶜᶜ(i, j, 1, getregion(grid, p)) * Azᶠᶜᶜ(i, j, 1, getregion(under, p)) * getregion(model.velocities.u, p)[i, j, 1]^2 / 2 +
                   Δzᶜᶠᶜ(i, j, 1, getregion(grid, p)) * Azᶜᶠᶜ(i, j, 1, getregion(under, p)) * getregion(model.velocities.v, p)[i, j, 1]^2 / 2 +
                   G * getregion(model.free_surface.displacement, p)[i, j, 2]^2 / 2 * Azᶜᶜᶜ(i, j, 1, getregion(under, p))
                   for p in 1:6, i in 1:N, j in 1:N)
    E0 = energy()
    Δt = 7200 / N
    for _ in 1:round(Int, days * 86400 / Δt)
        time_step!(model, Δt)
    end
    fields = (model.velocities.u, model.velocities.v, model.free_surface.displacement)
    state = [Array(interior(getregion(f, p))) for f in fields for p in 1:6]
    return state, energy() / E0 - 1
end

difference(a, b) = maximum(maximum(abs, x .- y) for (x, y) in zip(a, b))

# Twelve steps: without `VertexFrames`, WENO on the cubed sphere amplifies round-off at the cube vertices to order one within a day
@testset "Flat immersed bottom equals the bare cubed sphere [$name]" for (name, Bottom, scheme, vertical) in
        (("partial, WENO",        PartialCellBottom, WENOVectorInvariant(order = 5), (-H, 0)),
         ("grid fitted, WENO",    GridFittedBottom,  WENOVectorInvariant(order = 5), (-H, 0)),
         ("partial, 2nd order",   PartialCellBottom, VectorInvariant(),              (-H, 0)),
         ("partial, no advection", PartialCellBottom, nothing,                       (-H, 0)),
         ("partial, z-star",      PartialCellBottom, WENOVectorInvariant(order = 5), MutableVerticalDiscretization((-H, 0))))
    N = 12
    under = cube(N; z = vertical)
    bare, _  = run_flow(N, under, under; days = 1/12, momentum_advection = scheme)
    under = cube(N; z = vertical)
    wrapped, _ = run_flow(N, ImmersedBoundaryGrid(under, Bottom((λ, φ) -> -H)), under; days = 1/12, momentum_advection = scheme)
    @test difference(bare, wrapped) < 1e-9
end

mountain(λ, φ) = (dλ = atan(sind(λ + 90), cosd(λ + 90)); r = min(π/9, sqrt(dλ^2 + ((φ - 30) * π / 180)^2)); 2000 * (1 - r / (π/9)))

@testset "Williamson 5 energy on the cubed sphere" begin
    N = 24
    under = cube(N)
    grid = ImmersedBoundaryGrid(under, PartialCellBottom((λ, φ) -> -H + mountain(λ, φ)))
    state, drift = run_flow(N, grid, under; days = 2)
    @info "Williamson 5, C$N, day 2" drift
    @test abs(drift) < 2e-3     # 6e-3 with unfilled corner columns, 5e-4 on a Yin-Yang grid
end

@testset "A coastline through a cube vertex" begin
    N = 24
    under = cube(N)
    xyz(λ, φ) = (cosd(φ) * cosd(λ), cosd(φ) * sind(λ), sind(φ))
    g = getregion(under, 1)
    vertex = xyz(g.λᶠᶠᵃ[1, 1], g.φᶠᶠᵃ[1, 1])
    for centre in (vertex, xyz(g.λᶠᶠᵃ[1, 1] + 8, g.φᶠᶠᵃ[1, 1]))
        land(λ, φ) = acosd(clamp(sum(xyz(λ, φ) .* centre), -1, 1)) < 10
        grid = ImmersedBoundaryGrid(under, GridFittedBottom((λ, φ) -> land(λ, φ) ? 100.0 : -H))
        state, drift = run_flow(N, grid, under; days = 5)
        @info "coastline, day 5" drift maximum(maximum(abs, x) for x in state[1:12])
        @test all(x -> all(isfinite, x), state)
        @test maximum(maximum(abs, x) for x in state[1:12]) < 80
        @test abs(drift) < 0.05
    end
end
