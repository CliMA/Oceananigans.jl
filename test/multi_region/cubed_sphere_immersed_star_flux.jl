include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: KineticEnergyUpwinding
using Oceananigans.MultiRegion: StarVolumeFlux, VertexFrames, LevelwiseFitting, ColumnwiseFitting, NoFitting, set_line_mean_velocity!, compute_face_normal_velocities!
using Oceananigans.Operators
using Oceananigans.Utils: getregion

const N = 16
const Nz = 4
const H = 4000

unit_vector(λ, φ) = (cosd(φ) * cosd(λ), cosd(φ) * sind(λ), sind(φ))
degrees_between(a, b) = acosd(clamp(sum(a .* b), -1, 1))

# a cube vertex, a point on a panel seam and a panel center
const places = (unit_vector(45, 35.26), unit_vector(135, 0), unit_vector(270, 0))
distance_to_places(λ, φ) = minimum(degrees_between(unit_vector(λ, φ), p) for p in places)

continents(λ, φ) = distance_to_places(λ, φ) < 15 ? 100 : -H

# land surrounded by steps, one level deeper every 5 degrees
function stepped(λ, φ)
    d = distance_to_places(λ, φ)
    return d < 10 ? 100 : d < 25 ? -H / 4 * floor((d - 5) / 5) : -H
end

underlying_grid(; flux = StarVolumeFlux(), z = (-H, 0)) = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, Nz), z, z_halo = 4,
                                                                      horizontal_direction_halo = 6, volume_flux_operator = flux)

frames(; immersed_fitting = LevelwiseFitting()) =
    WENOVectorInvariant(vorticity_order = 5, upwinding = KineticEnergyUpwinding(),
                        reconstruction_geometry = VertexFrames(; radius = 6, immersed_fitting,
                                                               planetary_vorticity = HydrostaticSphericalCoriolis()))

function model_on(grid; momentum_advection = WENOVectorInvariant(order = 5), coriolis = nothing)
    free_surface = SplitExplicitFreeSurface(grid; substeps = 30, extend_halos = false)
    return HydrostaticFreeSurfaceModel(grid; momentum_advection, free_surface, tracer_advection = WENO(), tracers = (:b, :c),
                                       buoyancy = BuoyancyTracer(), coriolis, closure = nothing)
end

# rotation about an axis that crosses the coasts, with vertical shear
function set_flow!(model)
    axis = (0.4, -0.3, 0.7)
    U(r) = 20 .* (axis[2] * r[3] - axis[3] * r[2], axis[3] * r[1] - axis[1] * r[3], axis[1] * r[2] - axis[2] * r[1])
    set_line_mean_velocity!(model.velocities, U)
    for r in 1:6, k in 1:Nz, field in (model.velocities.u, model.velocities.v)
        interior(getregion(field, r), :, :, k) .*= k / Nz
    end
    set!(model, c = 1, b = (λ, φ, z) -> 1e-6 * z)
    return nothing
end

blocked(i, j, k, grid, ℓx, ℓy) = Oceananigans.ImmersedBoundaries.immersed_peripheral_node(i, j, k, grid, ℓx, ℓy, Center())
wet(i, j, k, grid) = !Oceananigans.ImmersedBoundaries.immersed_cell(i, j, k, grid)

function largest_on_blocked_faces(grid, u, v)
    largest = 0.0
    for r in 1:6, k in 1:Nz, j in 1:N, i in 1:N
        g = getregion(grid, r)
        blocked(i, j, k, g, Face(), Center()) && (largest = max(largest, abs(getregion(u, r)[i, j, k])))
        blocked(i, j, k, g, Center(), Face()) && (largest = max(largest, abs(getregion(v, r)[i, j, k])))
    end
    return largest
end

function depth_integrated_blocked(grid, U, V)
    largest = 0.0
    for r in 1:6, j in 1:N, i in 1:N
        g = getregion(grid, r)
        all(k -> blocked(i, j, k, g, Face(), Center()), 1:Nz) && (largest = max(largest, abs(getregion(U, r)[i, j, 1])))
        all(k -> blocked(i, j, k, g, Center(), Face()), 1:Nz) && (largest = max(largest, abs(getregion(V, r)[i, j, 1])))
    end
    return largest
end

function volume_and_content(grid, model)
    volume = 0.0
    for r in 1:6, j in 1:N, i in 1:N
        g = getregion(grid, r)
        volume += Azᶜᶜᶜ(i, j, Nz, g) * getregion(model.free_surface.displacement, r)[i, j, Nz+1]
    end
    return volume
end

# the largest |∑ Δz (u Δy) difference of transport velocities and barotropic fluxes| over the faces, relative
function transport_mismatch(grid, model)
    Ũ, Ṽ = model.free_surface.filtered_state.Ũ, model.free_surface.filtered_state.Ṽ
    ũ, ṽ = model.transport_velocities.u, model.transport_velocities.v
    mismatch = 0.0
    scale = 0.0
    for r in 1:6, j in 1:N, i in 1:N
        g = getregion(grid, r)
        for (transport, filtered, ℓx, ℓy) in ((ũ, Ũ, Face(), Center()), (ṽ, Ṽ, Center(), Face()))
            integral = sum(k -> blocked(i, j, k, g, ℓx, ℓy) ? 0.0 : getregion(transport, r)[i, j, k] * H / Nz, 1:Nz)
            mismatch = max(mismatch, abs(integral - getregion(filtered, r)[i, j, 1]))
            scale = max(scale, abs(getregion(filtered, r)[i, j, 1]))
        end
    end
    return mismatch / scale
end

function tracer_departure(grid, model)
    departure = 0.0
    for r in 1:6, k in 1:Nz, j in 1:N, i in 1:N
        wet(i, j, k, getregion(grid, r)) && (departure = max(departure, abs(getregion(model.tracers.c, r)[i, j, k] - 1)))
    end
    return departure
end

largest_speed(model) = maximum(maximum(abs, interior(getregion(q, r))) for q in (model.velocities.u, model.velocities.v) for r in 1:6)

@testset "StarVolumeFlux over GridFittedBottom" begin
    schemes = (stock = WENOVectorInvariant(order = 5), frames = frames(), blended = frames(immersed_fitting = LevelwiseFitting(blend_levels = 2)),
               column = frames(immersed_fitting = ColumnwiseFitting()), native = frames(immersed_fitting = NoFitting()))

    for (name, momentum_advection) in pairs(schemes), bottom in (continents, stepped)
        @testset "$name, $bottom" begin
            grid = ImmersedBoundaryGrid(underlying_grid(), GridFittedBottom(bottom))
            model = model_on(grid; momentum_advection)
            set_flow!(model)
            @test largest_on_blocked_faces(grid, model.volume_fluxes.velocities...) == 0
            volume = volume_and_content(grid, model)

            for n in 1:20
                time_step!(model, 600)
            end

            ũ, ṽ = model.volume_fluxes.velocities
            filtered = model.free_surface.filtered_state
            mismatch = transport_mismatch(grid, model)
            departure = tracer_departure(grid, model)
            volume_change = abs(volume_and_content(grid, model) - volume) / (4π * 6.371e6^2)

            @test largest_on_blocked_faces(grid, ũ, ṽ) == 0
            @test largest_on_blocked_faces(grid, model.transport_velocities.u, model.transport_velocities.v) == 0
            @test largest_on_blocked_faces(grid, model.velocities.u, model.velocities.v) == 0
            @test depth_integrated_blocked(grid, filtered.Ũ, filtered.Ṽ) == 0
            @test mismatch < 1e-12
            @test departure < 1e-12
            @test volume_change < 1e-12
        end

        @testset "$name, rest over $bottom" begin
            grid = ImmersedBoundaryGrid(underlying_grid(), GridFittedBottom(bottom))
            model = model_on(grid; momentum_advection)
            set!(model, c = 1, b = (λ, φ, z) -> 1e-5 * z)
            for n in 1:20
                time_step!(model, 600)
            end
            @test largest_speed(model) == 0
        end
    end

    @testset "two-dimensional fields are masked at the surface" begin
        grid = ImmersedBoundaryGrid(underlying_grid(), GridFittedBottom(continents))
        u, v = Field{Face, Center, Nothing}(grid), Field{Center, Face, Nothing}(grid)
        ũ, ṽ = Field{Face, Center, Nothing}(grid), Field{Center, Face, Nothing}(grid)
        set_line_mean_velocity!((; u, v), r -> (-r[2], r[1], zero(r[1])))
        compute_face_normal_velocities!(ũ, ṽ, u, v)
        largest = maximum(abs(getregion(q, r)[i, j, 1]) for (q, ℓx, ℓy) in ((ũ, Face(), Center()), (ṽ, Center(), Face()))
                          for r in 1:6, i in 1:N, j in 1:N if blocked(i, j, Nz, getregion(grid, r), ℓx, ℓy))
        @test largest == 0
    end

    @testset "planetary vorticity in the frames and in the model" begin
        @test_throws ArgumentError model_on(underlying_grid(); momentum_advection = frames(), coriolis = HydrostaticSphericalCoriolis())
    end

    @testset "no solid cells" begin
        for momentum_advection in (WENOVectorInvariant(order = 5), frames())
            models = map((underlying_grid(), ImmersedBoundaryGrid(underlying_grid(), GridFittedBottom(-2H)))) do grid
                model = model_on(grid; momentum_advection)
                set_flow!(model)
                for n in 1:5
                    time_step!(model, 600)
                end
                model
            end
            differences = map((m -> m.velocities.u, m -> m.velocities.v, m -> m.tracers.b, m -> m.free_surface.displacement)) do field
                maximum(maximum(abs, interior(getregion(field(models[1]), r)) .- interior(getregion(field(models[2]), r))) for r in 1:6)
            end
            @test all(differences .< 1e-11)
        end
    end
end

@testset "StarVolumeFlux with ZStarCoordinate" begin
    for bottom in (nothing, stepped)
        @testset "$bottom" begin
            underlying = underlying_grid(z = MutableVerticalDiscretization(collect(range(-H, 0, Nz + 1))))
            grid = isnothing(bottom) ? underlying : ImmersedBoundaryGrid(underlying, GridFittedBottom(bottom))
            free_surface = SplitExplicitFreeSurface(grid; substeps = 30, extend_halos = false)
            model = HydrostaticFreeSurfaceModel(grid; momentum_advection = WENOVectorInvariant(order = 5), free_surface,
                                                vertical_coordinate = ZStarCoordinate(), tracers = (:b, :c),
                                                tracer_advection = WENO(), buoyancy = nothing)
            set_flow!(model)

            content() = sum(sum(getregion(model.tracers.c, r)[i, j, k] * Azᶜᶜᶜ(i, j, k, getregion(grid, r)) *
                                Δzᶜᶜᶜ(i, j, k, getregion(grid, r)) * wet(i, j, k, getregion(grid, r))
                                for i in 1:N, j in 1:N, k in 1:Nz) for r in 1:6)
            initial_content = content()

            for n in 1:20
                time_step!(model, 600)
            end

            @test tracer_departure(grid, model) < 1e-12
            @test content() ≈ initial_content rtol=1e-12
            # the surface of the z-star grid moves with the vertical velocity of the momentum step, so nothing crosses it
            @test maximum(maximum(abs, interior(getregion(model.velocities.w, r), :, :, Nz+1)) for r in 1:6) < 1e-12
            @test maximum(maximum(abs, interior(getregion(model.free_surface.displacement, r))) for r in 1:6) > 1
        end
    end
end

# The weights at a column stretching, assembled by the host function from the scaled flux weights
function reference_weights(solver, grid, su, sv)
    gradient, divergence = zero(solver.gradient), zero(solver.divergence)

    for p in 1:6
        g = getregion(grid, p)
        wu, wv = map(Array, solver.flux_weights[p])
        u = getregion(su, p)
        v = getregion(sv, p)
        scaled_wu, scaled_wv = copy(wu), copy(wv)

        for j in 1:N, i in 1:N+1
            neighbors = (u[i, j, 1], u[i, j-1, 1], u[i, j+1, 1], v[i-1, j, 1], v[i, j, 1], v[i-1, j+1, 1], v[i, j+1, 1])
            scaled_wu[:, i, j] .= wu[:, i, j] .* u[i, j, 1] ./ collect(neighbors)
        end

        for j in 1:N+1, i in 1:N
            neighbors = (v[i, j, 1], v[i-1, j, 1], v[i+1, j, 1], u[i, j-1, 1], u[i, j, 1], u[i+1, j-1, 1], u[i+1, j, 1])
            scaled_wv[:, i, j] .= wv[:, i, j] .* v[i, j, 1] ./ collect(neighbors)
        end

        parts = zeros(32, 4)
        for j in 1:N, i in 1:N
            Oceananigans.MultiRegion.BarotropicSolvers.divergence_parts!(parts, g, scaled_wu, scaled_wv, nothing, i, j)
            divergence[i, j, p, :] .= vec(sum(parts, dims = 2))[1:12]
            gradient[i, j, p, 1] = Array(solver.gradient)[i, j, p, 1] * u[i, j, 1]^2
            gradient[i, j, p, 2] = Array(solver.gradient)[i, j, p, 2] * v[i, j, 1]^2
        end
    end

    return gradient, divergence
end

@testset "Barotropic weights at a column stretching" begin
    grid = underlying_grid(z = MutableVerticalDiscretization(collect(range(-H, 0, Nz + 1))))
    free_surface = SplitExplicitFreeSurface(grid; substeps = 30, extend_halos = false)
    model = HydrostaticFreeSurfaceModel(grid; free_surface, vertical_coordinate = ZStarCoordinate())
    fluxes = model.volume_fluxes
    solver = fluxes.barotropic_solver
    su, sv = fluxes.stretching.factors

    for r in 1:6, j in -2:N+3, i in -2:N+3
        getregion(su, r)[i, j, 1] = 1 + sin(i + 2j + 3r) / 5
        getregion(sv, r)[i, j, 1] = 1 + cos(3i - j + r) / 5
    end

    gradient, divergence = reference_weights(solver, grid, su, sv)
    Oceananigans.MultiRegion.BarotropicSolvers.update_barotropic_weights!(solver, grid, (su, sv))

    @test maximum(abs, solver.moving.gradient .- gradient) <= 1e-13 * maximum(abs, gradient)
    @test maximum(abs, solver.moving.divergence .- divergence) <= 1e-13 * maximum(abs, divergence)
    @test maximum(abs, divergence .- solver.divergence) > 1e-3 * maximum(abs, divergence)
end

@testset "StarVolumeFlux with ZStarCoordinate rejects what it cannot advance" begin
    grid = underlying_grid(z = MutableVerticalDiscretization(collect(range(-H, 0, Nz + 1))))
    free_surface() = SplitExplicitFreeSurface(grid; substeps = 30, extend_halos = false)
    model(; kw...) = HydrostaticFreeSurfaceModel(grid; free_surface = free_surface(), vertical_coordinate = ZStarCoordinate(), kw...)

    rain(λ, φ, z, t) = 1e-7
    @test_throws "this forcing of η" time_step!(model(forcing = (; η = rain)), 600)
    @test_throws "SSPRungeKutta3" time_step!(model(timestepper = :SSPRungeKutta3), 600)
end

# A freshwater flux as NumericalEarth applies it on a z★ grid: `Jʷ` forces η, and the tracer `S` has the top flux
# `S Jʷ`, which removes the tracer that the entering volume would otherwise carry in
function freshwater_model(; flux, bottom = stepped, timestepper = :SplitRungeKutta3)
    underlying = underlying_grid(; flux, z = MutableVerticalDiscretization(collect(range(-H, 0, Nz + 1))))
    grid = ImmersedBoundaryGrid(underlying, GridFittedBottom(bottom))
    Jʷ = Field{Center, Center, Nothing}(grid)
    carried(i, j, grid, clock, fields, J) = @inbounds fields.S[i, j, grid.Nz] * J[i, j, 1]
    S_bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center()),
                                    top = FluxBoundaryCondition(carried; discrete_form = true, parameters = Jʷ))
    free_surface = SplitExplicitFreeSurface(grid; substeps = 30, extend_halos = false)
    model = HydrostaticFreeSurfaceModel(grid; momentum_advection = WENOVectorInvariant(order = 5), free_surface, timestepper,
                                        vertical_coordinate = ZStarCoordinate(), tracers = (:b, :c, :S), tracer_advection = WENO(),
                                        buoyancy = nothing, forcing = (; η = Jʷ), boundary_conditions = (; S = S_bcs))
    return grid, model, Jʷ
end

function set_freshwater!(grid, Jʷ, flux)
    for r in 1:6
        g = getregion(grid, r)
        for j in 1:N, i in 1:N
            getregion(Jʷ, r)[i, j, 1] = wet(i, j, Nz, g) ? flux(g.underlying_grid.λᶜᶜᵃ[i, j], g.underlying_grid.φᶜᶜᵃ[i, j]) : 0
        end
    end
    Oceananigans.BoundaryConditions.fill_halo_regions!(Jʷ)
    return nothing
end

integrate(grid, f) = sum(f(r, i, j, k, getregion(grid, r)) for r in 1:6, k in 1:Nz, j in 1:N, i in 1:N
                         if wet(i, j, k, getregion(grid, r)))
tracer_content(grid, q) = integrate(grid, (r, i, j, k, g) -> getregion(q, r)[i, j, k] * Vᶜᶜᶜ(i, j, k, g))
largest_difference(a, b) = maximum(maximum(abs, interior(getregion(a, r)) .- interior(getregion(b, r))) for r in 1:6)

@testset "StarVolumeFlux with ZStarCoordinate and a freshwater flux" begin
    uniform(λ, φ) = 1e-5
    patchy(λ, φ) = 2e-5 * sind(3λ) * cosd(2φ) + 5e-6 * sind(φ)

    for timestepper in (:SplitRungeKutta3, :QuasiAdamsBashforth2), (name, flux) in (("uniform", uniform), ("patchy", patchy))
        @testset "$name, $timestepper" begin
            grid, model, Jʷ = freshwater_model(; flux = StarVolumeFlux(), timestepper)
            set_flow!(model)
            set!(model, S = 35)
            set_freshwater!(grid, Jʷ, flux)

            volume₀ = volume_and_content(grid, model)
            salt₀ = tracer_content(grid, model.tracers.S)
            rate = sum(getregion(Jʷ, r)[i, j, 1] * Azᶜᶜᶜ(i, j, Nz, getregion(grid, r)) for r in 1:6, i in 1:N, j in 1:N)
            area = sum(abs(getregion(Jʷ, r)[i, j, 1]) * Azᶜᶜᶜ(i, j, Nz, getregion(grid, r)) for r in 1:6, i in 1:N, j in 1:N)

            for n in 1:20
                time_step!(model, 600)
            end

            @test abs(volume_and_content(grid, model) - volume₀ - 20 * 600 * rate) < 1e-9 * 20 * 600 * area
            # QuasiAdamsBashforth2 does not keep a constant tracer on a z★ grid, with the stock fluxes either
            timestepper == :SplitRungeKutta3 && @test tracer_departure(grid, model) < 1e-12
            @test tracer_content(grid, model.tracers.S) ≈ salt₀ rtol=1e-12
        end
    end

    # A uniform flux over a fluid at rest drives no horizontal flow, so the star and stock fluxes give the same state
    @testset "uniform at rest, as stock" begin
        states = map((StarVolumeFlux(), nothing)) do flux
            grid, model, Jʷ = freshwater_model(; flux)
            set!(model, c = 1, S = 35)
            set_freshwater!(grid, Jʷ, uniform)
            for n in 1:20
                time_step!(model, 600)
            end
            model
        end

        star, stock = states
        @test largest_difference(star.free_surface.displacement, stock.free_surface.displacement) < 1e-12
        @test largest_difference(star.tracers.S, stock.tracers.S) < 1e-11
        # diluted
        @test all(getregion(star.tracers.S, r)[i, j, Nz] < 35 - 1e-6 for r in 1:6, i in 1:N, j in 1:N if wet(i, j, Nz, getregion(star.grid, r)))
    end
end
