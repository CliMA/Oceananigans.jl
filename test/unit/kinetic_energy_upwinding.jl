using Test
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Advection: EnergyConserving, KineticEnergyUpwinding, materialize_advection, bernoulli_head_U, bernoulli_head_V
using Oceananigans.Operators: ζ₃ᶠᶠᶜ, Azᶜᶜᶜ

const archs = [CPU()]

cell_scheme(FT = Float64; kw...) = WENOVectorInvariant(FT; upwinding = KineticEnergyUpwinding(), kw...)

@testset "KineticEnergyUpwinding" begin
    @testset "Construction" begin
        @test cell_scheme().upwinding isa KineticEnergyUpwinding
        @test VectorInvariant(vorticity_scheme = WENO(), upwinding = KineticEnergyUpwinding()).upwinding isa KineticEnergyUpwinding
        @test_throws ArgumentError VectorInvariant(upwinding = KineticEnergyUpwinding())
    end

    @testset "The kinetic energy gradient [$(typeof(arch)), $order]" for arch in archs, order in (5, 9)
        # on a smooth flow it converges to that of (u² + v²) / 2, and it has no curl
        error(N) = begin
            grid = RectilinearGrid(arch; size = (N, N, 1), extent = (2π, 2π, 1), halo = (6, 6, 3), topology = (Periodic, Periodic, Bounded))
            scheme = materialize_advection(cell_scheme(vorticity_order = order), grid)
            u, v = XFaceField(grid), YFaceField(grid)
            set!(u, (x, y, z) -> 2 + sin(x) * cos(y))
            set!(v, (x, y, z) -> -1 + cos(x + y))
            fill_halo_regions!((u, v))
            G = Field(KernelFunctionOperation{Face, Center, Center}(bernoulli_head_U, grid, scheme, u, v))
            H = Field(KernelFunctionOperation{Center, Face, Center}(bernoulli_head_V, grid, scheme, u, v))
            compute!(G); compute!(H)
            fill_halo_regions!((G, H))
            exact = XFaceField(grid)
            set!(exact, (x, y, z) -> (2 + sin(x) * cos(y)) * cos(x) * cos(y) - (-1 + cos(x + y)) * sin(x + y))
            curl = Field(KernelFunctionOperation{Face, Face, Center}(ζ₃ᶠᶠᶜ, grid, G, H))
            compute!(curl)
            @test maximum(abs, curl) < 1e-10
            return maximum(abs, Array(interior(G)) .- Array(interior(exact)))
        end
        @test error(64) < 2e-3
        @test error(32) / error(64) > 3.5        # differences between cells are second order
    end

    @testset "Hydrostatic models [$(typeof(arch)), $vertical]" for arch in archs, vertical in (:upwind, :energy_conserving)
        rectilinear = RectilinearGrid(arch; size = (16, 16, 4), extent = (1, 1, 1), halo = (6, 6, 5), topology = (Periodic, Periodic, Bounded))
        latitude_longitude = LatitudeLongitudeGrid(arch; size = (24, 16, 4), longitude = (0, 360), latitude = (-60, 60), z = (-1, 0), radius = 1, halo = (6, 6, 5))
        moving = LatitudeLongitudeGrid(arch; size = (24, 16, 4), longitude = (0, 360), latitude = (-60, 60), z = MutableVerticalDiscretization((-1, 0)), radius = 1, halo = (6, 6, 5))
        momentum_advection = vertical == :upwind ? cell_scheme() :
                             VectorInvariant(vorticity_scheme = WENO(), vertical_advection_scheme = EnergyConserving(), upwinding = KineticEnergyUpwinding())

        for grid in (rectilinear, latitude_longitude, moving)
            model = HydrostaticFreeSurfaceModel(grid; momentum_advection, tracer_advection = WENO(), tracers = :c, buoyancy = nothing,
                                                free_surface = SplitExplicitFreeSurface(grid; substeps = 10, gravitational_acceleration = 1))
            set!(model, u = (x, y, z) -> 0.1 * cosd(3y) * (1 + z), v = (x, y, z) -> 0.05 * sind(x) * cosd(1.5y), c = 1)
            area = Array(interior(compute!(Field(KernelFunctionOperation{Center, Center, Nothing}((i, j, k, grid) -> Azᶜᶜᶜ(i, j, 1, grid), grid)))))
            η = model.free_surface.displacement
            volume() = sum(area .* Array(interior(η)))
            V₀ = volume()
            for _ in 1:50
                time_step!(model, 1e-3)
            end
            @test all(isfinite, Array(interior(model.velocities.u)))
            @test 0 < maximum(abs, model.velocities.u) < 0.2
            @test maximum(abs, η) > 1e-8
            @test abs(volume() - V₀) < 1e-12 * sum(area)
            @test maximum(abs, Array(interior(model.tracers.c)) .- 1) < 1e-12
        end
    end
end
