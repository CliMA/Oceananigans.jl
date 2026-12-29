using Test
using Oceananigans.MultiRegion: CubedSphereVectorInvariant, CellPairing, KitePairing, LinearExactFit, FaceMeanSquare
using Oceananigans
using Oceananigans.Units

function run_twenty_steps(FT, base; planetary_vorticity = nothing, kwargs...)
    grid = ConformalCubedSphereGrid(CPU(), FT; panel_size = (24, 24, 4), z = (-1000, 0), radius = 6.371e6,
                                    horizontal_direction_halo = 6)
    momentum_advection = CubedSphereVectorInvariant(base; planetary_vorticity, kwargs...)
    model = HydrostaticFreeSurfaceModel(grid; momentum_advection,
                                        free_surface = SplitExplicitFreeSurface(grid; substeps = 30),
                                        coriolis = isnothing(planetary_vorticity) ? HydrostaticSphericalCoriolis(FT) : nothing,
                                        buoyancy = BuoyancyTracer(), tracers = :b,
                                        tracer_advection = WENO(order = 5))
    set!(model, u = (λ, φ, z) -> 20 * cosd(φ) * (1 + 0.1 * sind(3λ) * cosd(φ)), b = (λ, φ, z) -> 1e-5 * z)
    for n in 1:20
        time_step!(model, 10minutes)
    end
    return maximum(abs, model.velocities.u)
end

# This checks that each configuration runs; it says nothing about long-term stability.
@testset "HydrostaticFreeSurfaceModel with CubedSphereVectorInvariant" begin
    for FT in (Float64, Float32), vector_invariant in (:centred, :weno)
        Oceananigans.defaults.FloatType = FT
        base = vector_invariant == :centred ? VectorInvariant() : WENOVectorInvariant()
        umax = run_twenty_steps(FT, base)
        @info "20 steps" FT vector_invariant umax
        @test isfinite(umax) && umax < 60
    end
    Oceananigans.defaults.FloatType = Float64

    @testset "Coriolis inside q" begin
        umax = run_twenty_steps(Float64, WENOVectorInvariant(); vortex_weights = CellPairing(),
                                planetary_vorticity = HydrostaticSphericalCoriolis())
        @info "20 steps, f in q" umax
        @test isfinite(umax) && umax < 60
    end

    @testset "Swapped weights" begin
        umax = run_twenty_steps(Float64, WENOVectorInvariant(); vortex_weights = KitePairing(),
                                kinetic_weights = FaceMeanSquare())
        @info "20 steps, kite pairing and face-mean K" umax
        @test isfinite(umax) && umax < 60
    end
end
