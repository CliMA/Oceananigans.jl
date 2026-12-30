include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.StokesDrifts: compute_stokes_drift!

const aˢ = 0.05
const hˢ = 8.0

stokes_shear(z, t) = aˢ / hˢ * exp(z / hˢ)
constant_stokes_acceleration(z, t) = 1e-6

@testset "HydrostaticFreeSurfaceModel with Stokes drift" begin
    for arch in archs
        @info "  Testing HydrostaticFreeSurfaceModel with Stokes drift [$(typeof(arch))]..."

        @testset "Default is no Stokes drift [$(typeof(arch))]" begin
            grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
            model = HydrostaticFreeSurfaceModel(grid)
            @test isnothing(model.stokes_drift)
        end

        # With uniform u = U and uˢ = aˢ exp(z / hˢ), the vertical vortex force is -U ∂z uˢ, so
        # ∂z p = -U ∂z uˢ and p(z) = U (uˢ(0) - uˢ(z)) with p(0) = 0.
        @testset "Stokes drift in the hydrostatic pressure [$(typeof(arch))]" begin
            Nz = 64
            grid = RectilinearGrid(arch, size=(4, 4, Nz), x=(0, 1), y=(0, 1), z=(-64, 0))
            stokes_drift = UniformStokesDrift(∂z_uˢ=stokes_shear)
            model = HydrostaticFreeSurfaceModel(grid; stokes_drift)
            @test model.stokes_drift isa UniformStokesDrift

            U = 0.1
            set!(model, u=U)

            z = znodes(grid, Center())
            p_exact = @. U * aˢ * (1 - exp(z / hˢ))
            p = Array(interior(model.pressure.pHY′, 1, 1, :))
            @test maximum(abs, p .- p_exact) < 5e-3 * U * aˢ

            no_waves = HydrostaticFreeSurfaceModel(grid)
            set!(no_waves, u=U)
            @test all(Array(interior(no_waves.pressure.pHY′)) .== 0)
        end

        @testset "∂t uˢ accelerates the Lagrangian-mean velocity [$(typeof(arch))]" begin
            grid = RectilinearGrid(arch, size=4, z=(-4, 0), topology=(Flat, Flat, Bounded))
            stokes_drift = UniformStokesDrift(∂t_uˢ=constant_stokes_acceleration)
            model = HydrostaticFreeSurfaceModel(grid; stokes_drift, timestepper=:QuasiAdamsBashforth2)

            Δt = 10
            for _ in 1:10
                time_step!(model, Δt)
            end

            @test all(Array(interior(model.velocities.u)) .≈ 1e-6 * 100)
        end

        @testset "FieldStokesDrift time steps [$(typeof(arch))]" begin
            grid = RectilinearGrid(arch, size=(8, 8, 8), extent=(100, 100, 32))
            stokes_drift = FieldStokesDrift(grid)
            set!(stokes_drift.uˢ, (x, y, z) -> aˢ * exp(z / hˢ) * (1 + sin(2π * x / 100)))
            model = HydrostaticFreeSurfaceModel(grid; stokes_drift, coriolis=FPlane(f=1e-4),
                                                buoyancy=BuoyancyTracer(), tracers=:b)
            set!(model, u=0.01, b=(x, y, z) -> 1e-5 * z)
            @test any(Array(interior(stokes_drift.wˢ)) .!= 0)

            for _ in 1:3
                time_step!(model, 10)
            end

            @test all(isfinite, Array(interior(model.velocities.u)))
            @test all(isfinite, Array(interior(model.pressure.pHY′)))
        end
    end
end
