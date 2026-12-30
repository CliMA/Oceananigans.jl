include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: WaveDependentMixingLength

const aˢ = 0.1
const hˢ = 8.0
stokes_shear(z, t) = aˢ / hˢ * exp(z / hˢ)

function catke_column(arch, mixing_length; Nt = 10, Jᵇ = 1e-8, stokes_drift = nothing)
    grid = RectilinearGrid(arch, size=16, z=(-64, 0), topology=(Flat, Flat, Bounded))
    closure = CATKEVerticalDiffusivity(; mixing_length)
    b_bcs = FieldBoundaryConditions(top=FluxBoundaryCondition(Jᵇ))
    u_bcs = FieldBoundaryConditions(top=FluxBoundaryCondition(-1e-4))
    model = HydrostaticFreeSurfaceModel(grid; closure, stokes_drift, tracers=:b, buoyancy=BuoyancyTracer(),
                                        coriolis=FPlane(f=1e-4), boundary_conditions=(; b=b_bcs, u=u_bcs))
    set!(model, b = z -> 1e-5 * z, e = 1e-6)

    for _ in 1:Nt
        time_step!(model, 60)
    end

    return model
end

finite_column(model) = all(isfinite, Array(interior(model.tracers.e))) &&
                       all(isfinite, Array(interior(model.tracers.b))) &&
                       all(isfinite, Array(interior(model.velocities.u)))

@testset "WaveDependentMixingLength" begin
    for arch in archs, Jᵇ in (1e-8, -1e-8)
        model = catke_column(arch, WaveDependentMixingLength(); Jᵇ)
        @test finite_column(model)
        @test maximum(Array(interior(model.closure_fields.κc))) > 0

        bounded = catke_column(arch, WaveDependentMixingLength(Cᵉc=0.5, Cᶜᵃᵖ=2.0); Jᵇ)
        @test finite_column(bounded)

        # Without a Stokes drift the wave coefficients change nothing
        wavy = WaveDependentMixingLength(Cᴸu=1.0, Cᴸc=1.0, CᴸD=1.0)
        no_waves = catke_column(arch, wavy; Jᵇ)
        @test Array(interior(no_waves.closure_fields.κc)) ≈ Array(interior(model.closure_fields.κc))
        @test all(Array(interior(no_waves.closure_fields.langmuir_parameter)) .== 0)

        # With a Stokes drift uˢ = a exp(z / h), χ = uˢ(-zˢ) / u★, and waves mix more
        waves = catke_column(arch, wavy; Jᵇ, stokes_drift=UniformStokesDrift(∂z_uˢ=stokes_shear))
        χ = Array(interior(waves.closure_fields.langmuir_parameter))[1, 1, 1]
        χ_exact = aˢ * (exp(-4 / hˢ) - exp(-64 / hˢ)) / sqrt(1e-4)
        @test χ ≈ χ_exact rtol=5e-2
        @test sum(Array(interior(waves.closure_fields.κc))) > sum(Array(interior(no_waves.closure_fields.κc)))
    end

    closure = CATKEVerticalDiffusivity(mixing_length=WaveDependentMixingLength())
    @test closure.mixing_length isa WaveDependentMixingLength{Float64}
    @test Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities.convert_eltype(Float32, closure.mixing_length) isa WaveDependentMixingLength{Float32}
    @test occursin("WaveDependentMixingLength", sprint(show, closure))
end
