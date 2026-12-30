include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: CATKEv2MixingLength

function catke_column(arch, mixing_length; Nt = 10, Jᵇ = 1e-8)
    grid = RectilinearGrid(arch, size=16, z=(-64, 0), topology=(Flat, Flat, Bounded))
    closure = CATKEVerticalDiffusivity(; mixing_length)
    b_bcs = FieldBoundaryConditions(top=FluxBoundaryCondition(Jᵇ))
    u_bcs = FieldBoundaryConditions(top=FluxBoundaryCondition(-1e-4))
    model = HydrostaticFreeSurfaceModel(grid; closure, tracers=:b, buoyancy=BuoyancyTracer(),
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

@testset "CATKEv2MixingLength" begin
    for arch in archs, Jᵇ in (1e-8, -1e-8)
        model = catke_column(arch, CATKEv2MixingLength(); Jᵇ)
        @test finite_column(model)
        @test maximum(Array(interior(model.closure_fields.κc))) > 0

        bounded = catke_column(arch, CATKEv2MixingLength(Cᵉc=0.5, Cᶜᵃᵖ=2.0); Jᵇ)
        @test finite_column(bounded)
    end

    closure = CATKEVerticalDiffusivity(mixing_length=CATKEv2MixingLength())
    @test closure.mixing_length isa CATKEv2MixingLength{Float64}
    @test Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities.convert_eltype(Float32, closure.mixing_length) isa CATKEv2MixingLength{Float32}
    @test occursin("CATKEv2MixingLength", sprint(show, closure))
end
