include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities:
    SimpleStabilityFunctions, FullStabilityFunctions, StabilityFunction, SigmoidStabilityFunction,
    StabilityDependentDissipationEquations, TKEDissipationEquations, evaluate_stability_function

function tke_dissipation_column(arch, closure; Nt = 10)
    grid = RectilinearGrid(arch, size=16, z=(-64, 0), topology=(Flat, Flat, Bounded))
    b_bcs = FieldBoundaryConditions(top=FluxBoundaryCondition(1e-8))
    u_bcs = FieldBoundaryConditions(top=FluxBoundaryCondition(-1e-4))
    model = HydrostaticFreeSurfaceModel(grid; closure, tracers=:b, buoyancy=BuoyancyTracer(),
                                        coriolis=FPlane(f=1e-4), boundary_conditions=(; b=b_bcs, u=u_bcs),
                                        timestepper=:QuasiAdamsBashforth2)
    set!(model, b = z -> 1e-5 * z, e = 1e-6, ϵ = 1e-9)

    for _ in 1:Nt
        time_step!(model, 60)
    end

    return model
end

same_column(m₁, m₂) = all(Array(interior(m₁.tracers[n])) ≈ Array(interior(m₂.tracers[n])) for n in (:b, :e, :ϵ)) &&
                      Array(interior(m₁.velocities.u)) ≈ Array(interior(m₂.velocities.u))

@testset "k-ε stability functions and stability-dependent dissipation equations" begin
    @testset "SigmoidStabilityFunction" begin
        s = SigmoidStabilityFunction(C⁰=0.7, C¹=0.16, αˢ=1.0)
        @test evaluate_stability_function(s, 0.0, 0.0, false) ≈ 0.7
        @test evaluate_stability_function(s, -1e8, 0.0, false) ≈ 0.54 rtol=1e-6
        @test evaluate_stability_function(s,  1e8, 0.0, false) ≈ 0.86 rtol=1e-6

        # Crosses zero where σ(α_N / αˢ) = -C⁰ / C¹
        z = SigmoidStabilityFunction(C⁰=0.2, C¹=-0.8, αˢ=2.0)
        x = 0.25 / sqrt(1 - 0.25^2)
        @test evaluate_stability_function(z, 2x, 0.0, false) ≈ 0 atol=1e-12
        @test evaluate_stability_function(z, -10.0, 0.0, false) > 0
        @test evaluate_stability_function(z,  10.0, 0.0, false) < 0
    end

    for arch in archs
        @testset "Defaults reproduce the simpler forms [$(typeof(arch))]" begin
            simple = TKEDissipationVerticalDiffusivity(stability_functions=SimpleStabilityFunctions())
            full = TKEDissipationVerticalDiffusivity(stability_functions=FullStabilityFunctions())
            @test same_column(tke_dissipation_column(arch, simple), tke_dissipation_column(arch, full))

            constant = TKEDissipationVerticalDiffusivity(stability_functions=FullStabilityFunctions(),
                                                         tke_dissipation_equations=TKEDissipationEquations())
            dependent = TKEDissipationVerticalDiffusivity(stability_functions=FullStabilityFunctions(),
                                                          tke_dissipation_equations=StabilityDependentDissipationEquations())
            @test same_column(tke_dissipation_column(arch, constant), tke_dissipation_column(arch, dependent))
        end

        @testset "Sigmoid buoyancy coefficient [$(typeof(arch))]" begin
            Cᵇϵ = SigmoidStabilityFunction(C⁰=0.7, C¹=0.16, αˢ=1.0)
            equations = StabilityDependentDissipationEquations(; Cᵇϵ, Cᵋϵ=StabilityFunction(C⁰=1.92, C⁻=0.2),
                                                               square_root_denominator=true)
            closure = TKEDissipationVerticalDiffusivity(stability_functions=FullStabilityFunctions(square_root_denominator=true),
                                                        tke_dissipation_equations=equations)
            model = tke_dissipation_column(arch, closure)
            @test all(isfinite, Array(interior(model.tracers.e)))
            @test all(isfinite, Array(interior(model.tracers.ϵ)))
            @test occursin("SigmoidStabilityFunction", sprint(show, closure))
        end
    end
end
