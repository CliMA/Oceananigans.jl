include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.ImmersedBoundaries: GridFittedVerticalBoundaries, PartialCellVerticalBoundaries, bottom_height_interior
using Oceananigans.Models.HydrostaticFreeSurfaceModels: porous_thickness

porous_domain_length = 12kilometers
porous_column(values) = (x, y, z...) -> values[floor(Int, 6x / porous_domain_length) + 1]

# The first column sits on a step of the bed, one cell thick and above every wet cell of the second column
step_bottom = porous_column((-2, -5, -5, -5, -5, -5))
step_top    = porous_column((-1, -3, -3, 0, 0, 0))
porous_reference_buoyancy(x, y, z) = 1e-4 * z

function porous_model(FT, arch, Boundary; porous, timestepper=:SplitRungeKutta3)
    z = MutableVerticalDiscretization(collect(-5:0))
    underlying_grid = RectilinearGrid(arch, FT; size=(6, 2, 5), x=(0, porous_domain_length), y=(0, 2kilometers), z,
                                      topology=(Bounded, Periodic, Bounded))
    grid = ImmersedBoundaryGrid(underlying_grid, Boundary(bottom_height=step_bottom, top_height=step_top))
    reference_tracers = (; b = porous_reference_buoyancy)
    forcing = porous ? (; η = PorousFlux(; reference_tracers)) : NamedTuple()

    model = HydrostaticFreeSurfaceModel(grid; free_surface=SplitExplicitFreeSurface(grid; substeps=8), tracers=(:b, :c, :d),
                                        buoyancy=BuoyancyTracer(), top_pressure=TopPressure(reference_tracers), forcing, timestepper,
                                        vertical_coordinate=ZStarCoordinate())

    set!(model, b=porous_reference_buoyancy, c=2, d=(x, y, z) -> 2 + z, η=porous_column((0.05, 0, 0, 0, 0, 0)))

    return model
end

porous_surface(model) = vec(Array(interior(model.free_surface.displacement)))
porous_thicknesses(model) = porous_surface(model) .+ vec(Array(bottom_height_interior(model.grid.immersed_boundary.top_height))) .-
                            vec(Array(bottom_height_interior(model.grid.immersed_boundary.bottom_height)))
porous_content(c) = Array(interior(compute!(Field(Integral(c)))))[1]
wet_values(model, c) = Array(interior(c))[Array(interior(compute!(Field(KernelFunctionOperation{Center, Center, Center}(Oceananigans.ImmersedBoundaries.immersed_cell, model.grid))))) .== 0]

function test_porous_thickness(FT)
    ε = FT(0.75)
    @test porous_thickness(zero(FT), ε) ≈ ε * (1 - 2 / FT(π))
    @test porous_thickness(ε, ε) == 0
    @test porous_thickness(2ε, ε) == 0
    @test porous_thickness(ε / 2, ε) < porous_thickness(ε / 4, ε)
    return nothing
end

function test_porous_flux_transport(FT, arch, Boundary)
    model = porous_model(FT, arch, Boundary; porous=true)
    Qˣ = Array(interior(model.forcing.η.transport.x))
    Qʸ = Array(interior(model.forcing.η.transport.y))

    # Only the face between the step and the deeper column is blocked, and it drains the raised step
    @test all(Qˣ[2, :, 1] .> 0)
    @test all(Qˣ[[1, 3, 4, 5, 6], :, 1] .== 0)
    @test all(Qʸ .== 0)

    return nothing
end

function test_porous_flux_unblocks_step(FT, arch, Boundary)
    Nsteps = 40

    for timestepper in (:SplitRungeKutta3, :QuasiAdamsBashforth2)
        blocked = porous_model(FT, arch, Boundary; porous=false, timestepper)
        porous  = porous_model(FT, arch, Boundary; porous=true, timestepper)

        η₀ = porous_surface(porous)
        V = sum(porous_thicknesses(porous))
        C = porous_content(porous.tracers.d)
        budget_closed = true

        for n in 1:Nsteps
            time_step!(blocked, 2minutes)
            time_step!(porous, 2minutes)
            budget_closed &= isapprox(sum(porous_thicknesses(porous)), V; rtol=1000eps(FT)) &
                             isapprox(porous_content(porous.tracers.d), C; rtol=sqrt(eps(FT)))
        end

        step = 1:6:12
        @test porous_surface(blocked)[step] ≈ η₀[step]
        @test all(porous_surface(porous)[step] .< η₀[step])
        @test budget_closed
        @test all(isfinite, porous_surface(porous))
        # Only Runge-Kutta keeps a uniform tracer uniform with z★; AB2 is not conservative (as in conservation_explicit.jl)
        timestepper == :SplitRungeKutta3 && @test all(wet_values(porous, porous.tracers.c) .≈ 2)
    end

    return nothing
end

@testset "Porous flux" begin
    for FT in float_types
        @testset "porous thickness [$FT]" test_porous_thickness(FT)
    end

    for arch in archs, FT in float_types
        A = typeof(arch)
        for Boundary in (GridFittedVerticalBoundaries, PartialCellVerticalBoundaries)
            @testset "$Boundary porous transport [$FT, $A]" test_porous_flux_transport(FT, arch, Boundary)
            @testset "$Boundary porous flux unblocks a step [$FT, $A]" test_porous_flux_unblocks_step(FT, arch, Boundary)
        end
    end
end
