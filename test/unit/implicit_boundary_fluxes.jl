include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans
using Oceananigans: PrescribedVelocityFields
using Oceananigans.Architectures: on_architecture
using Oceananigans.BoundaryConditions: needs_implicit_solver
using Oceananigans.TurbulenceClosures: VerticallyImplicitTimeDiscretization, CATKEVerticalDiffusivity,
    immersed_bottom_facet, immersed_top_facet
using Oceananigans.Grids: Center, Face

#####
##### A single column relaxed by a surface drag flux J = λ (cᵦ − c★), with β = λ Δt / Δz. An explicit
##### flux is unstable for β > 2; the implicit treatment is unconditionally stable.
#####

# Explicit form: the whole affine flux is evaluated explicitly.
@inline drag_flux(i, j, grid, clock, fields, p) = @inbounds p.λ * (fields.c[i, j, grid.Nz] - p.c★)

# Implicit-explicit split: explicit part Fₑ = −λ c★, coefficient λ.
@inline drag_explicit_part(i, j, grid, clock, fields, p) = -p.λ * p.c★
@inline drag_coefficient(i, j, grid, clock, fields, p)   =  p.λ

# Continuous form of the same split, exercising the regularization of both parts.
@inline continuous_drag_explicit_part(x, y, t, p) = -p.λ * p.c★
@inline continuous_drag_coefficient(x, y, t, p)   =  p.λ

function drag_bc(implicit, λ, c★; continuous=false)
    if implicit && continuous
        return FluxBoundaryCondition(continuous_drag_explicit_part; time_discretization=IMEXTimeDiscretization(continuous_drag_coefficient), parameters=(; λ, c★))
    elseif implicit
        return FluxBoundaryCondition(drag_explicit_part; time_discretization=IMEXTimeDiscretization(drag_coefficient), discrete_form=true, parameters=(; λ, c★))
    else
        return FluxBoundaryCondition(drag_flux; discrete_form=true, parameters=(; λ, c★))
    end
end

# `closure = :auto` builds a zero-diffusivity vertically-implicit closure for the implicit BC, none otherwise.
function relaxed_column(arch, Δt, nsteps; implicit, closure=:auto, continuous=false, λ=0.05, c★=1.0, c₀=0.0)
    grid = RectilinearGrid(arch; size=(1, 1, 4), extent=(1, 1, 4), topology=(Periodic, Periodic, Bounded))
    top = drag_bc(implicit, λ, c★; continuous)

    actual_closure = closure !== :auto ? closure :
                     implicit ? VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), κ=0) : nothing

    model = HydrostaticFreeSurfaceModel(grid; tracers=:c, buoyancy=nothing, closure=actual_closure,
                                        velocities=PrescribedVelocityFields(),
                                        boundary_conditions=(; c=FieldBoundaryConditions(top=top)))
    set!(model, c=c₀)
    for _ in 1:nsteps
        time_step!(model, Δt)
    end

    cprofile = Array(interior(model.tracers.c))[1, 1, :]
    return (cmax = maximum(abs, filter(isfinite, cprofile); init=0.0), csurf = cprofile[end])
end

@inline mom_drag_u(i, j, grid, clock, fields, p) = @inbounds p.λ * fields.u[i, j, grid.Nz]
@inline mom_drag_v(i, j, grid, clock, fields, p) = @inbounds p.λ * fields.v[i, j, grid.Nz]

# The TKE surface flux (∝ u★³) is a derived boundary condition that inherits stability from the momentum BC.
function catke_drag_column(arch, Δt, nsteps; implicit, λ=0.05, u₀=1.0)
    grid = RectilinearGrid(arch; size=4, z=(-4, 0), topology=(Flat, Flat, Bounded))
    if implicit   # drag toward 0: explicit part 0, coefficient λ (β = λ Δt / Δz = 5 at Δt = 100)
        u_top = IMEXFluxBoundaryCondition(0.0, λ)
        v_top = IMEXFluxBoundaryCondition(0.0, λ)
    else
        u_top = FluxBoundaryCondition(mom_drag_u; discrete_form=true, parameters=(; λ))
        v_top = FluxBoundaryCondition(mom_drag_v; discrete_form=true, parameters=(; λ))
    end
    model = HydrostaticFreeSurfaceModel(grid; closure=CATKEVerticalDiffusivity(), timestepper=:QuasiAdamsBashforth2,
        buoyancy=BuoyancyTracer(), tracers=(:b,), coriolis=nothing, momentum_advection=nothing,
        boundary_conditions=(u=FieldBoundaryConditions(top=u_top), v=FieldBoundaryConditions(top=v_top)))
    set!(model, u=u₀, v=u₀)
    for _ in 1:nsteps
        time_step!(model, Δt)
    end
    fa(x) = maximum(abs, filter(isfinite, Array(interior(x))); init=0.0)
    return (umax=fa(model.velocities.u), vmax=fa(model.velocities.v), emax=fa(model.tracers.e))
end

# A field carrying both an AIVA advection scheme and an implicit-explicit flux BC: the diagonal sums both.
function aiva_drag_column(arch, Δt, nsteps; implicit, λ=0.05, c★=1.0, c₀=0.0)
    grid = RectilinearGrid(arch; size=4, z=(-4, 0), topology=(Flat, Flat, Bounded), halo=3)
    advection = WENO(time_discretization=AdaptiveVerticallyImplicitDiscretization(cfl=0.5))
    top = drag_bc(implicit, λ, c★)
    closure = implicit ? VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), κ=0) : nothing
    model = HydrostaticFreeSurfaceModel(grid; tracers=:c, buoyancy=nothing, closure,
        momentum_advection=nothing, tracer_advection=advection, velocities=PrescribedVelocityFields(),
        boundary_conditions=(; c=FieldBoundaryConditions(top=top)))
    set!(model, c=c₀)
    for _ in 1:nsteps
        time_step!(model, Δt)
    end
    cprofile = Array(interior(model.tracers.c))[1, 1, :]
    return (cmax = maximum(abs, filter(isfinite, cprofile); init=0.0), csurf = cprofile[end])
end

@inline immersed_u_drag(i, j, k, grid, clock, fields, μ) = @inbounds - μ * fields.u[i, j, k]
@inline immersed_u_drag_coefficient(i, j, k, grid, clock, fields, μ) = - μ

# Uniform `u` over a stepped bottom, so most bottom `u` points have rock below only one of their two tracer cells.
function stepped_bottom_drag(arch, Δt; implicit, μ=0.1)
    underlying_grid = RectilinearGrid(arch; size=(6, 4, 4), halo=(3, 3, 3), x=(0, 6), y=(0, 4), z=(-4, 0), topology=(Periodic, Periodic, Bounded))
    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(repeat([-4, -4, -3, -2, -2, -3], 1, 4)))
    drag = implicit ? IMEXFluxBoundaryCondition(0, immersed_u_drag_coefficient; discrete_form=true, parameters=μ) :
                      FluxBoundaryCondition(immersed_u_drag; discrete_form=true, parameters=μ)
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), ν=0)
    model = HydrostaticFreeSurfaceModel(grid; closure, buoyancy=nothing, tracers=(), momentum_advection=nothing,
        boundary_conditions=(; u=FieldBoundaryConditions(immersed=ImmersedBoundaryCondition(bottom=drag))))
    set!(model, u=1)
    time_step!(model, Δt)
    return Array(interior(model.velocities.u))
end

# Uniform `u` in a one-cell film between an immersed bottom and an immersed top, both of which drag the film.
function thin_film_drag(arch, Boundary, top_height, timestepper, vertical_coordinate; implicit, μ, Δt)
    z = MutableVerticalDiscretization(collect(-5.0:0.0))
    underlying_grid = RectilinearGrid(arch; size=(4, 4, 5), x=(0, 4), y=(0, 4), z, topology=(Periodic, Periodic, Bounded))
    grid = ImmersedBoundaryGrid(underlying_grid, Boundary(; bottom_height=-3, top_height))
    drag = implicit ? IMEXFluxBoundaryCondition(0, immersed_u_drag_coefficient; discrete_form=true, parameters=μ) :
                      FluxBoundaryCondition(immersed_u_drag; discrete_form=true, parameters=μ)
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), ν=0)
    model = HydrostaticFreeSurfaceModel(grid; closure, buoyancy=nothing, tracers=(), momentum_advection=nothing,
                                        free_surface=SplitExplicitFreeSurface(grid; substeps=8), timestepper, vertical_coordinate,
                                        boundary_conditions=(; u=FieldBoundaryConditions(immersed=ImmersedBoundaryCondition(top=drag, bottom=drag))))
    set!(model, u=1)
    time_step!(model, Δt)
    return Array(interior(model.velocities.u))[:, :, 3]
end

# A single column whose two topmost cells are solid, so the fluid meets an immersed ceiling.
function ceiling_column(arch)
    underlying_grid = RectilinearGrid(arch; size=6, z=(0, 6), topology=(Flat, Flat, Bounded))
    return ImmersedBoundaryGrid(underlying_grid, GridFittedBoundary(z -> z > 4))
end

@testset "Implicit-explicit flux boundary conditions" begin
    for arch in archs
        @testset "Tracer drag [$(typeof(arch))]" begin
            λ, c★ = 0.05, 1.0   # Δz = 1 ⇒ β = λ Δt / Δz: β = 5 at Δt = 100, β = 0.5 at Δt = 10

            explicit_unstable = relaxed_column(arch, 100.0, 8; implicit=false)
            implicit_highΔt   = relaxed_column(arch, 100.0, 8; implicit=true)
            explicit_lowΔt    = relaxed_column(arch, 10.0, 80; implicit=false)

            @test explicit_unstable.cmax > 1e3                 # explicit β = 5 blows up
            @test isfinite(implicit_highΔt.cmax)               # implicit β = 5 stays finite
            @test implicit_highΔt.cmax ≤ 1.01                  # ... and bounded by the relaxation target

            # The high-Δt implicit solution matches the well-resolved low-Δt explicit reference.
            @test isapprox(implicit_highΔt.csurf, explicit_lowΔt.csurf; atol=1e-3)
            @test isapprox(implicit_highΔt.csurf, c★;                   atol=1e-3)

            # Consistency: in the well-resolved regime (β = 0.5) implicit and explicit agree.
            implicit_lowΔt = relaxed_column(arch, 10.0, 80; implicit=true)
            @test implicit_lowΔt.csurf ≈ explicit_lowΔt.csurf

            # The implicit BC forces the vertical solver to exist even with no implicit closure.
            implicit_no_closure = relaxed_column(arch, 100.0, 8; implicit=true, closure=nothing)
            @test isfinite(implicit_no_closure.cmax)
            @test isapprox(implicit_no_closure.csurf, c★; atol=1e-3)

            # Both parts of a continuous-form implicit-explicit flux are regularized.
            implicit_continuous = relaxed_column(arch, 100.0, 8; implicit=true, continuous=true)
            @test implicit_continuous.csurf ≈ implicit_highΔt.csurf

            # An implicit-explicit flux BC is only valid on vertical boundaries.
            @test_throws ErrorException HydrostaticFreeSurfaceModel(
                RectilinearGrid(arch; size=(1, 1, 4), extent=(1, 1, 4), topology=(Bounded, Periodic, Bounded));
                tracers=:c, buoyancy=nothing, velocities=PrescribedVelocityFields(),
                boundary_conditions=(; c=FieldBoundaryConditions(east=drag_bc(true, λ, c★))))
        end

        @testset "Patankar split of a generic flux [$(typeof(arch))]" begin
            grid = RectilinearGrid(arch; size=4, z=(-4, 0), topology=(Flat, Flat, Bounded))
            λ, Δt = 0.05, 100.0   # Δz = 1 ⇒ β = λ Δt / Δz = 5

            function momentum_column(top; nsteps=1, u₀=1.0)
                model = HydrostaticFreeSurfaceModel(grid; closure=nothing, momentum_advection=nothing, tracers=(),
                                                    buoyancy=nothing, coriolis=nothing,
                                                    boundary_conditions=(; u=FieldBoundaryConditions(; top)))
                set!(model, u=u₀)
                for _ in 1:nsteps
                    time_step!(model, Δt)
                end
                return Array(interior(model.velocities.u))[1, 1, :]
            end

            # A drag toward zero given as a plain flux function: the Patankar rule recovers λ = J / u exactly,
            # so the result matches the explicit split with the same coefficient.
            patankar = IMEXFluxBoundaryCondition(mom_drag_u; discrete_form=true, parameters=(; λ))
            split    = IMEXFluxBoundaryCondition(0.0, λ)
            @test momentum_column(patankar; nsteps=8) ≈ momentum_column(split; nsteps=8)
            @test momentum_column(patankar; nsteps=8)[end] < 1

            # An array holding the flux J = λ u₀: one implicit step gives u¹ = u₀ / (1 + β)
            u₀ = 1.0
            J = on_architecture(arch, fill(λ * u₀, 1, 1, 1))
            array_drag = IMEXFluxBoundaryCondition(J)
            u = momentum_column(array_drag; u₀)
            @test u[end] ≈ u₀ / (1 + λ * Δt)
            @test u[1] ≈ u₀

            # A source (a stress accelerating the flow) has no dissipative part and is integrated explicitly
            τ = 1e-3
            stress = IMEXFluxBoundaryCondition(on_architecture(arch, fill(-τ, 1, 1, 1)))
            u = momentum_column(stress; u₀)
            @test u[end] ≈ u₀ + Δt * τ
            @test needs_implicit_solver(stress)
        end

        @testset "CATKE momentum drag [$(typeof(arch))]" begin
            # The explosion in u/v propagates to e via u★³; the implicit drag keeps all bounded.
            explicit = catke_drag_column(arch, 100.0, 10; implicit=false)
            implicit = catke_drag_column(arch, 100.0, 10; implicit=true)

            @test explicit.umax > 1e3
            @test explicit.emax > 1e3
            @test isfinite(implicit.umax) && implicit.umax ≤ 1.01
            @test isfinite(implicit.emax)
            @test implicit.emax < 1       # TKE injection stays small once the stress is bounded
            @test implicit.emax > 0       # ... but nonzero: u★ correctly includes the implicit drag
        end

        @testset "AIVA advection + implicit flux BC [$(typeof(arch))]" begin
            c★ = 1.0   # AIVA tracer advection on both; vary only the surface drag BC (β = 5).
            explicit = aiva_drag_column(arch, 100.0, 8; implicit=false)
            implicit = aiva_drag_column(arch, 100.0, 8; implicit=true)

            @test explicit.cmax > 1e3                              # explicit BC blows up even with AIVA
            @test isfinite(implicit.cmax) && implicit.cmax ≤ 1.01  # implicit BC + AIVA stays bounded
            @test isapprox(implicit.csurf, c★; atol=1e-3)          # ... and relaxes to the target
        end

        @testset "Immersed bottom drag on a stepped bottom [$(typeof(arch))]" begin
            explicit = stepped_bottom_drag(arch, 1e-3; implicit=false)
            implicit = stepped_bottom_drag(arch, 1e-3; implicit=true)
            @test isapprox(implicit, explicit; atol=1e-7)  # μ Δt = 1e-4, so the schemes differ by O(1e-8)
        end

        @testset "Immersed top and bottom drag on a thin film [$(typeof(arch))]" begin
            # Film of thickness Δz in cell 3 with a drag on both facets: one backward Euler step gives 1 / (1 + 2 μ Δt / Δz)
            for (Boundary, top_height, Δz) in ((GridFittedVerticalBoundaries, -2.0, 1.0), (PartialCellVerticalBoundaries, -2.5, 0.5)),
                (timestepper, vertical_coordinate) in ((:QuasiAdamsBashforth2, ZCoordinate()), (:SplitRungeKutta3, ZStarCoordinate()))

                implicit = thin_film_drag(arch, Boundary, top_height, timestepper, vertical_coordinate; implicit=true, μ=1.0, Δt=10.0)
                @test all(u -> isapprox(u, 1 / (1 + 20 / Δz); rtol=1e-10), implicit)

                explicit = thin_film_drag(arch, Boundary, top_height, timestepper, vertical_coordinate; implicit=false, μ=1e-3, Δt=0.1)
                implicit = thin_film_drag(arch, Boundary, top_height, timestepper, vertical_coordinate; implicit=true,  μ=1e-3, Δt=0.1)
                @test isapprox(implicit, explicit; atol=1e-6)
            end
        end

        @testset "Immersed facets follow the vertical location [$(typeof(arch))]" begin
            grid = ceiling_column(arch)
            c, f = Center(), Face()

            # Cells 1-4 are fluid: the ceiling is face 5 for centers and center 5 for the w-face control volume.
            @test [immersed_top_facet(1, 1, k, grid, c, c, c) for k in 1:4] == [false, false, false, true]
            @test [immersed_top_facet(1, 1, k, grid, c, c, f) for k in 1:5] == [false, false, false, false, true]
            @test !any(immersed_bottom_facet(1, 1, k, grid, c, c, c) for k in 1:4)
            @test !any(immersed_bottom_facet(1, 1, k, grid, c, c, f) for k in 1:5)
        end

        @testset "Implicit-explicit flux on a z-face field [$(typeof(arch))]" begin
            grid = RectilinearGrid(arch; size=(1, 1, 4), extent=(1, 1, 4))
            @test_throws ArgumentError NonhydrostaticModel(grid;
                boundary_conditions=(; w=FieldBoundaryConditions(top=IMEXFluxBoundaryCondition(0.0, 0.1))))
        end
    end
end
