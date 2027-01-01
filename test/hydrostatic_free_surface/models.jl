include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Models.HydrostaticFreeSurfaceModels: VectorInvariant, PrescribedVelocityFields
using Oceananigans.Models.HydrostaticFreeSurfaceModels: ExplicitFreeSurface, ImplicitFreeSurface
using Oceananigans.Models.HydrostaticFreeSurfaceModels: SingleColumnGrid
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: ProgressiveSlowForcing, RungeKutta3Scheme
using Oceananigans.Models: reset!
using Oceananigans.Fields: immersed_boundary_condition
using Oceananigans.Advection: PartialVectorInvariant, EnergyConserving, EnstrophyConserving, FluxFormAdvection, CrossAndSelfUpwinding, EnergyConservingUpwinding
using Oceananigans.TurbulenceClosures
using Oceananigans.TurbulenceClosures: CATKEVerticalDiffusivity

function time_step_hydrostatic_model_works(grid;
                                           coriolis = nothing,
                                           free_surface = ExplicitFreeSurface(),
                                           momentum_advection = nothing,
                                           tracers = [:b],
                                           tracer_advection = nothing,
                                           closure = nothing,
                                           velocities = nothing)

    buoyancy = BuoyancyTracer()

    model = HydrostaticFreeSurfaceModel(grid; coriolis, tracers, velocities, buoyancy,
                                        momentum_advection, tracer_advection, free_surface, closure)

    simulation = Simulation(model; Δt=1.0, stop_iteration=1, verbose=false)

    run!(simulation)

    return model.clock.iteration == 1
end

function hydrostatic_free_surface_model_tracers_and_forcings_work(arch)
    grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(2π, 2π, 2π))
    model = HydrostaticFreeSurfaceModel(grid; tracers=(:T, :S, :c, :d))

    @test model.tracers.T isa Field
    @test model.tracers.S isa Field
    @test model.tracers.c isa Field
    @test model.tracers.d isa Field

    @test haskey(model.forcing, :u)
    @test haskey(model.forcing, :v)
    @test haskey(model.forcing, :η)
    @test haskey(model.forcing, :T)
    @test haskey(model.forcing, :S)
    @test haskey(model.forcing, :c)
    @test haskey(model.forcing, :d)

    simulation = Simulation(model; Δt=1.0, stop_iteration=1, verbose=false)
    run!(simulation)

    @test model.clock.iteration == 1

    return nothing
end

function time_step_hydrostatic_model_with_catke_works(arch, FT)
    grid = LatitudeLongitudeGrid(arch, FT,
                                 topology = (Bounded, Bounded, Bounded),
                                 size = (8, 8, 8),
                                 longitude = (0, 1),
                                 latitude = (0, 1),
                                 z = (-100, 0))

    model = HydrostaticFreeSurfaceModel(grid;
                                        buoyancy = BuoyancyTracer(),
                                        tracers = (:b,),
                                        closure = CATKEVerticalDiffusivity(eltype(grid)))

    simulation = Simulation(model; Δt=1.0, stop_iteration=1, verbose=false)

    run!(simulation)

    return model.clock.iteration == 1
end

topo_1d = (Flat, Flat, Bounded)

topos_2d = ((Periodic, Flat, Bounded),
            (Flat, Bounded,  Bounded),
            (Bounded, Flat,  Bounded))

topos_3d = ((Periodic, Periodic, Bounded),
            (Periodic, Bounded,  Bounded),
            (Bounded,  Bounded,  Bounded))

# Logged when an advection scheme is reduced to first order in the z-direction of grids with a single cell
reduced_z_advection_log = (:info, "Using the advection scheme UpwindBiased(order=1) in the z-direction because size(grid, 3) = 1")

@testset "Hydrostatic free surface Models" begin
    @testset "$topo_1d model construction" begin
        for arch in archs, FT in [Float64] #float_types
            grid = RectilinearGrid(arch, FT, topology=topo_1d, size=1, extent=1)
            model = HydrostaticFreeSurfaceModel(grid)
            @test model isa HydrostaticFreeSurfaceModel

            # SingleColumnGrid tests
            @test grid isa SingleColumnGrid
            @test isnothing(model.free_surface)
        end
    end

    @testset "reset! for $topo_1d models" begin
        for arch in archs, (closure, timestepper) in ((nothing, :SplitRungeKutta3),
                                                      (CATKEVerticalDiffusivity(), :SplitRungeKutta3),
                                                      (CATKEVerticalDiffusivity(), :QuasiAdamsBashforth2),
                                                      (TKEDissipationVerticalDiffusivity(), :QuasiAdamsBashforth2))
            grid = RectilinearGrid(arch, topology=topo_1d, size=4, extent=1)
            model = HydrostaticFreeSurfaceModel(grid; closure, timestepper, tracers=:b, buoyancy=BuoyancyTracer())
            set!(model, u=1, b=1)
            time_step!(model, 1)
            reset!(model)
            @test maximum(abs, model.velocities.u) == 0
            @test maximum(abs, model.tracers.b) == 0
            @test maximum(abs, model.timestepper.Gⁿ.b) == 0
            timestepper == :QuasiAdamsBashforth2 && @test maximum(abs, model.timestepper.G⁻.b) == 0

            if !isnothing(closure)
                u⁻, v⁻ = model.closure_fields.previous_velocities
                @test maximum(abs, u⁻) == 0
                @test maximum(abs, model.closure_fields.κu) == 0
            end
        end
    end

    for topo in topos_2d
        @testset "$topo model construction" begin
            for arch in archs, FT in float_types
                grid = RectilinearGrid(arch, FT, topology=topo, size=(1, 1), extent=(1, 2))
                model = HydrostaticFreeSurfaceModel(grid)
                @test model isa HydrostaticFreeSurfaceModel
            end
        end
    end

    for topo in topos_3d
        @testset "$topo model construction" begin
            for arch in archs, FT in float_types
                grid = RectilinearGrid(arch, FT, topology=topo, size=(1, 1, 1), extent=(1, 2, 3))
                model = HydrostaticFreeSurfaceModel(grid)
                @test model isa HydrostaticFreeSurfaceModel
            end
        end
    end

    for FreeSurface in (ExplicitFreeSurface, ImplicitFreeSurface, SplitExplicitFreeSurface, Nothing)
        @testset "$FreeSurface model construction" begin
            for arch in archs, FT in float_types
                grid = RectilinearGrid(arch, FT, size=(1, 1, 1), extent=(1, 2, 3))
                model = HydrostaticFreeSurfaceModel(grid; free_surface=FreeSurface())
                @test model isa HydrostaticFreeSurfaceModel
            end
        end
    end

    @testset "TKEDissipationVerticalDiffusivity requires QuasiAdamsBashforth2" begin
        grid = RectilinearGrid(topology=(Flat, Flat, Bounded), size=4, extent=1)
        closure = TKEDissipationVerticalDiffusivity()
        @test_throws "QuasiAdamsBashforth2" HydrostaticFreeSurfaceModel(grid; closure)
        @test HydrostaticFreeSurfaceModel(grid; closure, timestepper=:QuasiAdamsBashforth2) isa HydrostaticFreeSurfaceModel
    end

    @testset "Halo size check in model constructor" begin
        for topo in topos_3d
            grid = RectilinearGrid(topology=topo, size=(1, 1, 1), extent=(1, 2, 3), halo=(1, 1, 1))
            hcabd_closure = ScalarBiharmonicDiffusivity()

            @test_throws ArgumentError HydrostaticFreeSurfaceModel(grid; tracer_advection=Centered(order=4))
            @test_throws ArgumentError HydrostaticFreeSurfaceModel(grid; tracer_advection=UpwindBiased(order=3))
            @test_throws ArgumentError HydrostaticFreeSurfaceModel(grid; tracer_advection=UpwindBiased(order=5))
            @test_throws ArgumentError HydrostaticFreeSurfaceModel(grid; momentum_advection=UpwindBiased(order=5))
            @test_throws ArgumentError HydrostaticFreeSurfaceModel(grid; closure=hcabd_closure)

            # Big enough
            bigger_grid = RectilinearGrid(topology=topo, size=(3, 3, 1), extent=(1, 2, 3), halo=(3, 3, 3))

            model = HydrostaticFreeSurfaceModel(bigger_grid; closure=hcabd_closure)
            @test model isa HydrostaticFreeSurfaceModel

            model = @test_logs reduced_z_advection_log HydrostaticFreeSurfaceModel(bigger_grid; momentum_advection=UpwindBiased(order=5))
            @test model isa HydrostaticFreeSurfaceModel

            model = HydrostaticFreeSurfaceModel(bigger_grid; closure=hcabd_closure)
            @test model isa HydrostaticFreeSurfaceModel

            model = HydrostaticFreeSurfaceModel(bigger_grid; tracer_advection=UpwindBiased(order=5))
            @test model isa HydrostaticFreeSurfaceModel
        end
    end

    @testset "Setting HydrostaticFreeSurfaceModel fields" begin
        for arch in archs, FT in float_types
            N = (4, 4, 1)
            L = (2π, 3π, 5π)

            grid = RectilinearGrid(arch, FT, size=N, extent=L)
            model = HydrostaticFreeSurfaceModel(grid)

            x, y, z = nodes(model.grid, (Face(), Center(), Center()), reshape=true)

            u₀(x, y, z) = x * y^2
            u_answer = @. x * y^2

            η₀ = rand(size(grid)...)
            η_answer = deepcopy(η₀)

            set!(model, u=u₀, η=η₀)

            u, v, w = model.velocities
            η = model.free_surface.displacement

            @test all(Array(interior(u)) .≈ u_answer)
            @test all(Array(interior(η)) .≈ η_answer)
        end
    end

    for arch in archs

        for topo in topos_3d
            grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 1, 1), topology=topo)

            @testset "Time-stepping Rectilinear HydrostaticFreeSurfaceModels [$arch, $topo]" begin
                @test time_step_hydrostatic_model_works(grid)
            end
        end

        z_face_generator(; Nz=1, p=1, H=1) = k -> -H + (k / (Nz+1))^p # returns a generating function

        H = 7
        halo = (7, 7, 7)
        rectilinear_grid = RectilinearGrid(arch; size=(H, H, 1), extent=(1, 1, 1), halo)
        vertically_stretched_grid = RectilinearGrid(arch; size=(H, H, 1), x=(0, 1), y=(0, 1), z=z_face_generator(), halo=(H, H, H))

        precompute_metrics = true
        lat_lon_sector_grid = LatitudeLongitudeGrid(arch; size=(H, H, H), longitude=(0, 60), latitude=(15, 75), z=(-1, 0), precompute_metrics, halo)
        lat_lon_strip_grid  = LatitudeLongitudeGrid(arch; size=(H, H, H), longitude=(-180, 180), latitude=(15, 75), z=(-1, 0), precompute_metrics, halo)

        z = z_face_generator()
        lat_lon_sector_grid_stretched = LatitudeLongitudeGrid(arch; size=(H, H, H), longitude=(0, 60), latitude=(15, 75), z, precompute_metrics, halo)
        lat_lon_strip_grid_stretched  = LatitudeLongitudeGrid(arch; size=(H, H, H), longitude=(-180, 180), latitude=(15, 75), z, precompute_metrics, halo)

        grids = (rectilinear_grid, vertically_stretched_grid,
                 lat_lon_sector_grid, lat_lon_strip_grid,
                 lat_lon_sector_grid_stretched, lat_lon_strip_grid_stretched)

        free_surfaces = (ExplicitFreeSurface(), ImplicitFreeSurface())

        for grid in grids
            for free_surface in free_surfaces
                topo = topology(grid)
                grid_type = nameof(typeof(grid))
                free_surface_type = nameof(typeof(free_surface))
                test_label = "[$arch, $grid_type, $topo, $free_surface_type]"
                @testset "Time-stepping HydrostaticFreeSurfaceModels with various grids $test_label" begin
                    @test time_step_hydrostatic_model_works(grid; free_surface)
                end
            end
        end

        @testset "Time-stepping HydrostaticFreeSurfaceModels with y-Flat grid [$arch]" begin
            lat_lon_flat_grid = LatitudeLongitudeGrid(arch; size=(H, H), longitude=(-180, 180), z=(-1, 0), precompute_metrics,
                                                      halo=(7, 7), topology=(Periodic, Flat, Bounded))
            @test_broken time_step_hydrostatic_model_works(lat_lon_flat_grid)
            c = CenterField(lat_lon_flat_grid) # just test we can build a field
            @test c.boundary_conditions.north isa Nothing
            @test c.boundary_conditions.south isa Nothing
        end

        for topo in [topos_3d..., topos_2d...]
            size = Flat in topo ? (10, 10) : (10, 10, 10)
            halo = Flat in topo ? (7,  7)  : (7, 7, 7)
            x    = topo[1] == Flat ? nothing : (0, 1)
            y    = topo[2] == Flat ? nothing : (0, 1)

            grid = RectilinearGrid(arch; size, halo, x, y, z=(-1, 0), topology=topo)

            for advection in [WENOVectorInvariant(), VectorInvariant(), WENO()]
                @testset "Time-stepping HydrostaticFreeSurfaceModels with $advection [$arch, $topo]" begin
                    @test time_step_hydrostatic_model_works(grid; momentum_advection=advection)
                end
            end
        end

        for coriolis in (nothing, FPlane(f=1), BetaPlane(f₀=1, β=0.1))
            @testset "Time-stepping HydrostaticFreeSurfaceModels [$arch, $(typeof(coriolis))]" begin
                @test time_step_hydrostatic_model_works(rectilinear_grid, coriolis=coriolis)
            end
        end

        for coriolis in (nothing,
                         HydrostaticSphericalCoriolis(scheme=EnergyConserving()),
                         HydrostaticSphericalCoriolis(scheme=EnstrophyConserving()))

            @testset "Time-stepping HydrostaticFreeSurfaceModels [$arch, $(typeof(coriolis))]" begin
                @test time_step_hydrostatic_model_works(lat_lon_sector_grid; coriolis)
                @test time_step_hydrostatic_model_works(lat_lon_strip_grid; coriolis)
            end
        end

        momentum_advections = (
            Centered(),
            WENO(),
            VectorInvariant(),
            VectorInvariant(vorticity_scheme = EnergyConservingUpwinding(WENO())),
            WENOVectorInvariant(),
            WENOVectorInvariant(; upwinding = CrossAndSelfUpwinding(cross_scheme = WENO())),
        )

        for momentum_advection in momentum_advections
            @testset "Time-stepping HydrostaticFreeSurfaceModels [$arch, $(nameof(typeof(grid))), $(summary(momentum_advection))]" for grid in (rectilinear_grid, lat_lon_sector_grid)
                logs = momentum_advection isa WENO && size(grid, 3) == 1 ? (reduced_z_advection_log,) : ()
                @test @test_logs logs... time_step_hydrostatic_model_works(grid; momentum_advection)
            end
        end

        # One log for each tracer advected with WENO
        for (tracer_advection, logs) in ((WENO(), (reduced_z_advection_log, reduced_z_advection_log)),
                                         (FluxFormAdvection(WENO(), WENO(), Centered()), ()),
                                         ((b=WENO(), c=nothing), (reduced_z_advection_log,)))

            T = typeof(tracer_advection)
            @testset "Time-stepping HydrostaticFreeSurfaceModels with tracer advection [$arch, $T]" begin
                @test @test_logs logs... time_step_hydrostatic_model_works(rectilinear_grid; tracer_advection, tracers=[:b, :c])
            end
        end

        for closure in (ScalarDiffusivity(),
                        HorizontalScalarDiffusivity(),
                        VerticalScalarDiffusivity(),
                        VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization()),
                        CATKEVerticalDiffusivity(),
                        CATKEVerticalDiffusivity(ExplicitTimeDiscretization()))

            @testset "Time-stepping Curvilinear HydrostaticFreeSurfaceModels [$arch, $(nameof(typeof(closure)))]" begin
                @test_skip time_step_hydrostatic_model_works(arch, vertically_stretched_grid, closure=closure)
                @test time_step_hydrostatic_model_works(lat_lon_sector_grid; closure)
                @test time_step_hydrostatic_model_works(lat_lon_strip_grid; closure)
            end
        end

        closure = ScalarDiffusivity()
        @testset "Time-stepping Rectilinear HydrostaticFreeSurfaceModels [$arch, $(nameof(typeof(closure)))]" begin
            @test time_step_hydrostatic_model_works(rectilinear_grid, closure=closure)
        end

        @testset "Time-stepping HydrostaticFreeSurfaceModels with PrescribedVelocityFields [$arch]" begin
            # Non-parameterized functions
            u(x, y, z, t) = 1
            v(x, y, z, t) = exp(z)
            w(x, y, z, t) = sin(z)
            velocities = PrescribedVelocityFields(u=u, v=v, w=w)

            @test time_step_hydrostatic_model_works(rectilinear_grid, momentum_advection  = nothing, velocities = velocities)
            @test time_step_hydrostatic_model_works(lat_lon_sector_grid, momentum_advection = nothing, velocities = velocities)

            parameters = (U=1, m=0.1, W=0.001)
            u(x, y, z, t, p) = p.U
            v(x, y, z, t, p) = exp(p.m * z)
            w(x, y, z, t, p) = p.W * sin(z)

            velocities = PrescribedVelocityFields(u=u, v=v, w=w, parameters=parameters)

            @test time_step_hydrostatic_model_works(rectilinear_grid, momentum_advection  = nothing, velocities = velocities)
            @test time_step_hydrostatic_model_works(lat_lon_sector_grid, momentum_advection = nothing, velocities = velocities)
        end

        @testset "PrescribedVelocityFields with FieldTimeSeries [$arch]" begin
            grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
            times = 0:0.1:1.0

            # Create velocity FieldTimeSeries and populate with set!
            u_fts = FieldTimeSeries{Face, Center, Center}(grid, times)
            for (n, t) in enumerate(times)
                set!(u_fts, t, n)  # u = t at each time index
            end

            # Use with PrescribedVelocityFields
            velocities = PrescribedVelocityFields(; u=u_fts)
            model = HydrostaticFreeSurfaceModel(grid; velocities, tracers=:c)

            # At t=0, velocity field should interpolate to u=0
            u = model.velocities.u
            @test u[1, 1, 1] ≈ 0.0

            # Time step to t=0.05
            time_step!(model, 0.05)

            # Now u should interpolate to 0.05 (between t=0 and t=0.1)
            @test u[1, 1, 1] ≈ 0.05

            # Time step to t=0.15 (total t=0.2)
            time_step!(model, 0.15)

            # Now u should interpolate to 0.2
            @test u[1, 1, 1] ≈ 0.2
        end

        @testset "PrescribedVelocityFields with FieldTimeSeries output [$arch]" begin
            grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
            times = 0:0.1:1.0

            # Create velocity FieldTimeSeries with u = t
            u_fts = FieldTimeSeries{Face, Center, Center}(grid, times)
            set!(u_fts, (x, y, z, t) -> t)

            velocities = PrescribedVelocityFields(; u=u_fts)
            model = HydrostaticFreeSurfaceModel(grid; velocities, tracers=:c)

            simulation = Simulation(model; Δt=0.05, stop_time=0.5, verbose=false)

            # Output the prescribed velocity (which is a TimeSeriesInterpolation)
            dir = mktempdir()
            simulation.output_writers[:fields] = JLD2Writer(model, (; u=model.velocities.u);
                                                           schedule=TimeInterval(0.1),
                                                           dir,
                                                           filename="test_prescribed_velocity_output.jld2",
                                                           overwrite_files=true)

            run!(simulation)

            # Read output and verify values
            u_output = FieldTimeSeries(simulation.output_writers[:fields].filepath, "u")

            for n in eachindex(u_output.times)
                t = u_output.times[n]
                u_val = u_output[n][1, 1, 1]
                @test u_val ≈ t atol=1e-5
            end

            rm(dir; recursive=true)
        end

        @testset "Moving free surfaces between architectures [$arch]" begin
            grid = RectilinearGrid(arch, size=(4, 4, 2), extent=(1, 1, 1))
            split_explicit = SplitExplicitFreeSurface(grid; substeps=10, timestepper=RungeKutta3Scheme(),
                                                      slow_forcing=ProgressiveSlowForcing())

            for free_surface in (ExplicitFreeSurface(), ImplicitFreeSurface(), split_explicit)
                model = HydrostaticFreeSurfaceModel(grid; free_surface, timestepper=:SplitRungeKutta3)
                set!(model, η=(x, y, z) -> x)
                moved = on_architecture(CPU(), model.free_surface)

                @test nameof(typeof(moved)) == nameof(typeof(free_surface))
                @test parent(moved.displacement) isa Array
                @test parent(moved.displacement) == Array(parent(model.free_surface.displacement))

                if moved isa SplitExplicitFreeSurface
                    @test parent(moved.barotropic_velocities.U) isa Array
                    @test parent(moved.timestepper.U¹) isa Array
                    @test parent(moved.slow_forcing.Gᵁ[1]) isa Array
                    @test moved.substepping.averaging_weights == model.free_surface.substepping.averaging_weights
                end
            end

            substepping = SplitExplicitFreeSurface(grid; cfl=0.7).substepping
            @test on_architecture(CPU(), substepping).Δt_barotropic == substepping.Δt_barotropic
        end

        @testset "HydrostaticFreeSurfaceModel with tracers and forcings [$arch]" begin
            hydrostatic_free_surface_model_tracers_and_forcings_work(arch)
        end

        # See: https://github.com/CliMA/Oceananigans.jl/issues/3870
        @testset "HydrostaticFreeSurfaceModel with Float32 CATKE [$arch]" begin
            @test time_step_hydrostatic_model_with_catke_works(arch, Float32)
        end

        @testset "Vector-invariant momentum tendencies in three kernels [$arch]" begin
            underlying_grid = LatitudeLongitudeGrid(arch, size=(16, 12, 4), halo=(7, 7, 7),
                                                    longitude=(0, 60), latitude=(-30, 30), z=(-1000, 0))
            grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom((λ, φ) -> -800 + 10λ))
            model = HydrostaticFreeSurfaceModel(grid; momentum_advection = WENOVectorInvariant(),
                                                coriolis = HydrostaticSphericalCoriolis(),
                                                closure = HorizontalScalarDiffusivity(ν=1e3),
                                                tracers = :b, buoyancy = BuoyancyTracer())
            set!(model, u = (λ, φ, z) -> sind(6λ) * cosd(4φ), v = (λ, φ, z) -> cosd(3λ) * sind(8φ), b = (λ, φ, z) -> 1e-5 * z)

            HFSM = Oceananigans.Models.HydrostaticFreeSurfaceModels
            Gⁿ = model.timestepper.Gⁿ
            U = model.velocities
            common = (model.coriolis, model.closure)
            rest = (U, model.free_surface, model.tracers, model.buoyancy, model.closure_fields, model.pressure.pHY′,
                    model.auxiliary_fields, model.vertical_coordinate, model.clock)
            u_bc, v_bc = immersed_boundary_condition(U.u), immersed_boundary_condition(U.v)

            function momentum_tendencies(advection)
                launch!(arch, grid, :xyz, HFSM.compute_hydrostatic_free_surface_Gu!,
                        Gⁿ.u, grid, advection, common..., u_bc, rest..., model.forcing.u)
                launch!(arch, grid, :xyz, HFSM.compute_hydrostatic_free_surface_Gv!,
                        Gⁿ.v, grid, advection, common..., v_bc, rest..., model.forcing.v)
                HFSM.compute_partial_momentum_advection!(Gⁿ, grid, :xyz, advection, U)
                return Array(interior(Gⁿ.u)), Array(interior(Gⁿ.v))
            end

            advection = model.advection.momentum
            advection isa PartialVectorInvariant && (advection = advection.scheme)

            Gu_fused, Gv_fused = momentum_tendencies(advection)
            Gu_split, Gv_split = momentum_tendencies(PartialVectorInvariant(advection))

            @test maximum(abs, Gu_fused) > 0
            # equal up to the multiply-adds the compiler may fuse differently in each kernel
            @test Gu_split ≈ Gu_fused rtol=8eps()
            @test Gv_split ≈ Gv_fused rtol=8eps()
        end
    end
end
