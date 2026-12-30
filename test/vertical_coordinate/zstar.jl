include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Random
using Oceananigans: initialize!
using Oceananigans.ImmersedBoundaries: PartialCellBottom
using Oceananigans.Grids: MutableVerticalDiscretization
using Oceananigans.Models: ZStarCoordinate, ZCoordinate

const C = Center
const F = Face

@testset "MutableVerticalDiscretization tests" begin
   @info "Testing the MutableVerticalDiscretization in ZCoordinate mode..."

    z = MutableVerticalDiscretization((-20, 0))

    # A mutable immersed grid
    mutable_grid = RectilinearGrid(size=(2, 2, 20), x=(0, 2), y=(0, 1), z=z)
    mutable_grid = ImmersedBoundaryGrid(mutable_grid, GridFittedBottom((x, y) -> -10))

    # A static immersed grid
    static_grid = RectilinearGrid(size=(2, 2, 20), x=(0, 2), y=(0, 1), z=(-20, 0))
    static_grid = ImmersedBoundaryGrid(static_grid, GridFittedBottom((x, y) -> -10))

    # Make sure a model with a MutableVerticalDiscretization but ZCoordinate still runs and
    # the results are the same as a model with a static vertical discretization.
    kw = (; free_surface=ImplicitFreeSurface(), vertical_coordinate=ZCoordinate())
    mutable_model = HydrostaticFreeSurfaceModel(mutable_grid; kw...)
    static_model  = HydrostaticFreeSurfaceModel(static_grid; kw...)

    @test mutable_model.vertical_coordinate isa ZCoordinate
    @test static_model.vertical_coordinate isa ZCoordinate

    uᵢ = rand(size(mutable_model.velocities.u)...)
    vᵢ = rand(size(mutable_model.velocities.v)...)

    set!(mutable_model; u=uᵢ, v=vᵢ)
    set!(static_model;  u=uᵢ, v=vᵢ)

    static_sim  = Simulation(static_model;  Δt=1e-3, stop_iteration=100)
    mutable_sim = Simulation(mutable_model; Δt=1e-3, stop_iteration=100)

    run!(mutable_sim)
    run!(static_sim)

    # Check that fields are the same
    um, vm, wm = mutable_model.velocities
    us, vs, ws = static_model.velocities

    @test all(um.data .≈ us.data)
    @test all(vm.data .≈ vs.data)
    @test all(wm.data .≈ ws.data)
    @test all(um.data .≈ us.data)
end

@testset "ZStarCoordinate diffusion test" begin
    Random.seed!(1234)

    # Build a stretched vertical coordinate
    z_static = [i + rand() for i in -15:0]
    z_static[1] = -15
    z_static[end] = 0
    z_moving = MutableVerticalDiscretization(z_static ./ 1.5)

    for arch in archs
        c₀ = rand(15)

        grid_static = RectilinearGrid(arch; size=(1, 1, 15), x=(0, 1), y=(0, 1), z=z_static, topology=(Periodic, Periodic, Bounded))
        grid_moving = RectilinearGrid(arch; size=(1, 1, 15), x=(0, 1), y=(0, 1), z=z_moving, topology=(Periodic, Periodic, Bounded))

        fill!(grid_moving.z.ηⁿ,   5)
        fill!(grid_moving.z.σᶜᶜ⁻, 1.5)
        fill!(grid_moving.z.σᶜᶜⁿ, 1.5)
        fill!(grid_moving.z.σᶜᶠⁿ, 1.5)
        fill!(grid_moving.z.σᶠᶠⁿ, 1.5)
        fill!(grid_moving.z.σᶠᶜⁿ, 1.5)
        fill!(grid_moving.z.σ⁻¹ᶜᶜⁿ, 1 / 1.5)
        fill!(grid_moving.z.σ⁻¹ᶜᶠⁿ, 1 / 1.5)
        fill!(grid_moving.z.σ⁻¹ᶠᶠⁿ, 1 / 1.5)
        fill!(grid_moving.z.σ⁻¹ᶠᶜⁿ, 1 / 1.5)

        for TD in (ExplicitTimeDiscretization, VerticallyImplicitTimeDiscretization)
            for timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3, :SplitRungeKutta5) #timesteppers
                for c_bcs in (FluxBoundaryCondition(nothing), FluxBoundaryCondition(0.01), ValueBoundaryCondition(0.01))
                    @info "testing ZStarCoordinate diffusion on $(typeof(arch)) with $TD, $timestepper, and $c_bcs at the top"

                    model_static = HydrostaticFreeSurfaceModel(grid_static;
                                                                tracers = :c,
                                                                timestepper,
                                                                boundary_conditions = (; c = FieldBoundaryConditions(top=c_bcs)),
                                                                closure = VerticalScalarDiffusivity(TD(), κ=0.1))

                    model_moving = HydrostaticFreeSurfaceModel(grid_moving;
                                                                tracers = :c,
                                                                timestepper,
                                                                boundary_conditions = (; c = FieldBoundaryConditions(top=c_bcs)),
                                                                closure = VerticalScalarDiffusivity(TD(), κ=0.1))

                    set!(model_static, c=c₀)
                    set!(model_moving, c=c₀, η=5)

                    for _ in 1:100
                        time_step!(model_static, 1.0)
                        time_step!(model_moving, 1.0)
                    end

                    @test all(Array(interior(model_static.tracers.c)) .≈ Array(interior(model_moving.tracers.c)))
                end
            end
        end
    end
end

@testset "Average on a MutableVerticalDiscretization" begin
    @info "Testing that Average follows a MutableVerticalDiscretization..."

    for arch in archs
        grid = RectilinearGrid(arch; size=(2, 1, 4), x=(0, 2), y=(0, 1), topology=(Periodic, Periodic, Bounded),
                               z=MutableVerticalDiscretization((-4, 0)))

        c = CenterField(grid)
        set!(c, (x, y, z) -> ifelse(x < 1, 1, 2))

        average_c = Field(Average(c))
        CUDA.@allowscalar @test average_c[1, 1, 1] ≈ 1.5

        # Tripling the thickness of the second column triples the weight of the cells that hold c = 2
        grid.z.σᶜᶜⁿ[2, :, :] .= 3
        compute!(average_c)

        CUDA.@allowscalar @test average_c[1, 1, 1] ≈ (1 + 2 * 3) / 4
    end
end

using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: ForwardBackwardScheme, RungeKutta3Scheme

# A uniform flow carrying a surface bump has no pressure gradient to speak of when gravity is tiny, so the velocity
# must stay uniform. The barotropic transport then changes only because the column thickness does.
@testset "ZStarCoordinate SplitExplicit keeps a uniform flow uniform" begin
    z = MutableVerticalDiscretization([-10, -7, -3, 0])

    for arch in archs
        underlying_grid = RectilinearGrid(arch; size = (16, 16, 3), x = (0, 16), y = (0, 16), z,
                                          halo = (6, 6, 3), topology = (Periodic, Periodic, Bounded))

        # A flat bottom that removes the deepest cell exercises the immersed column depths
        immersed_grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(-7))

        for grid in (underlying_grid, immersed_grid), timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3, :SSPRungeKutta3),
            substepper in (ForwardBackwardScheme(), RungeKutta3Scheme()), extend_halos in (true, false)

            free_surface = SplitExplicitFreeSurface(grid; substeps = 10, gravitational_acceleration = 1e-10,
                                                    timestepper = substepper, extend_halos)

            model = HydrostaticFreeSurfaceModel(grid; free_surface, timestepper,
                                                momentum_advection = VectorInvariant(),
                                                vertical_coordinate = ZStarCoordinate())

            U₀, A = 1, 1//10
            ηᵢ(x, y, z) = A * sin(2π * x / 16) * sin(2π * y / 16)
            set!(model, u = U₀, v = U₀, η = ηᵢ)
            η₀ = Array(interior(model.free_surface.displacement))

            for _ in 1:20
                time_step!(model, 0.1)
            end

            # The bottom level of `immersed_grid` is immersed
            immersed = grid isa ImmersedBoundaryGrid
            k = immersed ? (2:3) : (1:3)
            H = immersed ? 7 : 10

            u, v, _ = model.velocities
            δu = maximum(abs, Array(interior(u))[:, :, k] .- U₀)
            δv = maximum(abs, Array(interior(v))[:, :, k] .- U₀)
            Δη = maximum(abs, Array(interior(model.free_surface.displacement)) .- η₀)
            @root @info "  Uniform flow over $(summary(grid)) with $timestepper, $(nameof(typeof(substepper))), extend_halos=$extend_halos" δu δv Δη error_over_bound = max(δu, δv) / (U₀ * Δη / H / 100)

            # Omitting the thickness change leaves an error of order `U₀ Δη / H`
            @test Δη > A / 4
            @test max(δu, δv) < U₀ * Δη / H / 100
        end
    end
end

# With rotation, omitting the thickness change amplifies the gravity wave that is transverse to a balanced current, at
# any current speed: the velocity lost to dilution is turned into convergence. The energy-conserving Coriolis scheme
# keeps rotation itself from adding a source on the moving grid.
@testset "ZStarCoordinate SplitExplicit does not amplify a gravity wave across a rotating current" begin
    for arch in archs, timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3),
        substepper in (ForwardBackwardScheme(), RungeKutta3Scheme())

        grid = RectilinearGrid(arch; size = (16, 16, 1), x = (0, 16), y = (0, 16),
                               z = MutableVerticalDiscretization((-1, 0)),
                               halo = (3, 3, 3), topology = (Periodic, Periodic, Bounded))

        # A uniform current held in balance by a constant forcing that opposes rotation; gH = 1
        f, U = 0.5, 0.35
        balance(x, y, z, t, F) = F

        model = HydrostaticFreeSurfaceModel(grid; timestepper,
                                            momentum_advection = VectorInvariant(),
                                            coriolis = FPlane(; f, scheme = Oceananigans.Advection.EnergyConserving()),
                                            free_surface = SplitExplicitFreeSurface(grid; substeps = 10, gravitational_acceleration = 1,
                                                                    timestepper = substepper),
                                            forcing = (u = Forcing(balance, parameters = -f * U),
                                                       v = Forcing(balance, parameters = +f * U)))

        ϵ = 1e-6
        ηᵢ(x, y, z) = ϵ * cos(2π * 2 * (x - y) / 16)
        set!(model, u = U, v = U, η = ηᵢ)

        for _ in 1:600
            time_step!(model, 0.1)
        end

        η = Array(interior(model.free_surface.displacement))
        amplification = maximum(abs, η) / ϵ
        @root @info "  Rotating subcritical wave with $timestepper, $(nameof(typeof(substepper)))" amplification

        # Without the thickness change the wave grows by more than a factor of 50 over this interval
        @test amplification < 3
    end
end

# Extended halos use topology-aware operators in place of halo filling, so the two must agree
@testset "ZStarCoordinate SplitExplicit extended halos agree with halo filling over bathymetry" begin
    for arch in archs, substepper in (ForwardBackwardScheme(), RungeKutta3Scheme())
        function free_surface_after_steps(extend_halos)
            grid = RectilinearGrid(arch; size = (32, 32, 3), x = (0, 32), y = (0, 32),
                                   z = MutableVerticalDiscretization([-10, -7, -3, 0]),
                                   halo = (6, 6, 3), topology = (Periodic, Periodic, Bounded))

            bottom(x, y) = ifelse((8 < x < 20) & (12 < y < 24), -7, -10)
            grid = ImmersedBoundaryGrid(grid, GridFittedBottom(bottom))

            free_surface = SplitExplicitFreeSurface(grid; substeps = 10, gravitational_acceleration = 1,
                                                    timestepper = substepper, extend_halos)

            model = HydrostaticFreeSurfaceModel(grid; free_surface, momentum_advection = VectorInvariant(),
                                                timestepper = :QuasiAdamsBashforth2,
                                                vertical_coordinate = ZStarCoordinate())

            ηᵢ(x, y, z) = exp(-((x - 15)^2 + (y - 17)^2) / 20) / 2
            set!(model, u = 1, v = 1//2, η = ηᵢ)

            for _ in 1:30
                time_step!(model, 0.2)
            end

            return Array(interior(model.free_surface.displacement))
        end

        @test free_surface_after_steps(true) ≈ free_surface_after_steps(false) rtol = 1e-10
    end
end
