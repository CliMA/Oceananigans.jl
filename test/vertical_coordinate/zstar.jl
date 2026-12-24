include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Random
using Oceananigans: initialize!
using Oceananigans.ImmersedBoundaries: PartialCellBottom
using Oceananigans.Grids: MutableVerticalDiscretization, znode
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

@testset "znode on mutable grids with Flat directions" begin
    @info "Testing znode on MutableVerticalDiscretization grids with Flat directions..."

    z = MutableVerticalDiscretization((-4, 0))

    for arch in archs
        for (topology, horizontal) in (((Bounded, Flat, Bounded), (; size=(2, 4), x=(0, 2))),
                                       ((Flat, Bounded, Bounded), (; size=(2, 4), y=(0, 2))),
                                       ((Flat, Flat, Bounded),    (; size=4)))

            grid = RectilinearGrid(arch; horizontal..., z, topology)

            fill!(grid.z.ηⁿ, 1/2)
            fill!(grid.z.σᶜᶜⁿ, 9/8)

            ℓx = topology[1] === Flat ? nothing : C()
            ℓy = topology[2] === Flat ? nothing : C()

            zᶜ    = Field(KernelFunctionOperation{C, C, C}(znode, grid, C(), C(), C()))
            flatᶜ = Field(KernelFunctionOperation{C, C, C}(znode, grid, ℓx, ℓy, C()))
            @test Array(interior(flatᶜ)) == Array(interior(zᶜ))
            @test Array(interior(zᶜ))[1, 1, 4] == -1/2 * 9/8 + 1/2
        end
    end
end
