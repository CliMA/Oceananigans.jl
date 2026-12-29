include(joinpath(@__DIR__, "..", "setup", "reactant_test_utils.jl"))

@testset "Reactant LatitudeLongitudeGrid Simulation Tests" begin
    @info "Performing Reactanigans LatitudeLongitudeGrid simulation tests..."
    Nx, Ny, Nz = (10, 10, 10) # number of cells
    halo = (7, 7, 7)
    longitude = (0, 4)
    stretched_longitude = [0, 0.1, 0.2, 0.3, 0.4, 0.6, 1.3, 2.5, 2.6, 3.5, 4.0]
    latitude = (0, 4)
    z = (-1, 0)
    lat_lon_kw = (; size=(Nx, Ny, Nz), halo, longitude, latitude, z)
    stretched_lat_lon_kw = (; size=(Nx, Ny, Nz), halo, longitude=stretched_longitude, latitude, z)

    for momentum_advection in (nothing, VectorInvariant(), WENOVectorInvariant())
        hydrostatic_model_kw = (; momentum_advection, free_surface=ExplicitFreeSurface(), timestepper=:QuasiAdamsBashforth2)
        rungekutta3_kw = merge(hydrostatic_model_kw, (; timestepper=:SplitRungeKutta3))
        name = string(nameof(typeof(momentum_advection)))

        @info "  Testing hydrostatic LatitudeLongitudeGrid + ExplicitFreeSurface Reactant correctness with momentum_advection: $name"
        @info "    Not immersed:"
        test_reactant_model_correctness(LatitudeLongitudeGrid,
                                        HydrostaticFreeSurfaceModel,
                                        lat_lon_kw,
                                        hydrostatic_model_kw)

        @info "    Not immersed, SplitRungeKutta3 timestepper:"
        test_reactant_model_correctness(LatitudeLongitudeGrid,
                                        HydrostaticFreeSurfaceModel,
                                        lat_lon_kw,
                                        rungekutta3_kw)

        @info "    ImmersedBoundaryGrid:"
        simulation = test_reactant_model_correctness(LatitudeLongitudeGrid,
                                                     HydrostaticFreeSurfaceModel,
                                                     lat_lon_kw,
                                                     hydrostatic_model_kw,
                                                     immersed_boundary_grid=true)

        test_reactant_model_correctness(LatitudeLongitudeGrid,
                                        HydrostaticFreeSurfaceModel,
                                        lat_lon_kw,
                                        hydrostatic_model_kw,
                                        immersed_boundary_grid=true,
                                        active_cells_map=true)

        @info "    ImmersedBoundaryGrid, SplitRungeKutta3 timestepper:"
        simulation = test_reactant_model_correctness(LatitudeLongitudeGrid,
                                                     HydrostaticFreeSurfaceModel,
                                                     lat_lon_kw,
                                                     rungekutta3_kw,
                                                     immersed_boundary_grid=true)

        η = simulation.model.free_surface.displacement
        η_grid = η.grid
        @test isnothing(η_grid.interior_active_cells)
        @test isnothing(η_grid.active_z_columns)
    end

    #=
    hydrostatic_model_kw = (; momentum_advection=WENOVectorInvariant(), free_surface=SplitExplicitFreeSurface(substeps=4))

    @info "Testing hydrostatic LatitudeLongitudeGrid + SplitExplicitFreeSurface + WENOVectorInvariant Reactant correctness"
    hydrostatic_model_kw = (; momentum_advection=VectorInvariant(), free_surface=ExplicitFreeSurface())
    test_reactant_model_correctness(LatitudeLongitudeGrid,
                                    HydrostaticFreeSurfaceModel,
                                    lat_lon_kw,
                                    hydrostatic_model_kw)

    @info "Testing hydrostatic immersed LatitudeLongitudeGrid + SplitExplicitFreeSurface + WENOVectorInvariant Reactant correctness"
    simulation = test_reactant_model_correctness(LatitudeLongitudeGrid,
                                                 HydrostaticFreeSurfaceModel,
                                                 lat_lon_kw,
                                                 hydrostatic_model_kw,
                                                 immersed_boundary_grid=true)
    =#

    #=
    hydrostatic_model_kw = (; momentum_advection=WENOVectorInvariant(), free_surface=SplitExplicitFreeSurface(substeps=4))
    @info "Testing LatitudeLongitudeGrid + WENO + SplitExplicitFreeSurface + HydrostaticFreeSurfaceModel Reactant correctness"
    simulation = test_reactant_model_correctness(LatitudeLongitudeGrid,
                                                 HydrostaticFreeSurfaceModel,
                                                 lat_lon_kw,
                                                 hydrostatic_model_kw,
                                                 immersed_boundary_grid=true)
    η = simulation.model.free_surface.displacement
    η_grid = η.grid
    @test isnothing(η_grid.interior_active_cells)
    @test isnothing(η_grid.active_z_columns)

    @info "Testing LatitudeLongitudeGrid + 'complicated HydrostaticFreeSurfaceModel' Reactant correctness"
    equation_of_state = TEOS10EquationOfState()
    hydrostatic_model_kw = (momentum_advection = WENOVectorInvariant(),
                            tracer_advection = WENO(),
                            tracers = (:T, :S),
                            buoyancy = SeawaterBuoyancy(; equation_of_state),
                            closure = CATKEVerticalDiffusivity())

    test_reactant_model_correctness(LatitudeLongitudeGrid, HydrostaticFreeSurfaceModel, lat_lon_kw, hydrostatic_model_kw)
    =#
end
