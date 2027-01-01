include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

isdefined(Main, :run_cubed_sphere_simulation_test) ||
    include(joinpath(@__DIR__, "..", "setup", "multi_region_cubed_sphere_simulation_utils.jl"))

@testset "Testing simulation on conformal cubed sphere grids" begin
    for non_uniform_conformal_mapping in (false, true)
        cm = non_uniform_conformal_mapping ? "non-uniform conformal mapping" : "uniform conformal mapping"
        cm_suffix = non_uniform_conformal_mapping ? "NUCM" : "UCM"
        @testset "Simulation on conformal cubed sphere grids [$FT, $(summary(arch)), $cm]" for FT in (Oceananigans.defaults.FloatType,), arch in archs
            Nx, Ny, Nz = 32, 32, 10

            grid = ConformalCubedSphereGrid(arch, FT;
                                            panel_size = (Nx, Ny, Nz), z = (-3000, 0),
                                            radius = Oceananigans.defaults.planet_radius,
                                            horizontal_direction_halo = 6, non_uniform_conformal_mapping)

            run_cubed_sphere_simulation_test(grid, "UG", FT, arch, cm_suffix)
        end
    end
end
