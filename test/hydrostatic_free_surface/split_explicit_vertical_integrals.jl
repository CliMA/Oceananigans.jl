include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Diagnostics: NaNChecker
using Oceananigans.Fields: VelocityFields
using Oceananigans.Models.HydrostaticFreeSurfaceModels
using Oceananigans.Models.HydrostaticFreeSurfaceModels: materialize_free_surface
using Oceananigans.Models.HydrostaticFreeSurfaceModels: SplitExplicitFreeSurface
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: compute_barotropic_mode!,
                                                                                  barotropic_corrector_kernel_parameters,
                                                                                  barotropic_split_explicit_corrector!,
                                                                                  initialize_free_surface_state!
using Oceananigans.Utils: contiguousrange

barotropic_boundary_conditions(grid) =
    (U = FieldBoundaryConditions(grid, (Face(), Center(), nothing)),
     V = FieldBoundaryConditions(grid, (Center(), Face(), nothing)))

@testset "Barotropic Kernels" begin

    for arch in archs
        FT = Float64
        topology = (Periodic, Periodic, Bounded)
        Nx, Ny, Nz = 128, 64, 32
        Lx = Ly = Lz = 2π

        grid = RectilinearGrid(arch, topology = topology, size = (Nx, Ny, Nz), x = (0, Lx), y = (0, Ly), z = (-Lz, 0))

        velocities = VelocityFields(grid)
        sefs = SplitExplicitFreeSurface(substeps = 200)
        sefs = materialize_free_surface(sefs, velocities, grid, barotropic_boundary_conditions(grid))

        state = sefs.filtered_state
        barotropic_velocities = sefs.barotropic_velocities
        η̅, U̅, V̅ = state.η̅, state.U̅, state.V̅
        U, V = barotropic_velocities

        u = Field{Face, Center, Center}(grid)
        v = Field{Center, Face, Center}(grid)

        GU = Field{Face, Center, Nothing}(grid)
        GV = Field{Center, Face, Nothing}(grid)

        @testset "Average to zero" begin
            # set equal to something else
            η̅ .= 1
            U̅ .= 1
            V̅ .= 1

            # now set equal to zero
            initialize_free_surface_state!(sefs, sefs.timestepper, sefs.timestepper)

            # don't forget the halo points
            fill_halo_regions!(η̅)
            fill_halo_regions!(U̅)
            fill_halo_regions!(V̅)

            # check
            @test all(Array(η̅.data.parent) .== 0.0)
            @test all(Array(U̅.data.parent) .== 0.0)
            @test all(Array(V̅.data.parent) .== 0.0)
        end

        @testset "Inexact integration" begin
            # Test 2: Check that vertical integrals work on the CPU(). The following should be "inexact"
            Δz = zeros(Nz)
            Δz .= grid.z.Δᵃᵃᶠ

            set_u_check(x, y, z) = cos((π / 2) * z / Lz)
            set_U_check(x, y)    = (sin(0) - (-2 * Lz / (π)))
            set!(u, set_u_check)
            exact_U = similar(U)
            set!(exact_U, set_U_check)
            compute_barotropic_mode!(U, V, grid, u, v)
            tolerance = 1e-3
            @test all((Array(interior(U) .- interior(exact_U))) .< tolerance)

            set_v_check(x, y, z) = sin(x * y) * cos((π / 2) * z / Lz)
            set_V_check(x, y)    = sin(x * y) * (sin(0) - (-2 * Lz / (π)))
            set!(v, set_v_check)
            exact_V = similar(V)
            set!(exact_V, set_V_check)
            compute_barotropic_mode!(U, V, grid, u, v)
            @test all((Array(interior(V) .- interior(exact_V))) .< tolerance)
        end

        @testset "Vertical Integral " begin
            Δz = zeros(Nz)
            Δz .= grid.z.Δᵃᵃᶜ

            set!(u, 0)
            set!(U, 1)
            compute_barotropic_mode!(U, V, grid, u, v)
            @test all(Array(interior(U)) .== 0.0)

            set!(u, 1)
            set!(U, 1)
            compute_barotropic_mode!(U, V, grid, u, v)
            @test all(Array(interior(U)) .≈ Lz)

            set_u_check(x, y, z) = sin(x)
            set_U_check(x, y)    = sin(x) * Lz
            set!(u, set_u_check)
            exact_U = similar(U)
            set!(exact_U, set_U_check)
            compute_barotropic_mode!(U, V, grid, u, v)
            @test all(Array(interior(U)) .≈ Array(interior(exact_U)))

            set_v_check(x, y, z) = sin(x) * z * cos(y)
            set_V_check(x, y)    = -sin(x) * Lz^2 / 2.0 * cos(y)
            set!(v, set_v_check)
            exact_V = similar(V)
            set!(exact_V, set_V_check)
            compute_barotropic_mode!(U, V, grid, u, v)
            @test all(Array(interior(V)) .≈ Array(interior(exact_V)))
        end

        @testset "Barotropic Correction" begin
            # Test 4: Test Barotropic Correction
            FT = Float64
            topology = (Periodic, Periodic, Bounded)
            Nx, Ny, Nz = 128, 64, 32
            Lx = Ly = Lz = 2π

            grid       = RectilinearGrid(arch, topology = topology, size = (Nx, Ny, Nz), x = (0, Lx), y = (0, Ly), z = (-Lz, 0))
            velocities = VelocityFields(grid)

            sefs = SplitExplicitFreeSurface(grid, cfl=0.7)
            sefs = materialize_free_surface(sefs, velocities, grid, barotropic_boundary_conditions(grid))

            U, V = sefs.barotropic_velocities
            u = velocities.u
            v = velocities.v
            u_corrected = similar(u)
            v_corrected = similar(v)

            set_u(x, y, z) = z + Lz / 2 + sin(x)
            set_U̅(x, y)    = cos(x) * Lz
            set_u_corrected(x, y, z) = z + Lz / 2 + cos(x)
            set!(u, set_u)
            set!(U, set_U̅)
            set!(u_corrected, set_u_corrected)

            set_v(x, y, z) = (z + Lz / 2) * sin(y) + sin(x)
            set_V̅(x, y)    = (cos(x) + x) * Lz
            set_v_corrected(x, y, z) = (z + Lz / 2) * sin(y) + cos(x) + x
            set!(v, set_v)
            set!(V, set_V̅)
            set!(v_corrected, set_v_corrected)

            barotropic_split_explicit_corrector!(u, v, sefs, grid)
            @test all(Array((interior(u) .- interior(u_corrected))) .< 1e-14)
            @test all(Array((interior(v) .- interior(v_corrected))) .< 1e-14)
        end

        # See: https://github.com/CliMA/Oceananigans.jl/issues/5024
        @testset "Time stepping with land columns [$arch]" begin
            Nx, Ny, Nz = 10, 10, 5
            H = 100meters

            underlying_grid = RectilinearGrid(arch;
                size = (Nx, Ny, Nz),
                x = (0, 100kilometers),
                y = (0, 100kilometers), z = (-Lz, 0),
                topology = (Bounded, Bounded, Bounded))

            bottom_height = fill(-H, Nx, Ny)
            bottom_height[1:2, 1:2] .= 0
            bottom_height = on_architecture(arch, bottom_height)

            grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom_height))

            model = HydrostaticFreeSurfaceModel(grid)

            simulation = Simulation(model; Δt=1.0, stop_iteration=5)

            delete!(simulation.callbacks, :nan_checker)

            nan_checker = NaNChecker(fields=merge(model.velocities, model.tracers), erroring=true)
            simulation.callbacks[:nan_checker] = Callback(nan_checker, IterationInterval(1))

            @test_nowarn run!(simulation)
        end

        @testset "Barotropic corrector vertical kernel bounds [$arch]" begin
            grid_bounded_h4 = RectilinearGrid(arch; size=(4, 4, 3), halo=(4, 4, 4), extent=(1, 1, 1),
                                              topology=(Periodic, Periodic, Bounded))
            @test contiguousrange(barotropic_corrector_kernel_parameters(grid_bounded_h4)) == (-2:7, -2:7, 1:3)
            @test contiguousrange(barotropic_corrector_kernel_parameters(grid_bounded_h4; include_vertical_halos=true)) == (-2:7, -2:7, 0:4)

            grid_bounded_h1 = RectilinearGrid(arch; size=(4, 4, 3), halo=(2, 2, 1), extent=(1, 1, 1),
                                              topology=(Periodic, Periodic, Bounded))
            @test contiguousrange(barotropic_corrector_kernel_parameters(grid_bounded_h1)) == (0:5, 0:5, 1:3)
            @test contiguousrange(barotropic_corrector_kernel_parameters(grid_bounded_h1; include_vertical_halos=true)) == (0:5, 0:5, 1:3)

            grid_periodic_h4 = RectilinearGrid(arch; size=(4, 4, 3), halo=(4, 4, 4), extent=(1, 1, 1),
                                               topology=(Periodic, Periodic, Periodic))
            @test contiguousrange(barotropic_corrector_kernel_parameters(grid_periodic_h4)) == (-2:7, -2:7, 1:3)
            @test contiguousrange(barotropic_corrector_kernel_parameters(grid_periodic_h4; include_vertical_halos=true)) == (-2:7, -2:7, -2:6)

            grid_flat_z = RectilinearGrid(arch; size=(4, 4), halo=(4, 4), extent=(1, 1),
                                          topology=(Periodic, Periodic, Flat))
            @test contiguousrange(barotropic_corrector_kernel_parameters(grid_flat_z)) == (-2:7, -2:7, 1:1)
            @test contiguousrange(barotropic_corrector_kernel_parameters(grid_flat_z; include_vertical_halos=true)) == (-2:7, -2:7, 1:1)

            # Verify barotropic_split_explicit_corrector! updates k = 0:Nz+1 on Bounded z
            # while leaving outer unused vertical halos untouched.
            velocities = VelocityFields(grid_bounded_h4)
            sefs = materialize_free_surface(SplitExplicitFreeSurface(grid_bounded_h4; substeps=4),
                                            velocities, grid_bounded_h4, barotropic_boundary_conditions(grid_bounded_h4))
            u = velocities.u
            v = velocities.v
            U, V = sefs.barotropic_velocities
            parent(u) .= 0
            parent(v) .= 0
            set!(U, 2)
            set!(V, 3)
            fill_halo_regions!((U, V))

            barotropic_split_explicit_corrector!(u, v, sefs, grid_bounded_h4)
            u_cpu = Array(parent(u))
            v_cpu = Array(parent(v))
            # OffsetArray indices: 1-Hz:Nz+Hz = -3:7 -> 1-based positions 1:11, so k=0:4 are 4:8.
            # Horizontal interior i,j = 1:4 -> 1-based positions 5:8.
            @test all(u_cpu[5:8, 5:8, 4:8] .≈ 2)
            @test all(v_cpu[5:8, 5:8, 4:8] .≈ 3)
            @test all(u_cpu[:, :, 1:3] .== 0)
            @test all(u_cpu[:, :, 9:11] .== 0)
            @test all(v_cpu[:, :, 1:3] .== 0)
            @test all(v_cpu[:, :, 9:11] .== 0)
        end
    end # end of architecture loop
end # end of testset
