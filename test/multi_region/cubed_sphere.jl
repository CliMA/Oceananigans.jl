include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))
include(joinpath(@__DIR__, "..", "setup", "data_dependencies.jl"))

using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: φnode, λnode, halo_size
using Oceananigans.MultiRegion:
    CubedSphereConnectivity,
    CubedSphereRegionalConnectivity,
    East,
    North,
    South,
    West,
    number_of_regions,
    ↺,
    ↻
using Oceananigans.OrthogonalSphericalShellGrids: ConformalCubedSpherePanelGrid
using Oceananigans.Utils: Iterate, getregion
using Random
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState

function get_range_of_indices(operation, index, Nx, Ny)
    if operation == :endpoint && index == :before_first
        range_x = 0
        range_y = 0
    elseif operation == :endpoint && index == :first
        range_x = 1
        range_y = 1
    elseif operation == :endpoint && index == :last
        range_x = Nx
        range_y = Ny
    elseif operation == :endpoint && index == :after_last
        range_x = Nx + 1
        range_y = Ny + 1
    elseif operation == :subset && index == :first # here index is the index to skip
        range_x = 2:Nx
        range_y = 2:Ny
    elseif operation == :subset && index == :last # here index is the index to skip
        range_x = 1:Nx-1
        range_y = 1:Ny-1
    else
        range_x = 1:Nx
        range_y = 1:Ny
    end

    return range_x, range_y
end

function get_halo_data(field, ::West, k_index=1; operation=nothing, index=:all)
    Nx, Ny, _ = size(field)
    Hx, Hy, _ = halo_size(field.grid)

    _, range_y = get_range_of_indices(operation, index, Nx, Ny)

    return field.data[-Hx+1:0, range_y, k_index]
end

function get_halo_data(field, ::East, k_index=1; operation=nothing, index=:all)
    Nx, Ny, _ = size(field)
    Hx, Hy, _ = halo_size(field.grid)

    _, range_y = get_range_of_indices(operation, index, Nx, Ny)

    return field.data[Nx+1:Nx+Hx, range_y, k_index]
end

function get_halo_data(field, ::North, k_index=1; operation=nothing, index=:all)
    Nx, Ny, _ = size(field)
    Hx, Hy, _ = halo_size(field.grid)

    range_x, _ = get_range_of_indices(operation, index, Nx, Ny)

    return field.data[range_x, Ny+1:Ny+Hy, k_index]
end

function get_halo_data(field, ::South, k_index=1; operation=nothing, index=:all)
    Nx, Ny, _ = size(field)
    Hx, Hy, _ = halo_size(field.grid)

    range_x, _ = get_range_of_indices(operation, index, Nx, Ny)

    return field.data[range_x, -Hy+1:0, k_index]
end

function get_boundary_indices(Nx, Ny, Hx, Hy, ::West; operation=nothing, index=:all)
    _, range_y = get_range_of_indices(operation, index, Nx, Ny)

    return 1:Hx, range_y
end

function get_boundary_indices(Nx, Ny, Hx, Hy, ::South; operation=nothing, index=:all)
    range_x, _ = get_range_of_indices(operation, index, Nx, Ny)

    return range_x, 1:Hy
end

function get_boundary_indices(Nx, Ny, Hx, Hy, ::East; operation=nothing, index=:all)
    _, range_y = get_range_of_indices(operation, index, Nx, Ny)

    return Nx-Hx+1:Nx, range_y
end

function get_boundary_indices(Nx, Ny, Hx, Hy, ::North; operation=nothing, index=:all)
    range_x, _ = get_range_of_indices(operation, index, Nx, Ny)

    return range_x, Ny-Hy+1:Ny
end

# Solid body rotation
R = 1        # sphere's radius
U = 1        # velocity scale
φʳ = 0       # Latitude pierced by the axis of rotation
α  = 90 - φʳ # Angle between axis of rotation and north pole (degrees)
ψᵣ(λ, φ, z) = - U * R * (sind(φ) * cosd(α) - cosd(λ) * cosd(φ) * sind(α))

"""
    create_test_data(grid, region)

Create an array with integer values of the form, e.g., 541 corresponding to region=5, i=4, j=2. If `trailing_zeros > 0`
then all values are multiplied with `10^trailing_zeros`, e.g., for `trailing_zeros = 2` we have that 54100 corresponds
to region=5, i=4, j=2.
"""
function create_test_data(grid, region; trailing_zeros=0)
    Nx, Ny, Nz = size(grid)
    (Nx > 9 || Ny > 9) && error("you provided (Nx, Ny) = ($Nx, $Ny); use a grid with Nx, Ny ≤ 9.")
    !(trailing_zeros isa Integer) && error("trailing_zeros has to be an integer")
    FT = eltype(grid)
    factor = FT(10^trailing_zeros)

    return factor .* [FT(100region + 10i + j) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
end

create_c_test_data(grid, region) = create_test_data(grid, region; trailing_zeros=0)

function create_ψ_test_data(grid, region)
    ψ_test_data = create_test_data(grid, region; trailing_zeros=1)
    return ψ_test_data
end

function create_ψ_test_data_with_one_halo(grid, region)
    test_data = create_test_data(grid, region; trailing_zeros=1)
    ψ_test_data = zeros(size(test_data, 1)+1, size(test_data, 2)+1, size(test_data, 3))
    ψ_test_data[1:end-1, 1:end-1, :] .= test_data
    return ψ_test_data
end

create_c₁_test_data(grid, region) = create_test_data(grid, region; trailing_zeros=2)
create_c₂_test_data(grid, region) = create_test_data(grid, region; trailing_zeros=3)

create_u_test_data(grid, region)  = create_test_data(grid, region; trailing_zeros=4)
create_v_test_data(grid, region)  = create_test_data(grid, region; trailing_zeros=5)

function create_ψ₁_test_data(grid, region)
    ψ₁_test_data = create_test_data(grid, region; trailing_zeros=6)
    ψ₁_test_data[1, 1, :] .= 0
    return ψ₁_test_data
end

function create_ψ₁_test_data_with_one_halo(grid, region)
    test_data = create_test_data(grid, region; trailing_zeros=6)
    ψ₁_test_data = zeros(size(test_data, 1)+1, size(test_data, 2)+1, size(test_data, 3))
    ψ₁_test_data[1:end-1, 1:end-1, :] .= test_data
    ψ₁_test_data[1, 1, :] .= 0
    return ψ₁_test_data
end

function create_ψ₂_test_data(grid, region)
    ψ₂_test_data = create_test_data(grid, region; trailing_zeros=7)
    ψ₂_test_data[1, 1, :] .= 0
    return ψ₂_test_data
end

function create_ψ₂_test_data_with_one_halo(grid, region)
    test_data = create_test_data(grid, region; trailing_zeros=7)
    ψ₂_test_data = zeros(size(test_data, 1)+1, size(test_data, 2)+1, size(test_data, 3))
    ψ₂_test_data[1:end-1, 1:end-1, :] .= test_data
    ψ₂_test_data[1, 1, :] .= 0
    return ψ₂_test_data
end

"""
    same_longitude_at_poles!(grid_1, grid_2)

Change the longitude values in `grid_1` that correspond to points situated _exactly_
at the poles so that they match the corresponding longitude values of `grid_2`.
"""
function same_longitude_at_poles!(grid_1::ConformalCubedSphereGrid, grid_2::ConformalCubedSphereGrid)
    number_of_regions(grid_1) == number_of_regions(grid_2) || error("grid_1 and grid_2 must have same number of regions")

    for region in 1:number_of_regions(grid_1)
        grid_1[region].λᶠᶠᵃ[grid_2[region].φᶠᶠᵃ .== +90]= grid_2[region].λᶠᶠᵃ[grid_2[region].φᶠᶠᵃ .== +90]
        grid_1[region].λᶠᶠᵃ[grid_2[region].φᶠᶠᵃ .== -90]= grid_2[region].λᶠᶠᵃ[grid_2[region].φᶠᶠᵃ .== -90]
    end

    return nothing
end

"""
    zero_out_corner_halos!(array, N, H)

Zero out the values at the corner halo regions of the two-dimensional `array`.
It is expected that the interior of the offset `array` is `(Nx, Ny) = (N, N)` and
the halo region is `H` in both dimensions.
"""
function zero_out_corner_halos!(array, N, H)
    size(array) == (N+2H, N+2H)

    Nx = Ny = N
    Hx = Hy = H

    array[-Hx+1:0, -Hy+1:0] .= 0
    array[-Hx+1:0, Ny+1:Ny+Hy] .= 0
    array[Nx+1:Nx+Hx, -Hy+1:0] .= 0
    array[Nx+1:Nx+Hx, Ny+1:Ny+Hy] .= 0

    return nothing
end

function compare_grid_vars(var1, var2, N, H)
    zero_out_corner_halos!(var1, N, H)
    zero_out_corner_halos!(var2, N, H)
    return isapprox(var1, var2)
end

@testset "Testing conformal cubed sphere partitions..." begin
    for n = 1:4
        @test length(CubedSpherePartition(; R=n)) == 6n^2
    end
end

@testset "Uniform CubedSphereRegionalConnectivity and panel types" begin
    c1 = CubedSphereRegionalConnectivity(1, 2, East(), West())
    c2 = CubedSphereRegionalConnectivity(1, 3, North(), East(), ↺())
    c3 = CubedSphereRegionalConnectivity(2, 4, South(), West(), ↻())

    @test isbits(c1) && isbits(c2) && isbits(c3)
    @test typeof(c1) === typeof(c2) === typeof(c3) === CubedSphereRegionalConnectivity
    @test c1.rank === 1 && c1.from_rank === 2
    @test c1.side === East() && c1.from_side === West() && c1.rotation === nothing
    @test c2.side === North() && c2.from_side === East() && c2.rotation === ↺()
    @test c3.side === South() && c3.from_side === West() && c3.rotation === ↻()
    @test propertynames(c1) == (:rank, :from_rank, :side, :from_side, :rotation)
    @test occursin("no rotation", repr(c1))
    @test occursin("counter-clockwise rotation ↺", repr(c2))
    @test occursin("clockwise rotation ↻", repr(c3))

    for R in (1, 2)
        conn = CubedSphereConnectivity(CubedSpherePartition(; R))
        @test allequal(typeof, conn.connections.regional_objects)
        @test allequal(typeof, conn.rotations.regional_objects)
    end

    grid = ConformalCubedSphereGrid(CPU(), Float64; panel_size=(8, 8, 2), z=(0, 1), horizontal_direction_halo=2, z_halo=2)
    @test allequal(typeof, grid.region_grids.regional_objects)
    @test allequal(typeof, grid.connectivity.connections.regional_objects)
    @test allequal(typeof, grid.connectivity.rotations.regional_objects)

    c = CenterField(grid)
    u = XFaceField(grid)
    @test allequal(typeof, c.boundary_conditions.regional_objects)
    @test allequal(typeof, u.boundary_conditions.regional_objects)
    @test length(Base.uniontypes(only(Base.return_types(getregion, (typeof(c), Int))))) == 1
    @test length(Base.uniontypes(only(Base.return_types(getregion, (typeof(u), Int))))) == 1
end

@testset "Testing conformal cubed sphere grid from file" begin
    Nz = 1
    z = (-1, 0)

    cs32_filepath = datadep"cubed_sphere_32_grid/cubed_sphere_32_grid_with_4_halos.jld2"

    for panel in 1:6
        grid = ConformalCubedSpherePanelGrid(cs32_filepath; panel, Nz, z)
        @test grid isa OrthogonalSphericalShellGrid
    end

    @test eltype(ConformalCubedSphereGrid(cs32_filepath, CPU(), Float32; Nz, z)) == Float32

    for arch in archs
        @info "  Testing conformal cubed sphere grid from file [$(typeof(arch))]..."

        # Read cs32 grid from file.
        grid_cs32 = ConformalCubedSphereGrid(cs32_filepath, arch; Nz, z)

        radius = first(grid_cs32).radius
        Nx, Ny, Nz = size(grid_cs32)
        Hx, Hy, Hz = halo_size(grid_cs32)

        Nx !== Ny && error("Nx must be same as Ny")
        N = Nx
        Hx !== Hy && error("Hx must be same as Hy")
        H = Hy

        # Construct a ConformalCubedSphereGrid similar to cs32.
        grid = ConformalCubedSphereGrid(arch; z, panel_size=(Nx, Ny, Nz), radius,
                                        horizontal_direction_halo = Hx, z_halo = Hz)

        for panel in 1:6
            @allowscalar begin
                # Test only on cca and ffa; fca and cfa are all zeros on grid_cs32!
                # Only test interior points since halo regions are not filled for grid_cs32!

                @test compare_grid_vars(getregion(grid, panel).φᶜᶜᵃ, getregion(grid_cs32, panel).φᶜᶜᵃ, N, H)
                @test compare_grid_vars(getregion(grid, panel).λᶜᶜᵃ, getregion(grid_cs32, panel).λᶜᶜᵃ, N, H)

                # Before we test, make sure we don't consider +180 and -180 longitudes as being "different".
                getregion(grid, panel).λᶠᶠᵃ[getregion(grid, panel).λᶠᶠᵃ .≈ -180] .= 180

                # If poles are included, they have the same longitude.
                same_longitude_at_poles!(grid, grid_cs32)

                @test compare_grid_vars(getregion(grid, panel).φᶠᶠᵃ, getregion(grid_cs32, panel).φᶠᶠᵃ, N, H)
                @test compare_grid_vars(getregion(grid, panel).λᶠᶠᵃ, getregion(grid_cs32, panel).λᶠᶠᵃ, N, H)

                @test compare_grid_vars(getregion(grid, panel).φᶠᶠᵃ, getregion(grid_cs32, panel).φᶠᶠᵃ, N, H)
                @test compare_grid_vars(getregion(grid, panel).λᶠᶠᵃ, getregion(grid_cs32, panel).λᶠᶠᵃ, N, H)
            end
        end
    end
end

panel_sizes = ((8, 8, 1), (9, 9, 2))

@testset "Testing area metrics" begin
    for FT in float_types, arch in archs, panel_size in panel_sizes, non_uniform_conformal_mapping in (false, true)
        Nx, Ny, Nz = panel_size
        cm = non_uniform_conformal_mapping ? "non-uniform conformal mapping" : "uniform conformal mapping"

        @info "  Testing conformal cubed sphere grid [$FT, $(typeof(arch)), $cm]..."

        grid = ConformalCubedSphereGrid(arch, FT;
                                        panel_size, z = (0, 1), radius = 1, non_uniform_conformal_mapping)

        areaᶜᶜᵃ = areaᶠᶜᵃ = areaᶜᶠᵃ = areaᶠᶠᵃ = 0

        for region in 1:number_of_regions(grid)
            @allowscalar begin
                areaᶜᶜᵃ += sum(getregion(grid, region).Azᶜᶜᵃ[1:Nx, 1:Ny])
                areaᶠᶜᵃ += sum(getregion(grid, region).Azᶠᶜᵃ[1:Nx, 1:Ny])
                areaᶜᶠᵃ += sum(getregion(grid, region).Azᶜᶠᵃ[1:Nx, 1:Ny])
                areaᶠᶠᵃ += sum(getregion(grid, region).Azᶠᶠᵃ[1:Nx, 1:Ny])
            end
        end

        @test areaᶜᶜᵃ ≈ areaᶠᶜᵃ ≈ areaᶜᶠᵃ ≈ areaᶠᶠᵃ ≈ 4π * grid.radius^2
    end
end

@testset "Immersed conformal cubed sphere construction" begin
    for FT in float_types, arch in archs, non_uniform_conformal_mapping in (false, true)
        Nx, Ny, Nz = 9, 9, 9
        cm = non_uniform_conformal_mapping ? "non-uniform conformal mapping" : "uniform conformal mapping"

        @info "  Testing immersed conformal cubed sphere grid [$FT, $(typeof(arch)), $cm]..."

        underlying_grid = ConformalCubedSphereGrid(arch, FT;
                                                   panel_size = (Nx, Ny, Nz), z = (-1, 0), radius = 1,
                                                   non_uniform_conformal_mapping)
        @inline bottom(x, y) = ifelse(abs(y) < 30, - 2, 0)
        immersed_grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom); active_cells_map = true)

        # Test that the grid is constructed correctly.
        for panel in 1:6
            grid = getregion(immersed_grid, panel)

            if panel == 3 || panel == 6 # North and South panels should be completely immersed.
                @test isempty(grid.interior_active_cells)
            else # Other panels should have some active cells.
                @test !isempty(grid.interior_active_cells)
            end
        end
    end
end

@testset "Testing conformal cubed sphere fill halos for center fields such as tracers" begin
    for FT in float_types, arch in archs, non_uniform_conformal_mapping in (false, true)
        cm = non_uniform_conformal_mapping ? "non-uniform conformal mapping" : "uniform conformal mapping"
        @info "  Testing fill halos for center fields [$FT, $(typeof(arch)), $cm]..."

        Nx, Ny, Nz = 9, 9, 1

        underlying_grid = ConformalCubedSphereGrid(arch, FT;
                                                   panel_size = (Nx, Ny, Nz), z = (0, 1), radius = 1,
                                                   horizontal_direction_halo = 3, non_uniform_conformal_mapping)
        @inline bottom(x, y) = ifelse(abs(y) < 30, - 2, 0)
        immersed_grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom); active_cells_map = true)

        grids = (underlying_grid, immersed_grid)

        for grid in grids
            c = CenterField(grid)

            region = Iterate(1:6)
            @apply_regionally data = create_c_test_data(grid, region)
            set!(c, data)

            fill_halo_regions!(c)

            Hx, Hy, Hz = halo_size(grid)

            west_indices  = 1:Hx, 1:Ny
            south_indices = 1:Nx, 1:Hy
            east_indices  = Nx-Hx+1:Nx, 1:Ny
            north_indices = 1:Nx, Ny-Hy+1:Ny

            # Confirm that the tracer halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
            @allowscalar begin
                for panel in 1:6
                    west_panel = grid.connectivity.connections[panel].west.from_rank
                    east_panel = grid.connectivity.connections[panel].east.from_rank
                    south_panel = grid.connectivity.connections[panel].south.from_rank
                    north_panel = grid.connectivity.connections[panel].north.from_rank

                    if isodd(panel)
                        @test get_halo_data(getregion(c, panel), West())  == reverse(create_c_test_data(grid, west_panel)[north_indices...], dims=1)'
                        @test get_halo_data(getregion(c, panel), East())  ==         create_c_test_data(grid, east_panel)[west_indices...]
                        @test get_halo_data(getregion(c, panel), South()) ==         create_c_test_data(grid, south_panel)[north_indices...]
                        @test get_halo_data(getregion(c, panel), North()) == reverse(create_c_test_data(grid, north_panel)[west_indices...], dims=2)'
                    else
                        @test get_halo_data(getregion(c, panel), West())  ==         create_c_test_data(grid, west_panel)[east_indices...]
                        @test get_halo_data(getregion(c, panel), East())  == reverse(create_c_test_data(grid, east_panel)[south_indices...], dims=1)'
                        @test get_halo_data(getregion(c, panel), South()) == reverse(create_c_test_data(grid, south_panel)[east_indices...], dims=2)'
                        @test get_halo_data(getregion(c, panel), North()) ==         create_c_test_data(grid, north_panel)[south_indices...]
                    end
                end
            end # CUDA.@allowscalar
        end
    end
end

@testset "Testing conformal cubed sphere fill halos for face-face-any fields such as streamfunction" begin
    for FT in float_types, arch in archs, non_uniform_conformal_mapping in (false, true)
        cm = non_uniform_conformal_mapping ? "non-uniform conformal mapping" : "uniform conformal mapping"
        @info "  Testing fill halos for face-face-any fields [$FT, $(typeof(arch)), $cm]..."

        Nx, Ny, Nz = 9, 9, 1

        underlying_grid = ConformalCubedSphereGrid(arch, FT;
                                                   panel_size = (Nx, Ny, Nz), z = (0, 1), radius = 1,
                                                   horizontal_direction_halo = 3, non_uniform_conformal_mapping)
        @inline bottom(x, y) = ifelse(abs(y) < 30, - 2, 0)
        immersed_grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom); active_cells_map = true)

        grids = (underlying_grid, immersed_grid)

        for grid in grids
            ψ = Field{Face, Face, Center}(grid)

            region = Iterate(1:6)
            @apply_regionally data = create_ψ_test_data(grid, region)
            set!(ψ, data)

            fill_halo_regions!(ψ)

            Hx, Hy, Hz = halo_size(grid)

            west_indices  = get_boundary_indices(Nx, Ny, Hx, Hy, West();  operation=nothing, index=:all) # (1:Hx, 1:Ny)
            east_indices  = get_boundary_indices(Nx, Ny, Hx, Hy, East();  operation=nothing, index=:all) # (Nx-Hx+1:Nx, 1:Ny)
            south_indices = get_boundary_indices(Nx, Ny, Hx, Hy, South(); operation=nothing, index=:all) # (1:Nx, 1:Hy)
            north_indices = get_boundary_indices(Nx, Ny, Hx, Hy, North(); operation=nothing, index=:all) # (1:Nx, Ny-Hy+1:Ny)

            west_indices_first  = get_boundary_indices(Nx, Ny, Hx, Hy, West();  operation=:endpoint, index=:first) # (1:Hx, 1)
            east_indices_first  = get_boundary_indices(Nx, Ny, Hx, Hy, East();  operation=:endpoint, index=:first) # (Nx-Hx+1:Nx, 1)
            south_indices_first = get_boundary_indices(Nx, Ny, Hx, Hy, South(); operation=:endpoint, index=:first) # (1, 1:Hy)
            north_indices_first = get_boundary_indices(Nx, Ny, Hx, Hy, North(); operation=:endpoint, index=:first) # (1, Ny-Hy+1:Ny)

            west_indices_first_shifted_east = first(west_indices_first[1]) + 1 : last(west_indices_first[1]) + 1, west_indices_first[2] # (2:Hx+1, 1)
            east_indices_first_shifted_east = first(east_indices_first[1]) + 1 : last(east_indices_first[1]) + 1, east_indices_first[2] # (Nx-Hx+2:Nx+1, 1)
            north_indices_first_shifted_north = north_indices_first[1], first(north_indices_first[2]) + 1 : last(north_indices_first[2]) + 1 # (1, Ny-Hy+2:Ny+1)
            south_indices_first_shifted_north = south_indices_first[1], first(south_indices_first[2]) + 1 : last(south_indices_first[2]) + 1 # (1, 2:Hy+1)

            west_indices_subset_skip_first_index  = get_boundary_indices(Nx, Ny, Hx, Hy, West();  operation=:subset, index=:first) # (1:Hx, 2:Ny)
            east_indices_subset_skip_first_index  = get_boundary_indices(Nx, Ny, Hx, Hy, East();  operation=:subset, index=:first) # (Nx-Hx+1:Nx, 2:Ny)
            south_indices_subset_skip_first_index = get_boundary_indices(Nx, Ny, Hx, Hy, South(); operation=:subset, index=:first) # (2:Nx, 1:Hy)
            north_indices_subset_skip_first_index = get_boundary_indices(Nx, Ny, Hx, Hy, North(); operation=:subset, index=:first) # (2:Nx, Ny-Hy+1:Ny)

            @allowscalar begin
                for panel in 1:6
                    west_panel = grid.connectivity.connections[panel].west.from_rank
                    east_panel = grid.connectivity.connections[panel].east.from_rank
                    south_panel = grid.connectivity.connections[panel].south.from_rank
                    north_panel = grid.connectivity.connections[panel].north.from_rank

                    if isodd(panel)
                        # Trivial halo checks
                        @test get_halo_data(getregion(ψ, panel), East())  ==         create_ψ_test_data(grid, east_panel)[west_indices...]
                        @test get_halo_data(getregion(ψ, panel), South()) ==         create_ψ_test_data(grid, south_panel)[north_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(ψ, panel), West();
                                            operation=:endpoint,
                                            index=:first)                 ==         create_ψ_test_data(grid, south_panel)[north_indices_first...]
                        @test get_halo_data(getregion(ψ, panel), West();
                                            operation=:subset,
                                            index=:first)                 == reverse(create_ψ_test_data(grid, west_panel)[north_indices_subset_skip_first_index...], dims=1)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(ψ, panel), West();
                                            operation=:endpoint,
                                            index=:after_last)            ==         create_ψ_test_data(grid, west_panel)[north_indices_first...]
                        @test get_halo_data(getregion(ψ, panel), East();
                                            operation=:endpoint,
                                            index=:after_last)            ==         create_ψ_test_data(grid, north_panel)[west_indices_first...]
                        @test get_halo_data(getregion(ψ, panel), South();
                                            operation=:endpoint,
                                            index=:after_last)            == reverse(create_ψ_test_data(grid, east_panel)[west_indices_first_shifted_east...])
                        @test get_halo_data(getregion(ψ, panel), North();
                                            operation=:endpoint,
                                            index=:first)                 == reverse(create_ψ_test_data_with_one_halo(grid, west_panel)[north_indices_first_shifted_north...])
                        @test get_halo_data(getregion(ψ, panel), North();
                                            operation=:subset,
                                            index=:first)                 == reverse(create_ψ_test_data(grid, north_panel)[west_indices_subset_skip_first_index...], dims=2)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(ψ, panel), North();
                                            operation=:endpoint,
                                            index=:after_last)            ==         create_ψ_test_data(grid, north_panel)[west_indices_first...]
                    else
                        # Trivial halo checks
                        @test get_halo_data(getregion(ψ, panel), West())  ==         create_ψ_test_data(grid, west_panel)[east_indices...]
                        @test get_halo_data(getregion(ψ, panel), North()) ==         create_ψ_test_data(grid, north_panel)[south_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(ψ, panel), West();
                                            operation=:endpoint,
                                            index=:after_last)            == reverse(create_ψ_test_data(grid, north_panel)[south_indices_first_shifted_north...])
                        @test get_halo_data(getregion(ψ, panel), East();
                                            operation=:endpoint,
                                            index=:first)                 == reverse(create_ψ_test_data_with_one_halo(grid, south_panel)[east_indices_first_shifted_east...])
                        @test get_halo_data(getregion(ψ, panel), East();
                                            operation=:subset,
                                            index=:first)                 == reverse(create_ψ_test_data(grid, east_panel)[south_indices_subset_skip_first_index...], dims=1)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(ψ, panel), East();
                                            operation=:endpoint,
                                            index=:after_last)            ==         create_ψ_test_data(grid, east_panel)[south_indices_first...]
                        @test get_halo_data(getregion(ψ, panel), South();
                                            operation=:endpoint,
                                            index=:first)                 ==         create_ψ_test_data(grid, west_panel)[east_indices_first...]
                        @test get_halo_data(getregion(ψ, panel), South();
                                            operation=:subset,
                                            index=:first)                 == reverse(create_ψ_test_data(grid, south_panel)[east_indices_subset_skip_first_index...], dims=2)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(ψ, panel), South();
                                            operation=:endpoint,
                                            index=:after_last)            ==         create_ψ_test_data(grid, south_panel)[east_indices_first...]
                        @test get_halo_data(getregion(ψ, panel), North();
                                            operation=:endpoint,
                                            index=:after_last)            ==         create_ψ_test_data(grid, east_panel)[south_indices_first...]
                    end
                end
            end # CUDA.@allowscalar
        end
    end
end

@testset "Testing conformal cubed sphere fill halos for center-center field pairs such as (Δxᶜᶜᵃ, Δyᶜᶜᵃ)" begin
    for FT in float_types, arch in archs, non_uniform_conformal_mapping in (false, true)
        cm = non_uniform_conformal_mapping ? "non-uniform conformal mapping" : "uniform conformal mapping"
        @info "  Testing fill halos for center-center field pairs [$FT, $(typeof(arch)), $cm]..."

        Nx, Ny, Nz = 9, 9, 1

        underlying_grid = ConformalCubedSphereGrid(arch, FT;
                                                   panel_size = (Nx, Ny, Nz), z = (0, 1), radius = 1,
                                                   horizontal_direction_halo = 3, non_uniform_conformal_mapping)
        @inline bottom(x, y) = ifelse(abs(y) < 30, - 2, 0)
        immersed_grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom); active_cells_map = true)

        grids = (underlying_grid, immersed_grid)

        for grid in grids
            c₁ = CenterField(grid)
            c₂ = CenterField(grid)

            region = Iterate(1:6)
            @apply_regionally c₁_data = create_c₁_test_data(grid, region)
            @apply_regionally c₂_data = create_c₂_test_data(grid, region)
            set!(c₁, c₁_data)
            set!(c₂, c₂_data)

            fill_halo_regions!((c₁, c₂))

            Hx, Hy, Hz = halo_size(grid)

            west_indices  = 1:Hx, 1:Ny
            south_indices = 1:Nx, 1:Hy
            east_indices  = Nx-Hx+1:Nx, 1:Ny
            north_indices = 1:Nx, Ny-Hy+1:Ny

            @allowscalar begin
                for panel in 1:6
                    west_panel = grid.connectivity.connections[panel].west.from_rank
                    east_panel = grid.connectivity.connections[panel].east.from_rank
                    south_panel = grid.connectivity.connections[panel].south.from_rank
                    north_panel = grid.connectivity.connections[panel].north.from_rank

                    if isodd(panel)
                        # Confirm that the c₁ halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
                        #
                        # Trivial halo checks
                        @test get_halo_data(getregion(c₁, panel), East())  ==           create_c₁_test_data(grid, east_panel)[west_indices...]
                        @test get_halo_data(getregion(c₁, panel), South()) ==           create_c₁_test_data(grid, south_panel)[north_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(c₁, panel), West())  ==   reverse(create_c₂_test_data(grid, west_panel)[north_indices...], dims=1)'
                        @test get_halo_data(getregion(c₁, panel), North()) == - reverse(create_c₂_test_data(grid, north_panel)[west_indices...], dims=2)'

                        # Confirm that the c₂ halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
                        #
                        # Trivial halo checks
                        @test get_halo_data(getregion(c₂, panel), East())  ==           create_c₂_test_data(grid, east_panel)[west_indices...]
                        @test get_halo_data(getregion(c₂, panel), South()) ==           create_c₂_test_data(grid, south_panel)[north_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(c₂, panel), West())  == - reverse(create_c₁_test_data(grid, west_panel)[north_indices...], dims=1)'
                        @test get_halo_data(getregion(c₂, panel), North()) ==   reverse(create_c₁_test_data(grid, north_panel)[west_indices...], dims=2)'
                    else
                        # Confirm that the c₁ halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
                        #
                        # Trivial halo checks
                        @test get_halo_data(getregion(c₁, panel), West())  ==           create_c₁_test_data(grid, west_panel)[east_indices...]
                        @test get_halo_data(getregion(c₁, panel), North()) ==           create_c₁_test_data(grid, north_panel)[south_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(c₁, panel), East())  ==   reverse(create_c₂_test_data(grid, east_panel)[south_indices...], dims=1)'
                        @test get_halo_data(getregion(c₁, panel), South()) == - reverse(create_c₂_test_data(grid, south_panel)[east_indices...], dims=2)'

                        # Confirm that the c₂ halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
                        #
                        # Trivial halo checks
                        @test get_halo_data(getregion(c₂, panel), West())  ==           create_c₂_test_data(grid, west_panel)[east_indices...]
                        @test get_halo_data(getregion(c₂, panel), North()) ==           create_c₂_test_data(grid, north_panel)[south_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(c₂, panel), East())  == - reverse(create_c₁_test_data(grid, east_panel)[south_indices...], dims=1)'
                        @test get_halo_data(getregion(c₂, panel), South()) ==   reverse(create_c₁_test_data(grid, south_panel)[east_indices...], dims=2)'
                    end
                end
            end # CUDA.@allowscalar
        end
    end
end

@testset "Testing conformal cubed sphere fill halos for face-center and center-face field pairs such as horizontal velocities" begin
    for FT in float_types, arch in archs, non_uniform_conformal_mapping in (false, true)
        cm = non_uniform_conformal_mapping ? "non-uniform conformal mapping" : "uniform conformal mapping"
        @info "  Testing fill halos for face-center and center-face field pairs [$FT, $(typeof(arch)), $cm]..."

        Nx, Ny, Nz = 9, 9, 1

        underlying_grid = ConformalCubedSphereGrid(arch, FT;
                                                   panel_size = (Nx, Ny, Nz), z = (0, 1), radius = 1,
                                                   horizontal_direction_halo = 3, non_uniform_conformal_mapping)
        @inline bottom(x, y) = ifelse(abs(y) < 30, - 2, 0)
        immersed_grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom); active_cells_map = true)

        grids = (underlying_grid, immersed_grid)

        for grid in grids
            u = XFaceField(grid)
            v = YFaceField(grid)

            region = Iterate(1:6)
            @apply_regionally u_data = create_u_test_data(grid, region)
            @apply_regionally v_data = create_v_test_data(grid, region)
            set!(u, u_data)
            set!(v, v_data)

            fill_halo_regions!((u, v))

            Hx, Hy, Hz = halo_size(grid)

            west_indices  = get_boundary_indices(Nx, Ny, Hx, Hy, West();  operation=nothing, index=:all) # (1:Hx, 1:Ny)
            east_indices  = get_boundary_indices(Nx, Ny, Hx, Hy, East();  operation=nothing, index=:all) # (Nx-Hx+1:Nx, 1:Ny)
            south_indices = get_boundary_indices(Nx, Ny, Hx, Hy, South(); operation=nothing, index=:all) # (1:Nx, 1:Hy)
            north_indices = get_boundary_indices(Nx, Ny, Hx, Hy, North(); operation=nothing, index=:all) # (1:Nx, Ny-Hy+1:Ny)

            west_indices_first  = get_boundary_indices(Nx, Ny, Hx, Hy, West();  operation=:endpoint, index=:first) # (1:Hx, 1)
            east_indices_first  = get_boundary_indices(Nx, Ny, Hx, Hy, East();  operation=:endpoint, index=:first) # (Nx-Hx+1:Nx, 1)
            south_indices_first = get_boundary_indices(Nx, Ny, Hx, Hy, South(); operation=:endpoint, index=:first) # (1, 1:Hy)
            north_indices_first = get_boundary_indices(Nx, Ny, Hx, Hy, North(); operation=:endpoint, index=:first) # (1, Ny-Hy+1:Ny)

            west_indices_subset_skip_first_index  = get_boundary_indices(Nx, Ny, Hx, Hy, West();  operation=:subset, index=:first) # (1:Hx, 2:Ny)
            east_indices_subset_skip_first_index  = get_boundary_indices(Nx, Ny, Hx, Hy, East();  operation=:subset, index=:first) # (Nx-Hx+1:Nx, 2:Ny)
            south_indices_subset_skip_first_index = get_boundary_indices(Nx, Ny, Hx, Hy, South(); operation=:subset, index=:first) # (2:Nx, 1:Hy)
            north_indices_subset_skip_first_index = get_boundary_indices(Nx, Ny, Hx, Hy, North(); operation=:subset, index=:first) # (2:Nx, Ny-Hy+1:Ny)

            @allowscalar begin
                for panel in 1:6
                    west_panel = grid.connectivity.connections[panel].west.from_rank
                    east_panel = grid.connectivity.connections[panel].east.from_rank
                    south_panel = grid.connectivity.connections[panel].south.from_rank
                    north_panel = grid.connectivity.connections[panel].north.from_rank

                    if isodd(panel)
                        # Confirm that the zonal velocity halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
                        #
                        # Trivial halo checks
                        @test get_halo_data(getregion(u, panel), East())  ==           create_u_test_data(grid, east_panel)[west_indices...]
                        @test get_halo_data(getregion(u, panel), South()) ==           create_u_test_data(grid, south_panel)[north_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(u, panel), West())  ==   reverse(create_v_test_data(grid, west_panel)[north_indices...], dims=1)'
                        @test get_halo_data(getregion(u, panel), South();
                                            operation=:endpoint,
                                            index=:after_last)            ==   reverse(create_v_test_data(grid, east_panel)[west_indices_first...])
                        @test get_halo_data(getregion(u, panel), North();
                                            operation=:endpoint,
                                            index=:first)                 == - reverse(create_u_test_data(grid, west_panel)[north_indices_first...])
                        @test get_halo_data(getregion(u, panel), North();
                                            operation=:subset,
                                            index=:first)                 == - reverse(create_v_test_data(grid, north_panel)[west_indices_subset_skip_first_index...], dims=2)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(u, panel), North();
                                            operation=:endpoint,
                                            index=:after_last)            ==         - create_v_test_data(grid, north_panel)[west_indices_first...]

                        # Confirm that the meridional velocity halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
                        #
                        # Trivial halo checks
                        @test get_halo_data(getregion(v, panel), East())  ==           create_v_test_data(grid, east_panel)[west_indices...]
                        @test get_halo_data(getregion(v, panel), South()) ==           create_v_test_data(grid, south_panel)[north_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(v, panel), West();
                                            operation=:endpoint,
                                            index=:first)                 ==         - create_u_test_data(grid, south_panel)[north_indices_first...]
                        @test get_halo_data(getregion(v, panel), West();
                                            operation=:subset,
                                            index=:first)                 == - reverse(create_u_test_data(grid, west_panel)[north_indices_subset_skip_first_index...], dims=1)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(v, panel), West();
                                            operation=:endpoint,
                                            index=:after_last)            ==         - create_u_test_data(grid, west_panel)[north_indices_first...]
                        @test get_halo_data(getregion(v, panel), East();
                                            operation=:endpoint,
                                            index=:after_last)            ==           create_v_test_data(grid, north_panel)[west_indices_first...]
                        @test get_halo_data(getregion(v, panel), North()) ==   reverse(create_u_test_data(grid, north_panel)[west_indices...], dims=2)'
                    else
                        # Confirm that the zonal velocity halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
                        #
                        # Trivial halo checks
                        @test get_halo_data(getregion(u, panel), West())  ==           create_u_test_data(grid, west_panel)[east_indices...]
                        @test get_halo_data(getregion(u, panel), North()) ==           create_u_test_data(grid, north_panel)[south_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(u, panel), East())  ==   reverse(create_v_test_data(grid, east_panel)[south_indices...], dims=1)'
                        @test get_halo_data(getregion(u, panel), South();
                                            operation=:endpoint,
                                            index=:first)                 ==         - create_v_test_data(grid, west_panel)[east_indices_first...]
                        @test get_halo_data(getregion(u, panel), South();
                                            operation=:subset,
                                            index=:first)                 == - reverse(create_v_test_data(grid, south_panel)[east_indices_subset_skip_first_index...], dims=2)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(u, panel), South();
                                            operation=:endpoint,
                                            index=:after_last)            ==         - create_v_test_data(grid, south_panel)[east_indices_first...]
                        @test get_halo_data(getregion(u, panel), North();
                                            operation = :endpoint,
                                            index=:after_last)            ==           create_u_test_data(grid, east_panel)[south_indices_first...]

                        # Confirm that the meridional velocity halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
                        #
                        # Trivial halo checks
                        @test get_halo_data(getregion(v, panel), West())  ==           create_v_test_data(grid, west_panel)[east_indices...]
                        @test get_halo_data(getregion(v, panel), South()) ==   reverse(create_u_test_data(grid, south_panel)[east_indices...], dims=2)'
                        @test get_halo_data(getregion(v, panel), North()) ==           create_v_test_data(grid, north_panel)[south_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(v, panel), West();
                                            operation=:endpoint,
                                            index=:after_last)            ==   reverse(create_u_test_data(grid, north_panel)[south_indices_first...])
                        @test get_halo_data(getregion(v, panel), East();
                                            operation=:endpoint,
                                            index=:first)                 == - reverse(create_v_test_data(grid, south_panel)[east_indices_first...])
                        @test get_halo_data(getregion(v, panel), East();
                                            operation=:subset,
                                            index=:first)                 == - reverse(create_u_test_data(grid, east_panel)[south_indices_subset_skip_first_index...], dims=1)'
                        # The index appearing on the LHS above is the index to be skipped.
                    end
                end
            end # CUDA.@allowscalar
        end
    end
end

@testset "Testing conformal cubed sphere fill halos for face-face-any field pairs such as (Δxᶠᶠᵃ, Δyᶠᶠᵃ)" begin
    for FT in float_types, arch in archs, non_uniform_conformal_mapping in (false, true)
        cm = non_uniform_conformal_mapping ? "non-uniform conformal mapping" : "uniform conformal mapping"
        @info "  Testing fill halos for face-face-any field pairs [$FT, $(typeof(arch)), $cm]..."

        Nx, Ny, Nz = 9, 9, 1

        underlying_grid = ConformalCubedSphereGrid(arch, FT;
                                                   panel_size = (Nx, Ny, Nz), z = (0, 1), radius = 1,
                                                   horizontal_direction_halo = 3, non_uniform_conformal_mapping)
        @inline bottom(x, y) = ifelse(abs(y) < 30, - 2, 0)
        immersed_grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom); active_cells_map = true)

        grids = (underlying_grid, immersed_grid)

        for grid in grids
            ψ₁ = Field{Face, Face, Center}(grid)
            ψ₂ = Field{Face, Face, Center}(grid)

            region = Iterate(1:6)
            @apply_regionally ψ₁_data = create_ψ₁_test_data(grid, region)
            @apply_regionally ψ₂_data = create_ψ₂_test_data(grid, region)
            set!(ψ₁, ψ₁_data)
            set!(ψ₂, ψ₂_data)

            fill_halo_regions!((ψ₁, ψ₂))

            Hx, Hy, Hz = halo_size(grid)

            west_indices  = get_boundary_indices(Nx, Ny, Hx, Hy, West();  operation=nothing, index=:all) # (1:Hx, 1:Ny)
            east_indices  = get_boundary_indices(Nx, Ny, Hx, Hy, East();  operation=nothing, index=:all) # (Nx-Hx+1:Nx, 1:Ny)
            south_indices = get_boundary_indices(Nx, Ny, Hx, Hy, South(); operation=nothing, index=:all) # (1:Nx, 1:Hy)
            north_indices = get_boundary_indices(Nx, Ny, Hx, Hy, North(); operation=nothing, index=:all) # (1:Nx, Ny-Hy+1:Ny)

            west_indices_first  = get_boundary_indices(Nx, Ny, Hx, Hy, West();  operation=:endpoint, index=:first) # (1:Hx, 1)
            east_indices_first  = get_boundary_indices(Nx, Ny, Hx, Hy, East();  operation=:endpoint, index=:first) # (Nx-Hx+1:Nx, 1)
            south_indices_first = get_boundary_indices(Nx, Ny, Hx, Hy, South(); operation=:endpoint, index=:first) # (1, 1:Hy)
            north_indices_first = get_boundary_indices(Nx, Ny, Hx, Hy, North(); operation=:endpoint, index=:first) # (1, Ny-Hy+1:Ny)

            west_indices_first_shifted_east = first(west_indices_first[1]) + 1 : last(west_indices_first[1]) + 1, west_indices_first[2] # (2:Hx+1, 1)
            east_indices_first_shifted_east = first(east_indices_first[1]) + 1 : last(east_indices_first[1]) + 1, east_indices_first[2] # (Nx-Hx+2:Nx+1, 1)
            north_indices_first_shifted_north = north_indices_first[1], first(north_indices_first[2]) + 1 : last(north_indices_first[2]) + 1 # (1, Ny-Hy+2:Ny+1)
            south_indices_first_shifted_north = south_indices_first[1], first(south_indices_first[2]) + 1 : last(south_indices_first[2]) + 1 # (1, 2:Hy+1)

            west_indices_subset_skip_first_index  = get_boundary_indices(Nx, Ny, Hx, Hy, West();  operation=:subset, index=:first) # (1:Hx, 2:Ny)
            east_indices_subset_skip_first_index  = get_boundary_indices(Nx, Ny, Hx, Hy, East();  operation=:subset, index=:first) # (Nx-Hx+1:Nx, 2:Ny)
            south_indices_subset_skip_first_index = get_boundary_indices(Nx, Ny, Hx, Hy, South(); operation=:subset, index=:first) # (2:Nx, 1:Hy)
            north_indices_subset_skip_first_index = get_boundary_indices(Nx, Ny, Hx, Hy, North(); operation=:subset, index=:first) # (2:Nx, Ny-Hy+1:Ny)

            @allowscalar begin
                for panel in 1:6
                    west_panel = grid.connectivity.connections[panel].west.from_rank
                    east_panel = grid.connectivity.connections[panel].east.from_rank
                    south_panel = grid.connectivity.connections[panel].south.from_rank
                    north_panel = grid.connectivity.connections[panel].north.from_rank

                    if isodd(panel)
                        # Confirm that the ψ₁ halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
                        #
                        # Trivial halo checks
                        @test get_halo_data(getregion(ψ₁, panel), East())  ==           create_ψ₁_test_data(grid, east_panel)[west_indices...]
                        @test get_halo_data(getregion(ψ₁, panel), South()) ==           create_ψ₁_test_data(grid, south_panel)[north_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(ψ₁, panel), West();
                                            operation=:endpoint,
                                            index=:first)                  ==           create_ψ₂_test_data(grid, south_panel)[north_indices_first...]
                        @test get_halo_data(getregion(ψ₁, panel), West();
                                            operation=:subset,
                                            index=:first)                  ==   reverse(create_ψ₂_test_data(grid, west_panel)[north_indices_subset_skip_first_index...], dims=1)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(ψ₁, panel), West();
                                            operation=:endpoint,
                                            index=:after_last)             ==           create_ψ₂_test_data(grid, west_panel)[north_indices_first...]
                        @test get_halo_data(getregion(ψ₁, panel), East();
                                            operation=:endpoint,
                                            index=:after_last)             ==           create_ψ₁_test_data(grid, north_panel)[west_indices_first...]
                        @test get_halo_data(getregion(ψ₁, panel), South();
                                            operation=:endpoint,
                                            index=:after_last)             ==   reverse(create_ψ₂_test_data(grid, east_panel)[west_indices_first_shifted_east...])
                        @test get_halo_data(getregion(ψ₁, panel), North();
                                            operation=:endpoint,
                                            index=:first)                  == - reverse(create_ψ₁_test_data_with_one_halo(grid, west_panel)[north_indices_first_shifted_north...])
                        @test get_halo_data(getregion(ψ₁, panel), North();
                                            operation=:subset,
                                            index=:first)                  == - reverse(create_ψ₂_test_data(grid, north_panel)[west_indices_subset_skip_first_index...], dims=2)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(ψ₁, panel), North();
                                            operation=:endpoint,
                                            index=:after_last)             ==         - create_ψ₂_test_data(grid, north_panel)[west_indices_first...]

                        # Confirm that the ψ₂ halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
                        #
                        # Trivial halo checks
                        @test get_halo_data(getregion(ψ₂, panel), East())  ==           create_ψ₂_test_data(grid, east_panel)[west_indices...]
                        @test get_halo_data(getregion(ψ₂, panel), South()) ==           create_ψ₂_test_data(grid, south_panel)[north_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(ψ₂, panel), West();
                                            operation=:endpoint,
                                            index=:first)                  ==         - create_ψ₁_test_data(grid, south_panel)[north_indices_first...]
                        @test get_halo_data(getregion(ψ₂, panel), West();
                                            operation=:subset,
                                            index=:first)                  == - reverse(create_ψ₁_test_data(grid, west_panel)[north_indices_subset_skip_first_index...], dims=1)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(ψ₂, panel), West();
                                            operation=:endpoint,
                                            index=:after_last)             ==         - create_ψ₁_test_data(grid, west_panel)[north_indices_first...]
                        @test get_halo_data(getregion(ψ₂, panel), East();
                                            operation=:endpoint,
                                            index=:after_last)             ==           create_ψ₂_test_data(grid, north_panel)[west_indices_first...]
                        @test get_halo_data(getregion(ψ₂, panel), South();
                                            operation=:endpoint,
                                            index=:after_last)             == - reverse(create_ψ₁_test_data(grid, east_panel)[west_indices_first_shifted_east...])
                        @test get_halo_data(getregion(ψ₂, panel), North();
                                            operation=:endpoint,
                                            index=:first)                  == - reverse(create_ψ₂_test_data_with_one_halo(grid, west_panel)[north_indices_first_shifted_north...])
                        @test get_halo_data(getregion(ψ₂, panel), North();
                                            operation=:subset,
                                            index=:first)                  ==   reverse(create_ψ₁_test_data(grid, north_panel)[west_indices_subset_skip_first_index...], dims=2)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(ψ₂, panel), North();
                                            operation=:endpoint,
                                            index=:after_last)             ==           create_ψ₁_test_data(grid, north_panel)[west_indices_first...]
                    else
                        # Confirm that the ψ₁ halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
                        #
                        # Trivial halo checks
                        @test get_halo_data(getregion(ψ₁, panel), West())  ==           create_ψ₁_test_data(grid, west_panel)[east_indices...]
                        @test get_halo_data(getregion(ψ₁, panel), North()) ==           create_ψ₁_test_data(grid, north_panel)[south_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(ψ₁, panel), West();
                                            operation=:endpoint,
                                            index=:after_last)             == - reverse(create_ψ₂_test_data(grid, north_panel)[south_indices_first_shifted_north...])
                        @test get_halo_data(getregion(ψ₁, panel), East();
                                            operation=:endpoint,
                                            index=:first)                  == - reverse(create_ψ₁_test_data_with_one_halo(grid, south_panel)[east_indices_first_shifted_east...])
                        @test get_halo_data(getregion(ψ₁, panel), East();
                                            operation=:subset,
                                            index=:first)                  ==   reverse(create_ψ₂_test_data(grid, east_panel)[south_indices_subset_skip_first_index...], dims=1)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(ψ₁, panel), East();
                                            operation=:endpoint,
                                            index=:after_last)             ==           create_ψ₂_test_data(grid, east_panel)[south_indices_first...]
                        @test get_halo_data(getregion(ψ₁, panel), South();
                                            operation=:endpoint,
                                            index=:first)                  ==         - create_ψ₂_test_data(grid, west_panel)[east_indices_first...]
                        @test get_halo_data(getregion(ψ₁, panel), South();
                                            operation=:subset,
                                            index=:first)                  == - reverse(create_ψ₂_test_data(grid, south_panel)[east_indices_subset_skip_first_index...], dims=2)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(ψ₁, panel), South();
                                            operation=:endpoint,
                                            index=:after_last)             ==         - create_ψ₂_test_data(grid, south_panel)[east_indices_first...]
                        @test get_halo_data(getregion(ψ₁, panel), North();
                                            operation=:endpoint,
                                            index=:after_last)             ==           create_ψ₁_test_data(grid, east_panel)[south_indices_first...]

                        # Confirm that the ψ₂ halos were filled according to connectivity described at ConformalCubedSphereGrid docstring.
                        #
                        # Trivial halo checks
                        @test get_halo_data(getregion(ψ₂, panel), West())  ==           create_ψ₂_test_data(grid, west_panel)[east_indices...]
                        @test get_halo_data(getregion(ψ₂, panel), North()) ==           create_ψ₂_test_data(grid, north_panel)[south_indices...]
                        #
                        # Non-trivial halo checks
                        @test get_halo_data(getregion(ψ₂, panel), West();
                                            operation=:endpoint,
                                            index=:after_last)             ==   reverse(create_ψ₁_test_data(grid, north_panel)[south_indices_first_shifted_north...])
                        @test get_halo_data(getregion(ψ₂, panel), East();
                                            operation=:endpoint,
                                            index=:first)                  == - reverse(create_ψ₂_test_data_with_one_halo(grid, south_panel)[east_indices_first_shifted_east...])
                        @test get_halo_data(getregion(ψ₂, panel), East();
                                            operation=:subset,
                                            index=:first)                  == - reverse(create_ψ₁_test_data(grid, east_panel)[south_indices_subset_skip_first_index...], dims=1)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(ψ₂, panel), East();
                                            operation=:endpoint,
                                            index=:after_last)             ==         - create_ψ₁_test_data(grid, east_panel)[south_indices_first...]
                        @test get_halo_data(getregion(ψ₂, panel), South();
                                            operation=:endpoint,
                                            index=:first)                  ==           create_ψ₁_test_data(grid, west_panel)[east_indices_first...]
                        @test get_halo_data(getregion(ψ₂, panel), South();
                                            operation=:subset,
                                            index=:first)                  ==   reverse(create_ψ₁_test_data(grid, south_panel)[east_indices_subset_skip_first_index...], dims=2)'
                        # The index appearing on the LHS above is the index to be skipped.
                        @test get_halo_data(getregion(ψ₂, panel), South();
                                            operation=:endpoint,
                                            index=:after_last)             ==           create_ψ₁_test_data(grid, south_panel)[east_indices_first...]
                        @test get_halo_data(getregion(ψ₂, panel), North();
                                            operation=:endpoint,
                                            index=:after_last)             ==           create_ψ₂_test_data(grid, east_panel)[south_indices_first...]
                    end
                end
            end # CUDA.@allowscalar
        end
    end
end

@kernel function _interpolate_to_face_center!(grid, ηᶠᶜᵃ, η)
    i, j, k = @index(Global, NTuple)
    ηᶠᶜᵃ[i, j, k] = ℑxᶠᵃᵃ(i, j, k, grid, η)
end

@kernel function _interpolate_to_face_center!(grid, ηᶠᶜᵃ, f, η)
    i, j, k = @index(Global, NTuple)
    ηᶠᶜᵃ[i, j, k] = ℑxᶠᵃᵃ(i, j, k, grid, f, η)
end

@kernel function _interpolate_to_center_face!(grid, ηᶜᶠᵃ, η)
    i, j, k = @index(Global, NTuple)
    ηᶜᶠᵃ[i, j, k] = ℑyᵃᶠᵃ(i, j, k, grid, η)
end

@kernel function _interpolate_to_center_face!(grid, ηᶜᶠᵃ, f, η)
    i, j, k = @index(Global, NTuple)
    ηᶜᶠᵃ[i, j, k] = ℑyᵃᶠᵃ(i, j, k, grid, f, η)
end

@kernel function _difference_face_center!(grid, δf, f, η)
    i, j, k = @index(Global, NTuple)
    δf[i, j, k] = δxTᶠᵃᵃ(i, j, k, grid, f, η)
end

@kernel function _difference_center_face!(grid, δf, f, η)
    i, j, k = @index(Global, NTuple)
    δf[i, j, k] = δyTᵃᶠᵃ(i, j, k, grid, f, η)
end

@testset "Testing interpolation and derivative operators on cubed sphere grids" begin
    for FT in float_types, arch in archs, non_uniform_conformal_mapping in (false, true)
        cm = non_uniform_conformal_mapping ? "non-uniform conformal mapping" : "uniform conformal mapping"
        @info "  Testing interpolation and derivative operators [$FT, $(typeof(arch)), $cm]..."

        Nx, Ny, Nz = 9, 9, 2
        grid = ConformalCubedSphereGrid(arch, FT;
                                        panel_size = (Nx, Ny, Nz), z = (0, 1), radius = 1,
                                        horizontal_direction_halo = 3, non_uniform_conformal_mapping)
        Hx, Hy, Hz = halo_size(grid)

        η = CenterField(grid)
        set!(η, -1)
        fill_halo_regions!(η)

        ηᶠᶜᵃ  = Field{Face, Center, Center}(grid)
        ηᶜᶠᵃ  = Field{Center, Face, Center}(grid)
        fηᶠᶜᵃ = Field{Face, Center, Center}(grid)
        fηᶜᶠᵃ = Field{Center, Face, Center}(grid)
        δηᶠᶜᵃ = Field{Face, Center, Center}(grid)
        δηᶜᶠᵃ = Field{Center, Face, Center}(grid)

        @inline η★(i, j, k, grid, η) = @inbounds η[i, j, k]

        kernel_parameters = KernelParameters((Nx+2Hx-1, Ny+2Hy, Nz+2Hz), (-Hx+1, -Hy, -Hz))
        @apply_regionally launch!(arch, grid, kernel_parameters, _interpolate_to_face_center!, grid, ηᶠᶜᵃ, η)
        @apply_regionally launch!(arch, grid, kernel_parameters, _interpolate_to_face_center!, grid, fηᶠᶜᵃ, η★, η)
        @apply_regionally launch!(arch, grid, kernel_parameters, _difference_face_center!, grid, δηᶠᶜᵃ, η★, η)

        kernel_parameters = KernelParameters((Nx+2Hx, Ny+2Hy-1, Nz+2Hz), (-Hx, -Hy+1, -Hz))
        @apply_regionally launch!(arch, grid, kernel_parameters, _interpolate_to_center_face!, grid, ηᶜᶠᵃ, η)
        @apply_regionally launch!(arch, grid, kernel_parameters, _interpolate_to_center_face!, grid, fηᶜᶠᵃ, η★, η)
        @apply_regionally launch!(arch, grid, kernel_parameters, _difference_center_face!, grid, δηᶜᶠᵃ, η★, η)

        for field in (ηᶠᶜᵃ, ηᶜᶠᵃ, fηᶠᶜᵃ, fηᶜᶠᵃ)
            @test minimum(field) == -1 && maximum(abs, field) == 1
        end
        for field in (δηᶠᶜᵃ, δηᶜᶠᵃ)
            @test maximum(abs, field)== 0
        end
    end
end

@testset "Cubed-sphere signed (Face, Face) halos, vertical args, Float32 interpolation, and regional types" begin
    for arch in archs
        Nc, Hc = 6, 3
        grid = ConformalCubedSphereGrid(arch, Float64;
                                        panel_size = (Nc, Nc, 2), z = (-100, 0),
                                        horizontal_direction_halo = Hc, z_halo = 1,
                                        non_uniform_conformal_mapping = true)

        # Cubed-sphere fields do not allocate communication buffers
        c = CenterField(grid)
        @test isnothing(c.communication_buffers)

        # Wrapping MultiRegionObject data back into a MultiRegionField
        c_wrapped = Oceananigans.Fields.field((Center, Center, Center), c.data, grid)
        @test c_wrapped isa Field
        @test c_wrapped.data === c.data

        # Signed (Face, Face) halo fill matches rank-1 outer product b₁ * b₂ of a vector pair
        b₁ = Field{Face, Face, Nothing}(grid)
        b₂ = Field{Face, Face, Nothing}(grid)
        σ₁₂ = Field{Face, Face, Nothing}(grid)
        for r in 1:6
            b1_arr = [0.7 - 0.11 * i + 0.29 * j + 0.5 * r for i in 1:Nc, j in 1:Nc, k in 1:1]
            b2_arr = [1.3 + 0.31 * i - 0.07 * j - 0.6 * r for i in 1:Nc, j in 1:Nc, k in 1:1]
            set!(getregion(b₁, r), b1_arr)
            set!(getregion(b₂, r), b2_arr)
            set!(getregion(σ₁₂, r), b1_arr .* b2_arr)
        end

        fill_halo_regions!(b₁, b₂; signed = true)
        fill_halo_regions!(σ₁₂; signed = true)

        CUDA.@allowscalar begin
            for r in 1:6
                b1r = getregion(b₁, r)
                b2r = getregion(b₂, r)
                sr  = getregion(σ₁₂, r)
                for i in vcat(1-Hc:0, Nc+1:Nc+Hc), j in 1:Nc+1
                    iseven(r) && i == Nc + 1 && j == 1 && continue
                    @test sr[i, j, 1] ≈ b1r[i, j, 1] * b2r[i, j, 1] atol=1e-13
                end
                for i in 1:Nc+1, j in vcat(1-Hc:0, Nc+1:Nc+Hc)
                    isodd(r) && i == 1 && j == Nc + 1 && continue
                    @test sr[i, j, 1] ≈ b1r[i, j, 1] * b2r[i, j, 1] atol=1e-13
                end
            end
        end

        # Vertical halo fill forwards trailing (clock, fields) arguments to DiscreteBoundaryFunction
        @inline timed_top_bc(i, j, grid, clock, fields) = clock.time
        top_bc = ValueBoundaryCondition(timed_top_bc, discrete_form=true)
        c_bc = CenterField(grid; boundary_conditions = FieldBoundaryConditions(grid, (Center(), Center(), Center()); top = top_bc))
        set!(c_bc, 0)
        clock = Clock(time = 3.5)
        fill_halo_regions!(c_bc, clock, (; c = c_bc))
        CUDA.@allowscalar begin
            for r in 1:6
                @test getregion(c_bc, r)[1, 1, 3] ≈ 7.0
            end
        end

        # MultiRegionField as a top boundary condition regularizes via axes_indices
        top_flux = Field{Center, Center, Nothing}(grid)
        for r in 1:6
            set!(getregion(top_flux, r), Float64(r))
        end
        reg_bcs = Oceananigans.BoundaryConditions.regularize_field_boundary_conditions(
            FieldBoundaryConditions(top = FluxBoundaryCondition(top_flux)), grid, :c)
        c_flux = CenterField(grid; boundary_conditions = reg_bcs)

        # Regional slicing of IMEXFlux, forcings, and turbulence closures
        imex = Oceananigans.BoundaryConditions.IMEXFlux(top_flux, top_flux)

        @inline dummy_forcing(i, j, k, grid, clock, fields, p) = @inbounds p[i, j, 1]
        df = Forcing(dummy_forcing; discrete_form=true, parameters=top_flux)
        mf = Oceananigans.Forcings.MultipleForcings((df, df))

        catke = Oceananigans.TurbulenceClosures.with_penetrative_radiation(
            Oceananigans.TurbulenceClosures.CATKEVerticalDiffusivity(), top_flux)

        tked = Oceananigans.TurbulenceClosures.TKEDissipationVerticalDiffusivity()
        @test getregion(tked, 1) === tked

        sd = Oceananigans.TurbulenceClosures.ScalarDiffusivity(ν = top_flux, κ = top_flux)
        @test Oceananigans.TurbulenceClosures.stencil_order(getregion(sd, 1)) === Val(2)

        ddf = Oceananigans.TurbulenceClosures.ScalarDiffusivity(ν = dummy_forcing, discrete_form = true, parameters = top_flux).ν

        for r in 1:6
            panel_fluxes = (getregion(c_flux.boundary_conditions, r).top.condition,
                            getregion(imex, r).explicit_flux,
                            getregion(imex, r).implicit_coefficient,
                            getregion(df, r).parameters,
                            getregion(mf, r).forcings[1].parameters,
                            getregion(mf, r).forcings[2].parameters,
                            getregion(catke, r).penetrative_radiation,
                            getregion(sd, r).ν,
                            getregion(sd, r).κ,
                            getregion(ddf, r).parameters)
            for flux in panel_fluxes
                @test all(==(r), Array(interior(flux)))
            end
        end

        # Float32 panel interpolation preserves Float32 on Bool-valued functions (e.g. active_weighted_ℑxy*)
        grid32 = ConformalCubedSphereGrid(arch, Float32;
                                          panel_size = (4, 4, 2), z = (-100, 0),
                                          horizontal_direction_halo = 2, z_halo = 1)
        ibg32 = ImmersedBoundaryGrid(grid32, GridFittedBottom((λ, φ) -> -50.0f0))
        panel32 = getregion(ibg32, 1)
        c32 = CenterField(ibg32)
        set!(c32, 1.0f0)
        p_c32 = getregion(c32, 1)
        CUDA.@allowscalar begin
            @test typeof(Oceananigans.Operators.ℑxᶠᵃᵃ(2, 2, 1, panel32, Oceananigans.Grids.peripheral_node, Center(), Center(), Center())) === Float32
            @test typeof(Oceananigans.Operators.ℑyᵃᶠᵃ(2, 2, 1, panel32, Oceananigans.Grids.peripheral_node, Center(), Center(), Center())) === Float32
            @test typeof(Oceananigans.Operators.active_weighted_ℑxyᶠᶜᶜ(2, 2, 1, panel32, p_c32)) === Float32
            @test typeof(Oceananigans.Operators.active_weighted_ℑxyᶜᶠᶜ(2, 2, 1, panel32, p_c32)) === Float32
        end
    end
end
