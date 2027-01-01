include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))
include(joinpath(@__DIR__, "..", "setup", "data_dependencies.jl"))

using Oceananigans: fully_supported_float_types
using Oceananigans.Grids: total_extent, with_halo, ColumnEnsembleSize, inactive_cell,
                          xspacings, yspacings, zspacings,
                          xnode, ynode, znode, λnode, φnode,
                          λspacings, φspacings
using Oceananigans.OrthogonalSphericalShellGrids: RotatedLatitudeLongitudeGrid, ConformalCubedSpherePanelGrid, rotate_coordinates,
                                                 rotated_basis_angle
using Oceananigans.Operators: Δx, Δy, Δz, Δλ, Δφ, Ax, Ay, Az, volume
using Oceananigans.Operators: Δxᶠᶜᵃ, Δxᶜᶠᵃ, Δxᶠᶠᵃ, Δxᶜᶜᵃ, Δyᶠᶜᵃ, Δyᶜᶠᵃ, Azᶠᶜᵃ, Azᶜᶠᵃ, Azᶠᶠᵃ, Azᶜᶜᵃ,
                             Δx⁻¹ᶠᶜᶜ, Az⁻¹ᶜᶜᶜ, rotation_angle, intrinsic_vector, extrinsic_vector
using Oceananigans.Grids: LatitudeLongitudeRotation, RotatedLLG, node, ξnode, ηnode, λnodes, φnodes, constructor_arguments
using Oceananigans.Coriolis: fᶠᶠᵃ, fᶜᶜᵃ
using Adapt: Adapt

#####
##### Regular rectilinear grids
#####

function test_regular_rectilinear_correct_size(FT)
    grid = RectilinearGrid(CPU(), FT, size=(4, 6, 8), extent=(2π, 4π, 9π))

    @test grid.Nx == 4
    @test grid.Ny == 6
    @test grid.Nz == 8

    # Checking ≈ as the grid could be storing Float32 values.
    @test grid.Lx ≈ 2π
    @test grid.Ly ≈ 4π
    @test grid.Lz ≈ 9π

    return nothing
end

function test_regular_rectilinear_correct_extent(FT)
    grid = RectilinearGrid(CPU(), FT, size=(4, 6, 8), x=(1, 2), y=(π, 3π), z=(0, 4))

    @test grid.Lx ≈ 1
    @test grid.Ly ≈ 2π
    @test grid.Lz ≈ 4

    return nothing
end

function test_regular_rectilinear_correct_coordinate_lengths(FT)
    grid = RectilinearGrid(CPU(), FT, size=(2, 3, 4), extent=(1, 1, 1), halo=(1, 1, 1),
                                  topology=(Periodic, Bounded, Bounded))

    Nx, Ny, Nz = size(grid)
    Hx, Hy, Hz = halo_size(grid)

    @test length(grid.xᶜᵃᵃ) == Nx + 2Hx
    @test length(grid.yᵃᶜᵃ) == Ny + 2Hy
    @test length(grid.xᶠᵃᵃ) == Nx + 2Hx
    @test length(grid.yᵃᶠᵃ) == Ny + 2Hy + 1

    @test length(grid.z.cᵃᵃᶜ) == Nz + 2Hz
    @test length(grid.z.cᵃᵃᶠ) == Nz + 2Hz + 1

    return nothing
end

function test_regular_rectilinear_correct_halo_size(FT)
    grid = RectilinearGrid(CPU(), FT, size=(4, 6, 8), extent=(2π, 4π, 9π), halo=(1, 2, 3))

    @test grid.Hx == 1
    @test grid.Hy == 2
    @test grid.Hz == 3

    return nothing
end

function test_regular_rectilinear_correct_halo_faces(FT)
    N = 4
    H = 1
    L = 2.0
    Δ = L / N

    topo = (Periodic, Bounded, Bounded)
    grid = RectilinearGrid(CPU(), FT, topology=topo, size=(N, N, N), x=(0, L), y=(0, L), z=(0, L), halo=(H, H, H))

    @test grid.xᶠᵃᵃ[0] == - H * Δ
    @test grid.yᵃᶠᵃ[0] == - H * Δ
    @test grid.z.cᵃᵃᶠ[0] == - H * Δ

    @test grid.xᶠᵃᵃ[N+1] == L  # Periodic
    @test grid.yᵃᶠᵃ[N+2] == L + H * Δ
    @test grid.z.cᵃᵃᶠ[N+2] == L + H * Δ

    return nothing
end

function test_regular_rectilinear_correct_first_cells(FT)
    N = 4
    H = 1
    L = 4.0
    Δ = L / N

    grid = RectilinearGrid(CPU(), FT, size=(N, N, N), x=(0, L), y=(0, L), z=(0, L), halo=(H, H, H))

    @test grid.xᶜᵃᵃ[1] == Δ/2
    @test grid.yᵃᶜᵃ[1] == Δ/2
    @test grid.z.cᵃᵃᶜ[1] == Δ/2

    return nothing
end

function test_regular_rectilinear_correct_end_faces(FT)
    N = 4
    L = 2.0
    Δ = L / N

    grid = RectilinearGrid(CPU(), FT, size=(N, N, N), x=(0, L), y=(0, L), z=(0, L), halo=(1, 1, 1),
                                  topology=(Periodic, Bounded, Bounded))

    @test grid.xᶠᵃᵃ[N+1] == L
    @test grid.yᵃᶠᵃ[N+2] == L + Δ
    @test grid.z.cᵃᵃᶠ[N+2] == L + Δ

    return nothing
end

function test_regular_rectilinear_ranges_have_correct_length(FT)
    Nx, Ny, Nz = 8, 9, 10
    Hx, Hy, Hz = 1, 2, 1

    grid = RectilinearGrid(CPU(), FT, size=(Nx, Ny, Nz), extent=(1, 1, 1), halo=(Hx, Hy, Hz),
                                  topology=(Bounded, Bounded, Bounded))

    @test length(grid.xᶜᵃᵃ) == Nx + 2Hx
    @test length(grid.yᵃᶜᵃ) == Ny + 2Hy
    @test length(grid.xᶠᵃᵃ) == Nx + 1 + 2Hx
    @test length(grid.yᵃᶠᵃ) == Ny + 1 + 2Hy

    @test length(grid.z.cᵃᵃᶜ) == Nz + 2Hz
    @test length(grid.z.cᵃᵃᶠ) == Nz + 1 + 2Hz

    return nothing
end

# See: https://github.com/climate-machine/Oceananigans.jl/issues/480
function test_regular_rectilinear_no_roundoff_error_in_ranges(FT)
    Nx = Ny = 1
    Nz = 64
    Hz = 1

    grid = RectilinearGrid(CPU(), FT, size=(Nx, Ny, Nz), extent=(1, 1, π/2), halo=(1, 1, Hz))

    @test length(grid.z.cᵃᵃᶜ) == Nz + 2Hz
    @test length(grid.z.cᵃᵃᶠ) == Nz + 2Hz + 1

    return nothing
end

function test_regular_rectilinear_grid_properties_are_same_type(FT)
    # Do this test two ways, one with defaults and one with explicit FT
    for method in (:explicit, :with_default)

        if method === :explicit
            grid = RectilinearGrid(CPU(), FT, size=(10, 10, 10), extent=(1, 1//7, 2π))
        elseif method === :with_default
            FT₀ = Oceananigans.defaults.FloatType
            Oceananigans.defaults.FloatType = FT
            grid = try
                RectilinearGrid(CPU(), size=(10, 10, 10), extent=(1, 1//7, 2π))
            finally
                Oceananigans.defaults.FloatType = FT₀
            end
        end

        @test grid.Lx isa FT
        @test grid.Ly isa FT
        @test grid.Lz isa FT
        @test grid.Δxᶠᵃᵃ isa FT
        @test grid.Δyᵃᶠᵃ isa FT
        @test grid.z.Δᵃᵃᶠ isa FT

        @test eltype(grid.xᶠᵃᵃ) == FT
        @test eltype(grid.yᵃᶠᵃ) == FT
        @test eltype(grid.z.cᵃᵃᶠ) == FT
        @test eltype(grid.xᶜᵃᵃ) == FT
        @test eltype(grid.yᵃᶜᵃ) == FT
        @test eltype(grid.z.cᵃᵃᶜ) == FT
    end

    return nothing
end

function test_regular_rectilinear_xnode_ynode_znode_and_spacings(arch, FT)

    @info "    Testing with ($FT) on ($arch)..."

    N = 3

    size=(N, N, N)
    topology = (Periodic, Periodic, Bounded)

    regular_spaced_grid = RectilinearGrid(arch, FT; size, topology,
                                          x=(0, π), y=(0, π), z=(0, π))

    domain = collect(range(0, stop=π, length=N+1))

    variably_spaced_grid = RectilinearGrid(arch, FT; size, topology,
                                           x=domain, y=domain, z=domain)

    ibg_regular_spaced_grid = ImmersedBoundaryGrid(regular_spaced_grid, GridFittedBottom((x, y) -> 0))

    ibg_variably_spaced_grid = ImmersedBoundaryGrid(variably_spaced_grid, GridFittedBottom((x, y) -> 0))

    grids_types = ["regularly spaced", "variably spaced", "IBG regularly spaced", "IBG variably spaced"]
    grids       = [regular_spaced_grid, variably_spaced_grid, ibg_regular_spaced_grid, ibg_variably_spaced_grid]

    for (grid_type, grid) in zip(grids_types, grids)
        @info "        Testing grid utils on $grid_type grid...."

        @test xnode(2, grid, Center()) ≈ FT(π/2)
        @test ynode(2, grid, Center()) ≈ FT(π/2)
        @test znode(2, grid, Center()) ≈ FT(π/2)

        @test xnode(2, grid, Face()) ≈ FT(π/3)
        @test ynode(2, grid, Face()) ≈ FT(π/3)
        @test znode(2, grid, Face()) ≈ FT(π/3)

        @test minimum_xspacing(grid) ≈ FT(π/3)
        @test minimum_yspacing(grid) ≈ FT(π/3)
        @test minimum_zspacing(grid) ≈ FT(π/3)

        @test all(xspacings(grid, Center()) .≈ FT(π/N))
        @test all(yspacings(grid, Center()) .≈ FT(π/N))
        @test all(zspacings(grid, Center()) .≈ FT(π/N))

        @test all(x ≈ FT(π/N) for x in xspacings(grid, Face()))
        @test all(y ≈ FT(π/N) for y in yspacings(grid, Face()))
        @test all(z ≈ FT(π/N) for z in zspacings(grid, Face()))

        @test all(xspacings(grid, Face()) .== xspacings(grid, Face(), Center(), Center()))
        @test all(yspacings(grid, Face()) .== yspacings(grid, Center(), Face(), Center()))
        @test all(zspacings(grid, Face()) .== zspacings(grid, Center(), Center(), Face()))

        @test Δx(1, 1, 1, grid, Face(), Center(), Center()) ≈ FT(π/N)
        @test Δy(1, 1, 1, grid, Center(), Face(), Center()) ≈ FT(π/N)
        @test Δz(1, 1, 1, grid, Center(), Center(), Face()) ≈ FT(π/N)
    end

    return nothing
end

function test_regular_rectilinear_constructor_errors(FT)
    @test isbitstype(typeof(RectilinearGrid(CPU(), FT, size=(16, 16, 16), extent=(1, 1, 1))))

    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(32,), extent=(1, 1, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(32, 64), extent=(1, 1, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(32, 32, 32, 16), extent=(1, 1, 1))

    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(32, 32, 32.0), extent=(1, 1, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(20.1, 32, 32), extent=(1, 1, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(32, nothing, 32), extent=(1, 1, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(32, "32", 32), extent=(1, 1, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(32, 32, 32), extent=(1, nothing, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(32, 32, 32), extent=(1, "1", 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(32, 32, 32), extent=(1, 1, 1), halo=(1, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(32, 32, 32), extent=(1, 1, 1), halo=(1.0, 1, 1))

    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(16, 16, 16), y=[1, 2])
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(16, 16, 16), z=(-π, π))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(16, 16, 16), x=1, y=2, z=3)
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(16, 16, 16), x=(0, 1), y=(0, 2), z=4)
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(16, 16, 16), x=(-1//2, 1), y=(1//7, 5//7), z=("0", "1"))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(16, 16, 16), x=(-1//2, 1), y=(1//7, 5//7), z=(1, 2, 3))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(16, 16, 16), x=(1, 0), y=(1//7, 5//7), z=(1, 2))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(16, 16, 16), x=(0, 1), y=(1, 5), z=(π, -π))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(16, 16, 16), x=(0, 1), y=(1, 5), z=(π, -π))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(16, 16, 16), extent=(1, 2, 3), x=(0, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(16, 16, 16), extent=(1, 2, 3), x=(0, 1), y=(1, 5), z=(-π, π))

    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(16, 16, 16), extent=(1, 1, 1), topology=(Periodic, Periodic, Flux))

    @test_throws ArgumentError RectilinearGrid(CPU(), FT, topology=(Flat, Periodic, Periodic), size=(16, 16, 16), extent=1)
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, topology=(Periodic, Flat, Periodic), size=(16, 16, 16), extent=(1, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, topology=(Periodic, Periodic, Flat), size=(16, 16, 16), extent=(1, 1, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, topology=(Periodic, Periodic, Flat), size=(16, 16),     extent=(1, 1, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, topology=(Periodic, Periodic, Flat), size=16,           extent=(1, 1, 1))

    @test_throws ArgumentError RectilinearGrid(CPU(), FT, topology=(Periodic, Flat, Flat), size=16, extent=(1, 1, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, topology=(Flat, Periodic, Flat), size=16, extent=(1, 1))
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, topology=(Flat, Flat, Periodic), size=(16, 16), extent=1)

    @test_throws ArgumentError RectilinearGrid(CPU(), FT, topology=(Flat, Flat, Flat), size=16, extent=1)

    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(4, 4, 4), x=(0, 1), y=(0, 1), z=[-50.0, -30.0, -20.0, 0.0]) # too few z-faces
    @test_throws ArgumentError RectilinearGrid(CPU(), FT, size=(4, 4, 4), x=(0, 1), y=(0, 1), z=[-2000.0, -1000.0, -50.0, -30.0, -20.0, 0.0]) # too many z-faces

    return nothing
end

function flat_size_regular_rectilinear_grid(FT; topology, size, extent)
    grid = RectilinearGrid(CPU(), FT; size, topology, extent)
    return grid.Nx, grid.Ny, grid.Nz
end

function flat_halo_regular_rectilinear_grid(FT; topology, size, halo, extent)
    grid = RectilinearGrid(CPU(), FT; size, halo, topology, extent)
    return grid.Hx, grid.Hy, grid.Hz
end

function flat_extent_regular_rectilinear_grid(FT; topology, size, extent)
    grid = RectilinearGrid(CPU(), FT; size, topology, extent)
    return grid.Lx, grid.Ly, grid.Lz
end

function test_flat_size_regular_rectilinear_grid(FT)
    @test flat_size_regular_rectilinear_grid(FT, topology=(Flat, Periodic, Periodic), size=(2, 3), extent=(1, 1)) === (1, 2, 3)
    @test flat_size_regular_rectilinear_grid(FT, topology=(Periodic, Flat, Bounded),  size=(2, 3), extent=(1, 1)) === (2, 1, 3)
    @test flat_size_regular_rectilinear_grid(FT, topology=(Periodic, Bounded, Flat),  size=(2, 3), extent=(1, 1)) === (2, 3, 1)

    @test flat_size_regular_rectilinear_grid(FT, topology=(Flat, Periodic, Periodic), size=(2, 3), extent=(1, 1)) === (1, 2, 3)
    @test flat_size_regular_rectilinear_grid(FT, topology=(Periodic, Flat, Bounded),  size=(2, 3), extent=(1, 1)) === (2, 1, 3)
    @test flat_size_regular_rectilinear_grid(FT, topology=(Periodic, Bounded, Flat),  size=(2, 3), extent=(1, 1)) === (2, 3, 1)

    @test flat_size_regular_rectilinear_grid(FT, topology=(Periodic, Flat, Flat), size=2, extent=1) === (2, 1, 1)
    @test flat_size_regular_rectilinear_grid(FT, topology=(Flat, Periodic, Flat), size=2, extent=1) === (1, 2, 1)
    @test flat_size_regular_rectilinear_grid(FT, topology=(Flat, Flat, Bounded),  size=2, extent=1) === (1, 1, 2)

    @test flat_size_regular_rectilinear_grid(FT, topology=(Flat, Flat, Flat), size=(), extent=()) === (1, 1, 1)

    @test flat_halo_regular_rectilinear_grid(FT, topology=(Flat, Periodic, Periodic), size=(3, 3), extent=(1, 1), halo=nothing) === (0, 3, 3)
    @test flat_halo_regular_rectilinear_grid(FT, topology=(Periodic, Flat, Bounded),  size=(3, 3), extent=(1, 1), halo=nothing) === (3, 0, 3)
    @test flat_halo_regular_rectilinear_grid(FT, topology=(Periodic, Bounded, Flat),  size=(3, 3), extent=(1, 1), halo=nothing) === (3, 3, 0)

    @test flat_halo_regular_rectilinear_grid(FT, topology=(Flat, Periodic, Periodic), size=(3, 3), extent=(1, 1), halo=(2, 3)) === (0, 2, 3)
    @test flat_halo_regular_rectilinear_grid(FT, topology=(Periodic, Flat, Bounded),  size=(3, 3), extent=(1, 1), halo=(2, 3)) === (2, 0, 3)
    @test flat_halo_regular_rectilinear_grid(FT, topology=(Periodic, Bounded, Flat),  size=(3, 3), extent=(1, 1), halo=(2, 3)) === (2, 3, 0)

    @test flat_halo_regular_rectilinear_grid(FT, topology=(Periodic, Flat, Flat), size=2, extent=1, halo=2) === (2, 0, 0)
    @test flat_halo_regular_rectilinear_grid(FT, topology=(Flat, Periodic, Flat), size=2, extent=1, halo=2) === (0, 2, 0)
    @test flat_halo_regular_rectilinear_grid(FT, topology=(Flat, Flat, Bounded),  size=2, extent=1, halo=2) === (0, 0, 2)

    @test flat_halo_regular_rectilinear_grid(FT, topology=(Flat, Flat, Flat), size=(), extent=(), halo=()) === (0, 0, 0)

    @test flat_extent_regular_rectilinear_grid(FT, topology=(Flat, Periodic, Periodic), size=(2, 3), extent=(1, 1)) == (1, 1, 1)
    @test flat_extent_regular_rectilinear_grid(FT, topology=(Periodic, Flat, Periodic), size=(2, 3), extent=(1, 1)) == (1, 1, 1)
    @test flat_extent_regular_rectilinear_grid(FT, topology=(Periodic, Periodic, Flat), size=(2, 3), extent=(1, 1)) == (1, 1, 1)

    @test flat_extent_regular_rectilinear_grid(FT, topology=(Periodic, Flat, Flat), size=2, extent=1) == (1, 1, 1)
    @test flat_extent_regular_rectilinear_grid(FT, topology=(Flat, Periodic, Flat), size=2, extent=1) == (1, 1, 1)
    @test flat_extent_regular_rectilinear_grid(FT, topology=(Flat, Flat, Periodic), size=2, extent=1) == (1, 1, 1)

    @test flat_extent_regular_rectilinear_grid(FT, topology=(Flat, Flat, Flat), size=(), extent=()) == (1, 1, 1)

    return nothing
end

function test_grid_equality(arch)
    topo = (Periodic, Periodic, Bounded)
    Nx, Ny, Nz = 4, 7, 9
    grid1 = RectilinearGrid(arch, topology=topo, size=(Nx, Ny, Nz), x=(0, 1), y=(-1, 1), z=(0, Nz))
    grid2 = RectilinearGrid(arch, topology=topo, size=(Nx, Ny, Nz), x=(0, 1), y=(-1, 1), z=0:Nz)
    grid3 = RectilinearGrid(arch, topology=topo, size=(Nx, Ny, Nz), x=(0, 1), y=(-1, 1), z=0:Nz)

    return grid1 == grid1 && grid2 == grid3 && grid1 !== grid3
end

function test_grid_equality_over_architectures()
    grid_cpu = RectilinearGrid(CPU(), topology=(Periodic, Periodic, Bounded), size=(3, 7, 9), x=(0, 1), y=(-1, 1), z=0:9)
    grid_gpu = RectilinearGrid(GPU(), topology=(Periodic, Periodic, Bounded), size=(3, 7, 9), x=(0, 1), y=(-1, 1), z=0:9)
    return grid_cpu == grid_gpu
end

function test_immersed_boundary_grid_equality(arch)
    underlying_grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))

    ib1 = GridFittedBottom(-1/2)
    ibg1 = ImmersedBoundaryGrid(underlying_grid, ib1)
    @test ibg1 != underlying_grid
    @test ibg1.underlying_grid != ibg1
    @test ibg1 == ibg1

    ibg2 = ImmersedBoundaryGrid(underlying_grid, ib1)
    @test ibg1 == ibg2

    ib2 = PartialCellBottom(-1/2)
    ibg3 = ImmersedBoundaryGrid(underlying_grid, ib2)
    ibg4 = ImmersedBoundaryGrid(underlying_grid, ib2)
    ibg5 = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(-1/2, minimum_fractional_cell_height=0.5))
    @test ibg3 == ibg4
    @test ibg3 != ibg1
    @test ibg3 != ibg5

    mask1 = zeros(Bool, 4, 4, 4)
    mask1[2:3, 2:3, 2:3] .= true
    ib3 = GridFittedBoundary(mask1)
    ibg6 = ImmersedBoundaryGrid(underlying_grid, ib3)
    ibg7 = ImmersedBoundaryGrid(underlying_grid, ib3)

    mask2 = zeros(Bool, 4, 4, 4)
    ib4 = GridFittedBoundary(mask2)
    ibg8 = ImmersedBoundaryGrid(underlying_grid, ib4)
    @test ibg6 != ibg8
    @test ibg7 != ibg8

    @test ibg1 != ibg3
    @test ibg1 != ibg6

    return true
end

#####
##### Vertically stretched grids
#####

function test_vertically_stretched_grid_properties_are_same_type(FT, arch)
    grid = RectilinearGrid(arch, FT, size=(1, 1, 16), x=(0,1), y=(0,1), z=collect(0:16))

    @test grid.Lx isa FT
    @test grid.Ly isa FT
    @test grid.Lz isa FT
    @test grid.Δxᶠᵃᵃ isa FT
    @test grid.Δyᵃᶠᵃ isa FT

    @test eltype(grid.xᶠᵃᵃ) == FT
    @test eltype(grid.xᶜᵃᵃ) == FT
    @test eltype(grid.yᵃᶠᵃ) == FT
    @test eltype(grid.yᵃᶜᵃ) == FT
    @test eltype(grid.z.cᵃᵃᶠ) == FT
    @test eltype(grid.z.cᵃᵃᶜ) == FT

    @test eltype(grid.z.Δᵃᵃᶜ) == FT
    @test eltype(grid.z.Δᵃᵃᶠ) == FT

    return nothing
end

function test_architecturally_correct_stretched_grid(FT, arch, zᵃᵃᶠ)
    grid = RectilinearGrid(arch, FT, size=(1, 1, length(zᵃᵃᶠ)-1), x=(0, 1), y=(0, 1), z=zᵃᵃᶠ)

    ArrayType = array_type(arch)
    @test grid.z.cᵃᵃᶠ isa StaticStridesOffsetArray{FT, 1, <:Any, <:Any, <:ArrayType}
    @test grid.z.cᵃᵃᶜ isa StaticStridesOffsetArray{FT, 1, <:Any, <:Any, <:ArrayType}
    @test grid.z.Δᵃᵃᶠ isa StaticStridesOffsetArray{FT, 1, <:Any, <:Any, <:ArrayType}
    @test grid.z.Δᵃᵃᶜ isa StaticStridesOffsetArray{FT, 1, <:Any, <:Any, <:ArrayType}

    return nothing
end

function test_rectilinear_grid_correct_spacings(FT, N)
    S = 3
    zᵃᵃᶠ(k) = tanh(S * (2 * (k - 1) / N - 1)) / tanh(S)

    # a grid with regular x-spacing, quadratic y-spacing, and tanh-like z-spacing
    grid = RectilinearGrid(CPU(), FT, size=(N, N, N), x=collect(0:N), y=collect(0:N).^2, z=zᵃᵃᶠ)

    @test all(grid.Δxᶜᵃᵃ .== 1)
    @test all(grid.Δxᶠᵃᵃ .== 1)

     yᵃᶠᵃ(j) = (j-1)^2
     yᵃᶜᵃ(j) = (j^2 + (j-1)^2) / 2
    Δyᵃᶠᵃ(j) = yᵃᶜᵃ(j) - yᵃᶜᵃ(j-1)
    Δyᵃᶜᵃ(j) = yᵃᶠᵃ(j+1) - yᵃᶠᵃ(j)

    @test all(isapprox.(  grid.yᵃᶠᵃ[1:N+1],  yᵃᶠᵃ.(1:N+1) ))
    @test all(isapprox.(  grid.yᵃᶜᵃ[1:N],    yᵃᶜᵃ.(1:N)   ))
    @test all(isapprox.( grid.Δyᵃᶜᵃ[1:N],   Δyᵃᶜᵃ.(1:N)   ))

    # Note that Δzᵃᵃᶠ[1] involves a halo point, which is not directly determined by
    # the user-supplied zᵃᵃᶠ
    @test all(isapprox.( grid.Δyᵃᶠᵃ[2:N], Δyᵃᶠᵃ.(2:N) ))

     zᵃᵃᶜ(k) = (zᵃᵃᶠ(k)   + zᵃᵃᶠ(k+1)) / 2
    Δzᵃᵃᶜ(k) =  zᵃᵃᶠ(k+1) - zᵃᵃᶠ(k)
    Δzᵃᵃᶠ(k) =  zᵃᵃᶜ(k)   - zᵃᵃᶜ(k-1)

    @test all(isapprox.(grid.z.cᵃᵃᶠ[1:N+1],  zᵃᵃᶠ.(1:N+1) ))
    @test all(isapprox.(grid.z.cᵃᵃᶜ[1:N],    zᵃᵃᶜ.(1:N)   ))
    @test all(isapprox.(grid.z.Δᵃᵃᶜ[1:N],   Δzᵃᵃᶜ.(1:N)   ))

    @test all(isapprox.(zspacings(grid, Face()),   reshape(grid.z.Δᵃᵃᶠ[1:N+1], 1, 1, N+1)))
    @test all(isapprox.(zspacings(grid, Center()), reshape(grid.z.Δᵃᵃᶜ[1:N], 1, 1, N)))

    @test Δz(1, 1, 2, grid, Center(), Center(), Face()) == grid.z.Δᵃᵃᶠ[2]

    @test minimum_zspacing(grid, Center(), Center(), Center()) ≈ minimum(grid.z.Δᵃᵃᶜ[1:grid.Nz])

    # Note that Δzᵃᵃᶠ[1] involves a halo point, which is not directly determined by
    # the user-supplied zᵃᵃᶠ
    @test all(isapprox.( grid.z.Δᵃᵃᶠ[2:N], Δzᵃᵃᶠ.(2:N) ))

    return nothing
end

#####
##### Latitude-longitude grid tests
#####

function test_basic_lat_lon_bounded_domain(FT)
    Nλ = Nφ = 18
    Hλ = Hφ = 1

    grid = LatitudeLongitudeGrid(CPU(), FT, size=(Nλ, Nφ, 1), longitude=(-90, 90), latitude=(-45, 45), z=(0, 1), halo=(Hλ, Hφ, 1))

    @test topology(grid) == (Bounded, Bounded, Bounded)

    @test grid.Nx == Nλ
    @test grid.Ny == Nφ
    @test grid.Nz == 1

    @test grid.Lx == 180
    @test grid.Ly == 90
    @test grid.Lz == 1

    @test grid.Δλᶠᵃᵃ == 10
    @test grid.Δφᵃᶠᵃ == 5
    @test grid.z.Δᵃᵃᶜ == 1
    @test grid.z.Δᵃᵃᶠ == 1

    @test length(grid.λᶠᵃᵃ) == Nλ + 2Hλ + 1
    @test length(grid.λᶜᵃᵃ) == Nλ + 2Hλ

    @test length(grid.φᵃᶠᵃ) == Nφ + 2Hφ + 1
    @test length(grid.φᵃᶜᵃ) == Nφ + 2Hφ

    @test grid.λᶠᵃᵃ[1] == -90
    @test grid.λᶠᵃᵃ[Nλ+1] == 90

    @test grid.φᵃᶠᵃ[1] == -45
    @test grid.φᵃᶠᵃ[Nφ+1] == 45

    @test grid.λᶠᵃᵃ[0] == -90 - grid.Δλᶠᵃᵃ
    @test grid.λᶠᵃᵃ[Nλ+2] == 90 + grid.Δλᶠᵃᵃ

    @test grid.φᵃᶠᵃ[0] == -45 - grid.Δφᵃᶠᵃ
    @test grid.φᵃᶠᵃ[Nφ+2] == 45 + grid.Δφᵃᶠᵃ

    @test all(diff(grid.λᶠᵃᵃ.parent) .== grid.Δλᶠᵃᵃ)
    @test all(diff(grid.λᶜᵃᵃ.parent) .== grid.Δλᶜᵃᵃ)

    @test all(diff(grid.φᵃᶠᵃ.parent) .== grid.Δφᵃᶠᵃ)
    @test all(diff(grid.φᵃᶜᵃ.parent) .== grid.Δφᵃᶜᵃ)

    return nothing
end

function test_basic_lat_lon_periodic_domain(FT)
    Nλ = 36
    Nφ = 32
    Hλ = Hφ = 1

    grid = LatitudeLongitudeGrid(CPU(), FT, size=(Nλ, Nφ, 1), longitude=(-180, 180), latitude=(-80, 80), z=(0, 1), halo=(Hλ, Hφ, 1))

    @test topology(grid) == (Periodic, Bounded, Bounded)

    @test grid.Nx == Nλ
    @test grid.Ny == Nφ
    @test grid.Nz == 1

    @test grid.Lx == 360
    @test grid.Ly == 160
    @test grid.Lz == 1

    @test grid.Δλᶠᵃᵃ == 10
    @test grid.Δφᵃᶠᵃ == 5
    @test grid.z.Δᵃᵃᶜ == 1
    @test grid.z.Δᵃᵃᶠ == 1

    @test length(grid.λᶠᵃᵃ) == Nλ + 2Hλ
    @test length(grid.λᶜᵃᵃ) == Nλ + 2Hλ

    @test length(grid.φᵃᶠᵃ) == Nφ + 2Hφ + 1
    @test length(grid.φᵃᶜᵃ) == Nφ + 2Hφ

    @test grid.λᶠᵃᵃ[1] == -180
    @test grid.λᶠᵃᵃ[Nλ] == 180 - grid.Δλᶠᵃᵃ

    @test grid.φᵃᶠᵃ[1] == -80
    @test grid.φᵃᶠᵃ[Nφ+1] == 80

    @test grid.λᶠᵃᵃ[0] == -180 - grid.Δλᶠᵃᵃ
    @test grid.λᶠᵃᵃ[Nλ+1] == 180

    @test grid.φᵃᶠᵃ[0] == -80 - grid.Δφᵃᶠᵃ
    @test grid.φᵃᶠᵃ[Nφ+2] == 80 + grid.Δφᵃᶠᵃ

    @test all(diff(grid.λᶠᵃᵃ.parent) .== grid.Δλᶠᵃᵃ)
    @test all(diff(grid.λᶜᵃᵃ.parent) .== grid.Δλᶜᵃᵃ)

    @test all(diff(grid.φᵃᶠᵃ.parent) .== grid.Δφᵃᶠᵃ)
    @test all(diff(grid.φᵃᶜᵃ.parent) .== grid.Δφᵃᶜᵃ)

    return nothing
end

function test_basic_lat_lon_general_grid(FT)

    (Nλ, Nφ, Nz) = grid_size = (24, 16, 16)
    (Hλ, Hφ, Hz) = halo      = ( 1,  1,  1)

    lat = (-80,   80)
    lon = (-180, 180)
    zᵣ  = (-100,   0)

    Λ₁  = (lat[1], lon[1], zᵣ[1])
    Λₙ  = (lat[2], lon[2], zᵣ[2])

    (Lλ, Lφ, Lz) = L = @. Λₙ - Λ₁

    grid_reg = LatitudeLongitudeGrid(CPU(), FT, size=grid_size, halo=halo, latitude=lat, longitude=lon, z=zᵣ)

    @test typeof(grid_reg.z.Δᵃᵃᶜ) == typeof(grid_reg.z.Δᵃᵃᶠ) == FT

    @test all(xspacings(grid_reg, Center(), Center()) .== reshape(grid_reg.Δxᶜᶜᵃ[1:Nφ],   1, Nφ,   1))
    @test all(xspacings(grid_reg, Center(), Face()  ) .== reshape(grid_reg.Δxᶜᶠᵃ[1:Nφ+1], 1, Nφ+1, 1))
    @test all(xspacings(grid_reg, Face(),   Center()) .== reshape(grid_reg.Δxᶠᶜᵃ[1:Nφ],   1, Nφ,   1))
    @test all(xspacings(grid_reg, Face(),   Face())   .== reshape(grid_reg.Δxᶠᶠᵃ[1:Nφ+1], 1, Nφ+1, 1))
    @test all(yspacings(grid_reg, Center(), Face()) .== grid_reg.Δyᶜᶠᵃ)
    @test all(yspacings(grid_reg, Face(),   Center()) .== grid_reg.Δyᶠᶜᵃ)
    @test all(zspacings(grid_reg, Center()) .== grid_reg.z.Δᵃᵃᶜ)
    @test all(zspacings(grid_reg, Face()) .== grid_reg.z.Δᵃᵃᶠ)

    @test all(xspacings(grid_reg, Center(), Center(), Center()) .== xspacings(grid_reg, Center(), Center()))
    @test all(xspacings(grid_reg, Face(),   Face(),   Center()) .== xspacings(grid_reg, Face(),   Face()))
    @test all(yspacings(grid_reg, Center(), Face(),   Center()) .== yspacings(grid_reg, Center(), Face()))
    @test all(yspacings(grid_reg, Face(),   Center(), Center()) .== yspacings(grid_reg, Face(),   Center()))
    @test all(zspacings(grid_reg, Face(),   Center(), Center()) .== zspacings(grid_reg, Center()))
    @test all(zspacings(grid_reg, Face(),   Center(), Face()  ) .== zspacings(grid_reg, Face()))

    @test Operators.Δx(1, 2, 3, grid_reg, Center(), Center(), Center()) == grid_reg.Δxᶜᶜᵃ[2]
    @test Operators.Δx(1, 2, 3, grid_reg, Center(), Face(),   Center()) == grid_reg.Δxᶜᶠᵃ[2]
    @test Operators.Δy(1, 2, 3, grid_reg, Center(), Face(),   Center()) == grid_reg.Δyᶜᶠᵃ
    @test Operators.Δy(1, 2, 3, grid_reg, Face(),   Center(), Center()) == grid_reg.Δyᶠᶜᵃ
    @test Operators.Δz(1, 2, 3, grid_reg, Center(), Center(), Face()  ) == grid_reg.z.Δᵃᵃᶠ
    @test Operators.Δz(1, 2, 3, grid_reg, Center(), Center(), Center()) == grid_reg.z.Δᵃᵃᶜ

    @test all(λspacings(grid_reg, Center()) .== grid_reg.Δλᶜᵃᵃ)
    @test all(λspacings(grid_reg, Face()) .== grid_reg.Δλᶠᵃᵃ)
    @test all(φspacings(grid_reg, Center()) .== grid_reg.Δφᵃᶜᵃ)
    @test all(φspacings(grid_reg, Face()) .== grid_reg.Δφᵃᶠᵃ)

    @test Operators.Δλ(1, 2, 3, grid_reg, Face(),   Center(), Face())   == grid_reg.Δλᶠᵃᵃ
    @test Operators.Δφ(1, 2, 3, grid_reg, Center(), Face(),   Center()) == grid_reg.Δφᵃᶠᵃ

    Δλ = grid_reg.Δλᶠᵃᵃ
    λₛ = (-grid_reg.Lx/2):Δλ:(grid_reg.Lx/2)

    Δz = grid_reg.z.Δᵃᵃᶜ
    zₛ = -Lz:Δz:0

    grid_str = LatitudeLongitudeGrid(CPU(), FT, size=grid_size, halo=halo, latitude=lat, longitude=λₛ, z=zₛ)

    @test length(grid_str.λᶠᵃᵃ) == length(grid_reg.λᶠᵃᵃ) == Nλ + 2Hλ
    @test length(grid_str.λᶜᵃᵃ) == length(grid_reg.λᶜᵃᵃ) == Nλ + 2Hλ

    @test length(grid_str.φᵃᶠᵃ) == length(grid_reg.φᵃᶠᵃ) == Nφ + 2Hφ + 1
    @test length(grid_str.φᵃᶜᵃ) == length(grid_reg.φᵃᶜᵃ) == Nφ + 2Hφ

    @test length(grid_str.z.cᵃᵃᶠ) == length(grid_reg.z.cᵃᵃᶠ) == Nz + 2Hz + 1
    @test length(grid_str.z.cᵃᵃᶜ) == length(grid_reg.z.cᵃᵃᶜ) == Nz + 2Hz

    @test length(grid_str.z.Δᵃᵃᶠ) == Nz + 2Hz + 1
    @test length(grid_str.z.Δᵃᵃᶜ) == Nz + 2Hz

    @test all(grid_str.λᶜᵃᵃ == grid_reg.λᶜᵃᵃ)
    @test all(grid_str.λᶠᵃᵃ == grid_reg.λᶠᵃᵃ)
    @test all(grid_str.φᵃᶜᵃ == grid_reg.φᵃᶜᵃ)
    @test all(grid_str.φᵃᶠᵃ == grid_reg.φᵃᶠᵃ)
    @test all(grid_str.z.cᵃᵃᶜ == grid_reg.z.cᵃᵃᶜ)
    @test all(grid_str.z.cᵃᵃᶠ == grid_reg.z.cᵃᵃᶠ)

    @test sum(grid_str.z.Δᵃᵃᶜ) == grid_reg.z.Δᵃᵃᶜ * length(grid_str.z.Δᵃᵃᶜ)
    @test sum(grid_str.z.Δᵃᵃᶠ) == grid_reg.z.Δᵃᵃᶠ * length(grid_str.z.Δᵃᵃᶠ)

    @test all(xspacings(grid_str, Center(), Center()) .== reshape(grid_str.Δxᶜᶜᵃ[1:Nλ, 1:Nφ],   Nλ, Nφ,   1))
    @test all(xspacings(grid_str, Center(), Face())   .== reshape(grid_str.Δxᶜᶠᵃ[1:Nλ, 1:Nφ+1], Nλ, Nφ+1, 1))
    @test all(xspacings(grid_str, Face(),   Center()) .== reshape(grid_str.Δxᶠᶜᵃ[1:Nλ, 1:Nφ],   Nλ, Nφ,   1))
    @test all(xspacings(grid_str, Face(),   Face())   .== reshape(grid_str.Δxᶠᶠᵃ[1:Nλ, 1:Nφ+1], Nλ, Nφ+1, 1))

    @test all(yspacings(grid_str, Center(), Face())   .== grid_str.Δyᶜᶠᵃ)
    @test all(yspacings(grid_str, Face(),   Center()) .== grid_str.Δyᶠᶜᵃ)

    @test all(zspacings(grid_str, Center()) .== reshape(grid_str.z.Δᵃᵃᶜ[1:Nz], 1, 1, Nz))
    @test all(zspacings(grid_str, Face()) .== reshape(grid_str.z.Δᵃᵃᶠ[1:Nz+1], 1, 1, Nz+1))

    @test all(zspacings(grid_str, Center()) .== zspacings(grid_str, Center(), Center(),   Center()))
    @test all(zspacings(grid_str, Face()) .== zspacings(grid_str, Face(), Center(), Face()))

    return nothing
end

function test_lat_lon_areas(FT)
    Nλ = 36
    Nφ = 32
    Hλ = Hφ = 2

    grid = LatitudeLongitudeGrid(CPU(), FT, size=(Nλ, Nφ, 1), longitude=(-180, 180), latitude=(-90, 90), z=(0, 1), halo=(Hλ, Hφ, 1))

    @test sum(grid.Azᶜᶜᵃ[1:grid.Ny]) * grid.Nx ≈ 4π * grid.radius^2

    return nothing
end

function test_lat_lon_xyzλφ_node_nodes(FT, arch)

    @info "    Testing with $FT on $(typeof(arch))..."

    (Nλ, Nφ, Nz) = grid_size = (12, 4, 2)
    (Hλ, Hφ, Hz) = halo      = (1, 1, 1)

    lat = (-60,   60)
    lon = (-180, 180)
    zᵣ  = (-10,    0)

    grid = LatitudeLongitudeGrid(CPU(), FT, size=grid_size, halo=halo, latitude=lat, longitude=lon, z=zᵣ)
    ibg  = ImmersedBoundaryGrid(grid, GridFittedBottom((x, y) -> y < 20 && y > -20 ? -50 : -0))

    @info "        Testing grid utils on LatitudeLongitude grid...."

    @test λnode(3, 1, 2, grid, Face(), Face(), Face()) ≈ -120
    @test φnode(3, 2, 2, grid, Face(), Face(), Face()) ≈ -30
    @test xnode(5, 1, 2, grid, Face(), Face(), Face()) / grid.radius ≈ -FT(π/6)
    @test ynode(2, 1, 2, grid, Face(), Face(), Face()) / grid.radius ≈ -FT(π/3)
    @test znode(2, 1, 2, grid, Face(), Face(), Face()) ≈ -5

    @test λnode(3, 1, 2, ibg, Face(), Face(), Face()) ≈ -120
    @test φnode(3, 2, 2, ibg, Face(), Face(), Face()) ≈ -30
    @test xnode(5, 1, 2, ibg, Face(), Face(), Face()) / ibg.radius ≈ -FT(π/6)
    @test ynode(2, 1, 2, ibg, Face(), Face(), Face()) / ibg.radius ≈ -FT(π/3)
    @test znode(2, 1, 2, ibg, Face(), Face(), Face()) ≈ -5

    @test minimum_xspacing(grid, Face(), Face(), Face()) / grid.radius ≈ FT(π/6) * cosd(60)
    @test minimum_xspacing(grid) / grid.radius ≈ FT(π/6) * cosd(45)
    @test minimum_yspacing(grid) / grid.radius ≈ FT(π/6)
    @test minimum_zspacing(grid) ≈ 5

    @test minimum_xspacing(ibg, Face(), Face(), Face()) / ibg.radius ≈ FT(π/6) * cosd(30)
    @test minimum_xspacing(ibg) / ibg.radius ≈ FT(π/6) * cosd(15)

    return nothing
end

function test_lat_lon_precomputed_metrics(FT, arch)
    Nλ, Nφ, Nz = N = (4, 2, 3)
    Hλ, Hφ, Hz = H = (1, 1, 1)

    latreg  = (-80,   80)
    lonreg  = (-180, 180)
    lonregB = (-160, 160)

    zreg    = (-1,     0)

    latstr  = [-80, 0, 80]
    lonstr  = [-180, -30, 10, 40, 180]
    lonstrB = [-160, -30, 10, 40, 160]
    zstr    = collect(0:Nz)

    latitude  = (latreg, latstr)
    longitude = (lonreg, lonstr, lonregB, lonstrB)
    zcoord    = (zreg,   zstr)

    CUDA.allowscalar() do

    # grid with pre computed metrics vs metrics computed on the fly
    for lat in latitude
        for lon in longitude
            for z in zcoord
                # println("$lat, $lon, $z")
                grid_pre = LatitudeLongitudeGrid(arch, FT, size=N, halo=H, latitude=lat, longitude=lon, z=z, precompute_metrics=true)
                grid_fly = LatitudeLongitudeGrid(arch, FT, size=N, halo=H, latitude=lat, longitude=lon, z=z)

                @test all(Array([all(Array([Δxᶠᶜᵃ(i, j, 1, grid_pre) ≈ Δxᶠᶜᵃ(i, j, 1, grid_fly) for i in 1-Hλ+1:Nλ+Hλ-1])) for j in 1-Hφ+1:Nφ+Hφ-1]))
                @test all(Array([all(Array([Δxᶜᶠᵃ(i, j, 1, grid_pre) ≈ Δxᶜᶠᵃ(i, j, 1, grid_fly) for i in 1-Hλ+1:Nλ+Hλ-1])) for j in 1-Hφ+1:Nφ+Hφ-1]))
                @test all(Array([all(Array([Δxᶠᶠᵃ(i, j, 1, grid_pre) ≈ Δxᶠᶠᵃ(i, j, 1, grid_fly) for i in 1-Hλ+1:Nλ+Hλ-1])) for j in 1-Hφ+1:Nφ+Hφ-1]))
                @test all(Array([all(Array([Δxᶜᶜᵃ(i, j, 1, grid_pre) ≈ Δxᶜᶜᵃ(i, j, 1, grid_fly) for i in 1-Hλ+1:Nλ+Hλ-1])) for j in 1-Hφ+1:Nφ+Hφ-1]))
                @test all(Array([all(Array([Δyᶜᶠᵃ(i, j, 1, grid_pre) ≈ Δyᶜᶠᵃ(i, j, 1, grid_fly) for i in 1-Hλ+1:Nλ+Hλ-1])) for j in 1-Hφ+1:Nφ+Hφ-1]))
                @test all(Array([all(Array([Azᶠᶜᵃ(i, j, 1, grid_pre) ≈ Azᶠᶜᵃ(i, j, 1, grid_fly) for i in 1-Hλ+1:Nλ+Hλ-1])) for j in 1-Hφ+1:Nφ+Hφ-1]))
                @test all(Array([all(Array([Azᶜᶠᵃ(i, j, 1, grid_pre) ≈ Azᶜᶠᵃ(i, j, 1, grid_fly) for i in 1-Hλ+1:Nλ+Hλ-1])) for j in 1-Hφ+1:Nφ+Hφ-1]))
                @test all(Array([all(Array([Azᶠᶠᵃ(i, j, 1, grid_pre) ≈ Azᶠᶠᵃ(i, j, 1, grid_fly) for i in 1-Hλ+1:Nλ+Hλ-1])) for j in 1-Hφ+1:Nφ+Hφ-1]))
                @test all(Array([all(Array([Azᶜᶜᵃ(i, j, 1, grid_pre) ≈ Azᶜᶜᵃ(i, j, 1, grid_fly) for i in 1-Hλ+1:Nλ+Hλ-1])) for j in 1-Hφ+1:Nφ+Hφ-1]))
            end
        end
    end

    end # CUDA.allowscalar()

end

#####
##### Conformal cubed sphere face grid
#####

function test_orthogonal_shell_grid_array_sizes_and_spacings(FT)

    grid = ConformalCubedSpherePanelGrid(CPU(), FT, size=(10, 10, 1), z=(0, 1))

    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz
    Hx, Hy, Hz = grid.Hx, grid.Hy, grid.Hz

    @test grid.λᶜᶜᵃ isa StaticStridesOffsetArray{FT, 2, <:Any, <:Any, <:Array}
    @test grid.λᶠᶜᵃ isa StaticStridesOffsetArray{FT, 2, <:Any, <:Any, <:Array}
    @test grid.λᶜᶠᵃ isa StaticStridesOffsetArray{FT, 2, <:Any, <:Any, <:Array}
    @test grid.λᶠᶠᵃ isa StaticStridesOffsetArray{FT, 2, <:Any, <:Any, <:Array}
    @test grid.φᶜᶜᵃ isa StaticStridesOffsetArray{FT, 2, <:Any, <:Any, <:Array}
    @test grid.φᶠᶜᵃ isa StaticStridesOffsetArray{FT, 2, <:Any, <:Any, <:Array}
    @test grid.φᶜᶠᵃ isa StaticStridesOffsetArray{FT, 2, <:Any, <:Any, <:Array}
    @test grid.φᶠᶠᵃ isa StaticStridesOffsetArray{FT, 2, <:Any, <:Any, <:Array}

    @test size(grid.λᶜᶜᵃ) == (Nx + 2Hx,     Ny + 2Hy    )
    @test size(grid.λᶠᶜᵃ) == (Nx + 2Hx + 1, Ny + 2Hy    )
    @test size(grid.λᶜᶠᵃ) == (Nx + 2Hx,     Ny + 2Hy + 1)
    @test size(grid.λᶠᶠᵃ) == (Nx + 2Hx + 1, Ny + 2Hy + 1)

    @test size(grid.φᶜᶜᵃ) == (Nx + 2Hx,     Ny + 2Hy    )
    @test size(grid.φᶠᶜᵃ) == (Nx + 2Hx + 1, Ny + 2Hy    )
    @test size(grid.φᶜᶠᵃ) == (Nx + 2Hx,     Ny + 2Hy + 1)
    @test size(grid.φᶠᶠᵃ) == (Nx + 2Hx + 1, Ny + 2Hy + 1)

    @test all(xspacings(grid, Center(), Center(), Face()) .== xspacings(grid, Center(), Center()) .== grid.Δxᶜᶜᵃ[1:Nx,   1:Ny])
    @test all(xspacings(grid, Center(), Face(),   Face()) .== xspacings(grid, Center(), Face()  ) .== grid.Δxᶜᶠᵃ[1:Nx,   1:Ny+1])
    @test all(xspacings(grid, Face(),   Center(), Face()) .== xspacings(grid, Face(),   Center()) .== grid.Δxᶠᶜᵃ[1:Nx+1, 1:Ny])
    @test all(xspacings(grid, Face(),   Face(),   Face()) .== xspacings(grid, Face(),   Face()  ) .== grid.Δxᶠᶠᵃ[1:Nx+1, 1:Ny+1])

    @test all(yspacings(grid, Center(), Center(), Face()) .== yspacings(grid, Center(), Center()) .== grid.Δyᶜᶜᵃ[1:Nx,   1:Ny])
    @test all(yspacings(grid, Center(), Face(),   Face()) .== yspacings(grid, Center(), Face()  ) .== grid.Δyᶜᶠᵃ[1:Nx,   1:Ny+1])
    @test all(yspacings(grid, Face(),   Center(), Face()) .== yspacings(grid, Face(),   Center()) .== grid.Δyᶠᶜᵃ[1:Nx+1, 1:Ny])
    @test all(yspacings(grid, Face(),   Face(),   Face()) .== yspacings(grid, Face(),   Face()  ) .== grid.Δyᶠᶠᵃ[1:Nx+1, 1:Ny+1])

    @test all(zspacings(grid, Center(), Center(), Face()  ) .== zspacings(grid, Face()  ) .== grid.z.Δᵃᵃᶠ)
    @test all(zspacings(grid, Center(), Center(), Center()) .== zspacings(grid, Center()) .== grid.z.Δᵃᵃᶜ)

    return nothing
end


#####
##### Test the tests
#####

@testset "Grids" begin
    @info "Testing AbstractGrids..."

    @testset "Grid utils" begin
        @info "  Testing grid utilities..."
        @test total_extent(Periodic(), 1, 0.2, 1.0) == 1.2
        @test total_extent(Bounded(), 1, 0.2, 1.0) == 1.4
    end

    @testset "Inactive cells beyond Closed sides" begin
        for (x, inactive_west, inactive_east) in ((Bounded, true, true), (Open, false, false),
                                                  ((Closed, Open), true, false), ((Open, Closed), false, true))
            grid = RectilinearGrid(size=4, x=(0, 1), topology=(x, Flat, Flat))
            Nx = size(grid, 1)
            @test inactive_cell(0, 1, 1, grid) == inactive_west
            @test inactive_cell(Nx + 1, 1, 1, grid) == inactive_east
            @test !inactive_cell(1, 1, 1, grid)
            @test !inactive_cell(Nx, 1, 1, grid)
        end
    end

    @testset "Coordinate utils" begin
        @info "  Testing ExponentialDiscretization..."

        for arch in archs
            Nx = 10
            l, r = -1000, 100
            scale = (r - l) / 5

            xₗ = ExponentialDiscretization(Nx, l, r; scale, bias =:left)
            xᵣ = ExponentialDiscretization(Nx, l, r; scale, bias =:right)

            for i in 1:Nx+1
                @test xᵣ[i] == xᵣ(i)
                @test xₗ[i] == xₗ(i)
            end

            @test length(xₗ) == Nx
            @test xₗ(1) == l
            @test xₗ(Nx+1) == r
            @test xᵣ(1) == l
            @test xᵣ(Nx+1) == r
            @test xₗ(Nx+1) - xₗ(Nx) ≈ xᵣ(2) - xᵣ(1)
            @test xᵣ(Nx+1) - xᵣ(Nx) ≈ xₗ(2) - xₗ(1)

            for x in (xₗ, xᵣ)
                grid = RectilinearGrid(arch; size=(Nx, 4), x, z=(-1, 0), topology=(Bounded, Flat, Bounded))
                for i in 1:Nx+1
                    @allowscalar @test grid.xᶠᵃᵃ[i] == x(i)
                end
            end

            z = ExponentialDiscretization(Nx, l, r)
            z_mutable = ExponentialDiscretization(Nx, l, r, mutable=true)

            @test !(z isa Oceananigans.Grids.MutableVerticalDiscretization)
            @test z_mutable isa Oceananigans.Grids.MutableVerticalDiscretization

            @info "  Testing ReferenceToStretchedDiscretization..."
            extent = 200
            constant_spacing = 25
            constant_spacing_extent = 90
            z = ReferenceToStretchedDiscretization(; extent, constant_spacing, constant_spacing_extent)

            Nz = length(z)

            @test length(z.faces) == Nz+1

            Δz = diff(z.faces)

            N_uniform_cells = Int(ceil(constant_spacing_extent / constant_spacing))

            for k in 1:Nz-N_uniform_cells
                @test Δz[k] > constant_spacing
            end
            for k in Nz-(N_uniform_cells-1):Nz
                @test Δz[k] == constant_spacing
            end

            grid = RectilinearGrid(arch; size=length(z), z, topology=(Flat, Flat, Bounded))
            @test grid.z.cᵃᵃᶠ[1:Nz+1] == on_architecture(arch, z.faces)
            @test grid.z.Δᵃᵃᶜ[1:Nz] == on_architecture(arch, Δz)

            # kwarg values that give a uniformly-spaced coordinate
            Nz = 7
            constant_spacing = 25.34
            constant_spacing_extent = Nz * constant_spacing
            extent = constant_spacing_extent
            z = ReferenceToStretchedDiscretization(; extent, constant_spacing, constant_spacing_extent)

            @test length(z) == Nz
            @test length(z.faces) == Nz+1

            Δz = diff(z.faces)
            @test all(Δz .≈ constant_spacing)
            @test z(Nz+1) - z(1) ≈ extent

            grid = RectilinearGrid(arch; size=length(z), z, topology=(Flat, Flat, Bounded))
            @test grid.z.cᵃᵃᶠ[1:Nz+1] == on_architecture(arch, z.faces)
            @test grid.z.Δᵃᵃᶜ[1:Nz] == on_architecture(arch, Δz)

            z_mutable = ReferenceToStretchedDiscretization(; extent, constant_spacing, constant_spacing_extent, mutable=true)

            @test !(z isa Oceananigans.Grids.MutableVerticalDiscretization)
            @test z_mutable isa Oceananigans.Grids.MutableVerticalDiscretization

            # A stretching law that shrinks rather than grows the spacing can never reach `extent`.
            # `PowerLawStretching(power)` with `power > 1` shrinks spacings smaller than one, so
            # this must be reported rather than looping forever.
            @test_throws ArgumentError ReferenceToStretchedDiscretization(extent = 100,
                                                                         constant_spacing = 0.05,
                                                                         constant_spacing_extent = 0.05,
                                                                         maximum_spacing = 20,
                                                                         stretching = PowerLawStretching(1.3))

            # The same coordinate is fine with a stretching law that grows spacings of any size.
            z = ReferenceToStretchedDiscretization(extent = 100,
                                                   constant_spacing = 0.05,
                                                   constant_spacing_extent = 0.05,
                                                   maximum_spacing = 20,
                                                   stretching = LinearStretching(0.3),
                                                   rounding_digits = 6)

            @test z.faces[end] - z.faces[1] ≥ 100
            @test all(diff(z.faces) .> 0)
        end
    end

    @testset "Regular rectilinear grid" begin
        @info "  Testing regular rectilinear grid..."

        @testset "Grid initialization" begin
            @info "    Testing grid initialization..."

            for FT in float_types
                test_regular_rectilinear_correct_size(FT)
                test_regular_rectilinear_correct_extent(FT)
                test_regular_rectilinear_correct_coordinate_lengths(FT)
                test_regular_rectilinear_correct_halo_size(FT)
                test_regular_rectilinear_correct_halo_faces(FT)
                test_regular_rectilinear_correct_first_cells(FT)
                test_regular_rectilinear_correct_end_faces(FT)
                test_regular_rectilinear_ranges_have_correct_length(FT)
                test_regular_rectilinear_no_roundoff_error_in_ranges(FT)
                test_regular_rectilinear_grid_properties_are_same_type(FT)
                for arch in archs
                    test_regular_rectilinear_xnode_ynode_znode_and_spacings(arch, FT)
                end
            end
        end

        @testset "Grid dimensions" begin
            @info "    Testing grid constructor errors..."
            for FT in float_types
                test_regular_rectilinear_constructor_errors(FT)
            end
        end

        @testset "Grids with flat dimensions" begin
            @info "    Testing construction of grids with Flat dimensions..."
            for FT in float_types
                test_flat_size_regular_rectilinear_grid(FT)
            end
        end

        @testset "Regular coordinates with exact ends and halo-independent nodes [$(summary(arch)), $FT]" for arch in archs,
                                                                                                         FT in filter(FT -> arch isa CPU || isbitstype(FT), fully_supported_float_types)
            # No type is wider than BigFloat to hold the reference and step, so its ends are exact only to an ulp
            same_ends = FT === BigFloat ? ((a, b) -> isapprox(a, b; rtol = eps(FT))) : (==)

            Nx, Nz = 7, 6
            grid = RectilinearGrid(arch, FT; size=(Nx, Nz), x=(-3.3, 7.1), z=(-10, 0), topology=(Bounded, Flat, Bounded))
            wide = with_halo((5, 1, 5), grid)
            @test same_ends(xnodes(grid, Face())[[1, Nx + 1]], [FT(-3.3), FT(7.1)])
            @test same_ends(znodes(grid, Face())[[1, Nz + 1]], [FT(-10), FT(0)])
            @test xnodes(wide, Face()) == xnodes(grid, Face())
            @test znodes(wide, Center()) == znodes(grid, Center())

            Nλ, Nφ = 4, 3
            grid = LatitudeLongitudeGrid(arch, FT; size=(Nλ, Nφ, 1), longitude=(0, 10), latitude=(-10, 20), z=(-1, 0))
            @test same_ends(λnodes(grid, Face())[[1, Nλ + 1]], [FT(0), FT(10)])
            @test same_ends(φnodes(grid, Face())[[1, Nφ + 1]], [FT(-10), FT(20)])
            @test φnodes(grid, Face())[2] == 0
        end

        @testset "Grid equality" begin
            @info "    Testing grid equality operator (==)..."

            for arch in archs
                test_grid_equality(arch)
                test_immersed_boundary_grid_equality(arch)
            end

            if CUDA.has_cuda()
                test_grid_equality_over_architectures()
            end
        end

        # Testing show function
        topo = (Periodic, Periodic, Periodic)

        grid = RectilinearGrid(CPU(), topology=topo, size=(3, 7, 9), x=(0, 1), y=(-π, π), z=(0, 2π))

        @test try
            show(grid); println()
            true
        catch err
            println("error in show(::RectilinearGrid)")
            println(sprint(showerror, err))
            false
        end

        @test grid isa RectilinearGrid
    end

    @testset "Vertically stretched rectilinear grid" begin
        @info "  Testing vertically stretched rectilinear grid..."

        for arch in archs, FT in float_types
            @testset "Vertically stretched rectilinear grid construction [$(typeof(arch)), $FT]" begin
                @info "    Testing vertically stretched rectilinear grid construction [$(typeof(arch)), $FT]..."

                test_vertically_stretched_grid_properties_are_same_type(FT, arch)

                zᵃᵃᶠ1 = collect(0:10).^2
                zᵃᵃᶠ2 = [1, 3, 5, 10, 15, 33, 50]
                for zᵃᵃᶠ in [zᵃᵃᶠ1, zᵃᵃᶠ2]
                    test_architecturally_correct_stretched_grid(FT, arch, zᵃᵃᶠ)
                end
            end

            @testset "Vertically stretched rectilinear grid spacings [$(typeof(arch)), $FT]" begin
                @info "    Testing vertically stretched rectilinear grid spacings [$(typeof(arch)), $FT]..."
                for N in [16, 17]
                    test_rectilinear_grid_correct_spacings(FT, N)
                end
            end

            # Testing show function
            Nz = 20
            grid = RectilinearGrid(arch, size=(1, 1, Nz), x=(0, 1), y=(0, 1), z=collect(0:Nz).^2)

            @test try
                show(grid); println()
                true
            catch err
                println("error in show(::RectilinearGrid)")
                println(sprint(showerror, err))
                false
            end

            @test grid isa RectilinearGrid
        end

        for arch in archs
            @info "  Testing on_architecture for RectilinearGrid..."
            cpu_grid = RectilinearGrid(CPU(), size=(1, 1, 4), x=(0, 1), y=(0, 1), z=collect(0:4).^2)
            grid = on_architecture(arch, cpu_grid)
            @test grid isa RectilinearGrid
            @test architecture(grid) == arch
            cpu_grid_again = on_architecture(CPU(), grid)
            @test cpu_grid_again == cpu_grid
        end
    end

    @testset "Latitude-longitude grid" begin
        @info "  Testing latitude-longitude grid construction errors..."

        for FT in float_types
            @test_throws ArgumentError LatitudeLongitudeGrid(CPU(), FT, size=(10, 10, 4), longitude=(-180, 180), latitude=(-80, 80), z=[-50.0, -30.0, -20.0, 0.0]) # too few z-faces
            @test_throws ArgumentError LatitudeLongitudeGrid(CPU(), FT, size=(10, 10, 4), longitude=(-180, 180), latitude=(-80, 80), z=[-2000.0, -1000.0, -50.0, -30.0, -20.0, 0.0]) # too many z-faces
        end

        @info "  Testing general latitude-longitude grid..."

        for FT in float_types
            test_basic_lat_lon_bounded_domain(FT)
            test_basic_lat_lon_periodic_domain(FT)
            test_basic_lat_lon_general_grid(FT)
            test_lat_lon_areas(FT)
        end

        @info "  Testing precomputed metrics on LatitudeLongitudeGrid..."
        for arch in archs, FT in float_types
            test_lat_lon_precomputed_metrics(FT, arch)
            test_lat_lon_xyzλφ_node_nodes(FT, arch)
        end

        # Testing show function for regular grid
        grid = LatitudeLongitudeGrid(CPU(), size=(36, 32, 1), longitude=(-180, 180), latitude=(-80, 80), z=(0, 1))

        @test try
            show(grid); println()
            true
        catch err
            println("error in show(::LatitudeLongitudeGrid)")
            println(sprint(showerror, err))
            false
        end

        @test grid isa LatitudeLongitudeGrid

        for arch in archs
            @info "  Testing show for vertically-stretched LatitudeLongitudeGrid..."
            grid = LatitudeLongitudeGrid(arch,
                                         size = (36, 32, 10),
                                         longitude = (-180, 180),
                                         latitude = (-80, 80),
                                         z = collect(0:10))

            @test try
                show(grid); println()
                true
            catch err
                println("error in show(::LatitudeLongitudeGrid)")
                println(sprint(showerror, err))
                false
            end

            @test grid isa LatitudeLongitudeGrid
        end

        for arch in archs
            @info "  Testing on_architecture for LatitudeLongitudeGrid..."
            cpu_grid = LatitudeLongitudeGrid(CPU(),
                                             size = (36, 32, 10),
                                             longitude = (-180, 180),
                                             latitude = (-80, 80),
                                             z = collect(0:10))
            grid = on_architecture(arch, cpu_grid)
            @test grid isa LatitudeLongitudeGrid
            @test architecture(grid) == arch

            cpu_grid_again = on_architecture(CPU(), grid)
            @test cpu_grid_again == cpu_grid
        end

        for arch in archs
            for FT in float_types
                @info " Testing construction of LatitudeLongitudeGrid from RectilinearGrid..."
                Nx = 4
                Ny = 5
                Nz = 6
                Lx = Ly = 2π / 180
                rectilinear_grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), x=(-Lx/2, Lx/2), y=(-Ly/2, Ly/2), z=(0, 1), topology=(Bounded, Bounded, Bounded))
                lat_lon_grid = LatitudeLongitudeGrid(rectilinear_grid, radius=1, origin=(0, 0))
                λ = λnodes(lat_lon_grid, Face())
                φ = φnodes(lat_lon_grid, Face())
                @test λ[1]  == -1
                @test λ[Nx+1] == +1
                @test φ[1]  == -1
                @test φ[Ny+1] == +1
                @test znodes(rectilinear_grid, Center()) == znodes(lat_lon_grid, Center())
                @test znodes(rectilinear_grid, Face()) == znodes(lat_lon_grid, Face())

                lat_lon_grid = LatitudeLongitudeGrid(rectilinear_grid, radius=1, origin=(273, 0))
                λ = λnodes(lat_lon_grid, Face())
                φ = φnodes(lat_lon_grid, Face())
                @test λ[1]  == 272
                @test λ[Nx+1] == 274
                @test φ[1]  == -1
                @test φ[Ny+1] == +1
                @test znodes(rectilinear_grid, Center()) == znodes(lat_lon_grid, Center())
                @test znodes(rectilinear_grid, Face()) == znodes(lat_lon_grid, Face())


                Lx = 2π / 180 * cosd(45)
                Ly = 2π / 180
                rectilinear_grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), x=(-Lx/2, Lx/2), y=(-Ly/2, Ly/2), z=(0, 1), topology=(Bounded, Bounded, Bounded))
                lat_lon_grid = LatitudeLongitudeGrid(rectilinear_grid, radius=1, origin=(0, 45))

                λ = λnodes(lat_lon_grid, Face())
                φ = φnodes(lat_lon_grid, Face())
                @test λ[1]  == -1
                @test λ[Nx+1] == +1
                @test φ[1]  == 44
                @test φ[Ny+1] == 46
                @test znodes(rectilinear_grid, Center()) == znodes(lat_lon_grid, Center())
                @test znodes(rectilinear_grid, Face()) == znodes(lat_lon_grid, Face())
            end
        end

        @info "  Testing that the nodes of a latitude-longitude grid do not depend on its halo..."
        longitude = (-76 + 2/12, -64 - 2/12)
        grid = LatitudeLongitudeGrid(size = (140, 92, 2); longitude, latitude = (34 + 2/12, 42 - 2/12), z = (-10, 0), halo = (7, 7, 7))
        wide = with_halo((27, 27, 7), grid)
        @test λnodes(wide, Face()) == λnodes(grid, Face())
        @test φnodes(wide, Center()) == φnodes(grid, Center())
        @test λnodes(grid, Face())[[1, 141]] == collect(longitude)
    end

    @testset "Single column grids" begin
        @info "  Testing single column grid construction..."

        for arch in archs
            for FT in float_types
                ccc = (Center(), Center(), Center())
                grid = RectilinearGrid(arch, FT, size=4, z=(-1, 0), topology=(Flat, Flat, Bounded))
                x = xnodes(grid, ccc...)
                y = ynodes(grid, ccc...)
                @test isnothing(x)
                @test isnothing(y)

                x₀ = 1
                y₀ = π
                grid = RectilinearGrid(arch, FT, size=4, x=x₀, y=y₀, z=(-1, 0), topology=(Flat, Flat, Bounded))
                x = xnodes(grid, ccc...)
                y = ynodes(grid, ccc...)
                @test x[1] isa FT
                @test y[1] isa FT
                @test x[1] == x₀
                @test y[1] == convert(FT, y₀)

                grid = LatitudeLongitudeGrid(arch, FT, size=4, z=(-1, 0), topology=(Flat, Flat, Bounded))
                λ = λnodes(grid, ccc...)
                φ = φnodes(grid, ccc...)
                @test isnothing(λ)
                @test isnothing(φ)

                λ₀ = 45
                φ₀ = 10.1
                grid = LatitudeLongitudeGrid(arch, FT, size=4, latitude=φ₀, longitude=λ₀, z=(-1, 0),
                                             topology=(Flat, Flat, Bounded))
                λ = λnodes(grid, ccc...)
                φ = φnodes(grid, ccc...)
                @test λ[1] isa FT
                @test φ[1] isa FT
                @test λ[1] == λ₀
                @test φ[1] == convert(FT, φ₀)

                halo_sz = ColumnEnsembleSize(; Nz=4, ensemble=(2, 3), Hz=5)
                grid = RectilinearGrid(arch, FT; size=halo_sz, halo=halo_sz,
                                       z=(-10, 0), topology=(Flat, Flat, Bounded))
                @test size(grid) == (2, 3, 4)
                @test halo_size(grid) == (0, 0, 5)

                if arch isa GPU
                    cpu_grid = on_architecture(CPU(), grid)
                    @test size(cpu_grid) == (2, 3, 4)
                    @test halo_size(cpu_grid) == (0, 0, 5)

                    gpu_grid = on_architecture(GPU(), grid)
                    @test gpu_grid == grid
                end
            end
        end
    end

    @testset "Conformal cubed sphere face grid" begin
        @info "  Testing OrthogonalSphericalShellGrid grid..."

        for FT in float_types
            test_orthogonal_shell_grid_array_sizes_and_spacings(FT)
        end

        # Testing show function
        grid = ConformalCubedSpherePanelGrid(CPU(), size=(10, 10, 1), z=(0, 1))

        @test try
            show(grid); println()
            true
        catch err
            println("error in show(::OrthogonalSphericalShellGrid)")
            println(sprint(showerror, err))
            false
        end

        @test grid isa OrthogonalSphericalShellGrid

        grid = RotatedLatitudeLongitudeGrid(size = (10, 10, 1),
                                            latitude = (-60, 60),
                                            longitude = (-60, 60),
                                            z = (-1000, 0),
                                            north_pole = (0, 0),
                                            topology = (Bounded, Bounded, Bounded))

        @test grid isa OrthogonalSphericalShellGrid
        @test grid isa RotatedLatitudeLongitudeGrid
        @test grid.Lz == 1000
        @test size(grid) == (10, 10, 1)

        @testset "RotatedLatitudeLongitudeGrid: rotate_coordinates utility" begin
            for φ₀ = (90, 30, 10, 0)
                λ, φ = rotate_coordinates(0, 0, 0, φ₀)
                @test λ ≈ 0
                @test φ ≈ φ₀ - 90
            end

            λᴺ, φᴺ = rotate_coordinates(0, 90, 70, 55)
            @test λᴺ ≈ 70
            @test φᴺ ≈ 55

            # Kernels pass coordinates of the grid's float type and the pole as the user gave it
            for FT in float_types
                @test @inferred(rotate_coordinates(FT(10), FT(20), 70, 55)) isa Tuple{FT, FT}
                @test @inferred(rotated_basis_angle(FT(10), FT(20), 70, 55)) isa FT
            end
        end

        @testset "RotatedLatitudeLongitudeGrid respects north_pole argument" begin
            test_kw = (size = (6, 6, 1),
                       latitude = (-80, 80),
                       longitude = (-120, 120),
                       z = (-100, 0),
                       topology = (Bounded, Bounded, Bounded))

            tilted_pole = (70, 55)
            tilted_grid = RotatedLatitudeLongitudeGrid(north_pole = tilted_pole; test_kw...)
            @test tilted_grid.conformal_mapping.north_pole == tilted_pole

            @test_throws ArgumentError RotatedLatitudeLongitudeGrid(north_pole=(0, 91); test_kw...)
            @test_throws ArgumentError RotatedLatitudeLongitudeGrid(north_pole=(0, -1); test_kw...)
        end

        @testset "LatitudeLongitudeGrid with a rotation [$(summary(arch)), $FT]" for arch in archs, FT in float_types
            Nx, Ny, H = 12, 8, 3
            kw = (size = (Nx, Ny, 2), longitude = (-150, 150), latitude = (-60, 60), z = (-100, 0), halo = (H, H, H),
                  topology = (Bounded, Bounded, Bounded))
            north_pole = (70, 55)
            rotation = LatitudeLongitudeRotation(north_pole)

            grid = LatitudeLongitudeGrid(arch, FT; rotation, kw...)
            @test grid isa RotatedLLG
            @test LatitudeLongitudeGrid(arch, FT; rotation, precompute_metrics = false, kw...) isa RotatedLLG
            @test grid.orientation.north_pole == north_pole
            @test constructor_arguments(grid)[2][:rotation].north_pole == north_pole
            @test contains(sprint(show, grid), "rotated: north pole at (λ, φ) = (70.0, 55.0)")
            @test with_halo((4, 4, 4), grid).orientation.north_pole == north_pole
            @test on_architecture(CPU(), grid).orientation.north_pole == north_pole
            @test Adapt.adapt(Array, grid).orientation === grid.orientation
            @test isbits(grid.orientation)
            @test_throws ArgumentError LatitudeLongitudeGrid(arch, FT; rotation = LatitudeLongitudeRotation((0, 91)), kw...)

            # interpolation finds indices from the grid's own coordinates, which are not geographic
            unrotated_field = CenterField(LatitudeLongitudeGrid(arch, FT; kw...))
            @test_throws ArgumentError interpolate!(unrotated_field, CenterField(grid))
            @test_throws ArgumentError interpolate!(CenterField(grid), unrotated_field)
            immersed_grid = ImmersedBoundaryGrid(grid, GridFittedBottom(-50))
            @test_throws ArgumentError interpolate!(unrotated_field, CenterField(immersed_grid))

            cpu_grid = on_architecture(CPU(), grid)
            unrotated = LatitudeLongitudeGrid(CPU(), FT; kw...)
            shell = RotatedLatitudeLongitudeGrid(CPU(), FT; north_pole, kw...) # the rotation built as an OrthogonalSphericalShellGrid
            points = [(i, j) for i in 1-H:Nx+H, j in 1-H:Ny+H]
            C, F = Center(), Face()

            # the rotation holds the sine and cosine of the pole's latitude
            @test (cpu_grid.orientation.sinφ₀, cpu_grid.orientation.cosφ₀) == sincospi(FT(55) / 180)

            # the shell grid rotates coordinates through Cartesian rotation matrices, so they agree to a few ulps
            node_tolerance = 16 * eps(FT(180))
            angle_tolerance = 32 * eps(FT)
            close_nodes(a, b) = size(a) == size(b) && all(abs(x - y) ≤ node_tolerance for (x, y) in zip(a, b))

            for (ℓx, ℓy) in ((C, C), (F, C), (C, F), (F, F))
                # metrics and the grid's own coordinates are those of the unrotated grid
                @test all(λnode(i, cpu_grid, ℓx) == λnode(i, unrotated, ℓx) for (i, j) in points)
                @test all(φnode(j, cpu_grid, ℓy) == φnode(j, unrotated, ℓy) for (i, j) in points)

                # the nodes indexed by `i` and `j` are geographic, as on the shell grid, also where functions are evaluated
                λ_shell = [λnode(i, j, 1, shell, ℓx, ℓy, C) for (i, j) in points]
                φ_shell = [φnode(i, j, 1, shell, ℓx, ℓy, C) for (i, j) in points]
                @test close_nodes([λnode(i, j, 1, cpu_grid, ℓx, ℓy, C) for (i, j) in points], λ_shell)
                @test close_nodes([φnode(i, j, 1, cpu_grid, ℓx, ℓy, C) for (i, j) in points], φ_shell)
                @test close_nodes([ξnode(i, j, 1, cpu_grid, ℓx, ℓy, C) for (i, j) in points], λ_shell)
                @test close_nodes([ηnode(i, j, 1, cpu_grid, ℓx, ℓy, C) for (i, j) in points], φ_shell)
                @test [node(i, j, 1, cpu_grid, ℓx, ℓy, C) for (i, j) in points] ==
                      [(λnode(i, j, 1, cpu_grid, ℓx, ℓy, C), φnode(i, j, 1, cpu_grid, ℓx, ℓy, C), znode(1, cpu_grid, C)) for (i, j) in points]
                @test close_nodes(λnodes(cpu_grid, ℓx, ℓy), λnodes(shell, ℓx, ℓy))
                @test close_nodes(φnodes(cpu_grid, ℓx, ℓy), φnodes(shell, ℓx, ℓy))

                # the basis angle is undefined at the poles of the grid's own frame
                off_pole = [(i, j) for (i, j) in points if abs(φnode(j, cpu_grid, ℓy)) < 90]
                @test all(abs(rotation_angle(i, j, cpu_grid, ℓx, ℓy) - rotation_angle(i, j, shell, ℓx, ℓy)) ≤ angle_tolerance for (i, j) in off_pole)
            end

            interior_points = [(i, j) for i in 1:Nx, j in 1:Ny]
            # the metrics are computed in all the halos, also in a rebuilt grid
            for g in (cpu_grid, on_architecture(CPU(), with_halo((H, H, H), grid)))
                @test all(Δxᶠᶜᵃ(i, j, 1, g) == Δxᶠᶜᵃ(i, j, 1, shell) for (i, j) in points)
                @test all(Azᶜᶜᵃ(i, j, 1, g) == Azᶜᶜᵃ(i, j, 1, shell) for (i, j) in points)
                @test all(Δx⁻¹ᶠᶜᶜ(i, j, 1, g) == Δx⁻¹ᶠᶜᶜ(i, j, 1, shell) for (i, j) in points)
                @test all(Az⁻¹ᶜᶜᶜ(i, j, 1, g) == Az⁻¹ᶜᶜᶜ(i, j, 1, shell) for (i, j) in points)
            end

            # velocities convert between the grid's and the geographic basis as on the shell grid
            u, v = FT(0.3), FT(-0.2)
            vector_tolerance = 32 * eps(u)
            @test all(maximum(abs, intrinsic_vector(i, j, 1, cpu_grid, u, v) .- intrinsic_vector(i, j, 1, shell, u, v)) ≤ vector_tolerance for (i, j) in interior_points)
            @test all(maximum(abs, extrinsic_vector(i, j, 1, cpu_grid, u, v) .- extrinsic_vector(i, j, 1, shell, u, v)) ≤ vector_tolerance for (i, j) in interior_points)

            # the Coriolis parameter is that of the geographic latitude, from a closed form of its sine
            coriolis = HydrostaticSphericalCoriolis(FT)
            tolerance = 8 * eps(FT) * 2 * coriolis.rotation_rate
            @test all(abs(fᶠᶠᵃ(i, j, 1, cpu_grid, coriolis) - fᶠᶠᵃ(i, j, 1, shell, coriolis)) ≤ tolerance for (i, j) in points)
            @test all(abs(fᶜᶜᵃ(i, j, 1, cpu_grid, coriolis) - fᶜᶜᵃ(i, j, 1, shell, coriolis)) ≤ tolerance for (i, j) in points)
            @test any(fᶜᶜᵃ(i, j, 1, cpu_grid, coriolis) != fᶜᶜᵃ(i, j, 1, unrotated, coriolis) for (i, j) in interior_points)
        end

        @testset "Angular spacings on an OrthogonalSphericalShellGrid" begin
            # With its pole at the geographic north pole, the grid has constant angular spacings
            grid = RotatedLatitudeLongitudeGrid(size=(6, 5, 1), longitude=(0, 60), latitude=(-20, 30), z=(0, 1),
                                                north_pole=(0, 90), topology=(Bounded, Bounded, Bounded))

            for ℓx in (Center(), Face()), ℓy in (Center(), Face())
                @test λspacings(grid, ℓx, ℓy, Center())[3, 3, 1] ≈ 10
                @test φspacings(grid, ℓx, ℓy, Center())[3, 3, 1] ≈ 10
            end
        end

        @testset "Flat directions on an OrthogonalSphericalShellGrid have no halo" begin
            grid = OrthogonalSphericalShellGrid(size=(4, 4, 1), z=(0, 1), halo=(2, 2, 2),
                                                topology=(Bounded, Bounded, Flat))
            @test halo_size(grid) == (2, 2, 0)
            @test axes(CenterField(grid).data) == (-1:6, -1:6, 1:1)
        end

        for arch in archs
            for FT in float_types
                z = (0, 1)
                radius = 234.5e6

                Nx, Ny = 10, 8
                grid = ConformalCubedSpherePanelGrid(arch, FT, size=(Nx, Ny, 1); z, radius)

                # the sum of area metrics Azᶜᶜᵃ is 1/6-th of the area of the sphere
                @test sum(grid.Azᶜᶜᵃ[1:Nx, 1:Ny]) ≈ 4π * grid.radius^2 / 6

                # the sum of the distance metrics Δxᶜᶜᵃ and Δyᶜᶜᵃ that correspond to great circles
                # are 1/4-th of the circumference of the sphere's great circle

                # (for odd number of grid points, the central grid points fall on great circles)
                Nx, Ny = 11, 9
                grid = ConformalCubedSpherePanelGrid(arch, FT, size=(Nx, Ny, 1); z, radius)
                @test sum(grid.Δxᶜᶜᵃ[1:Nx, (Ny+1)÷2]) ≈ 2π * grid.radius / 4
                @test sum(grid.Δyᶜᶜᵃ[(Nx+1)÷2, 1:Ny]) ≈ 2π * grid.radius / 4

                Nx, Ny = 10, 9
                grid = ConformalCubedSpherePanelGrid(arch, FT, size=(Nx, Ny, 1); z, radius)
                @test sum(grid.Δxᶜᶜᵃ[1:Nx, (Ny+1)÷2]) ≈ 2π * grid.radius / 4

                Nx, Ny = 11, 8
                grid = ConformalCubedSpherePanelGrid(arch, FT, size=(Nx, Ny, 1); z, radius)
                @test sum(grid.Δyᶜᶜᵃ[(Nx+1)÷2, 1:Ny]) ≈ 2π * grid.radius / 4
            end
        end
    end
end

@testset "Grid slicing [slice]" begin
    @info "  Testing slice(grid, ...)"
    for arch in archs, FT in float_types
        # Surface slice of a 3D grid: the sliced (z) dimension collapses to Flat,
        # horizontal dimensions are retained with their size, halo and spacing.
        grid = RectilinearGrid(arch, FT, size=(8, 6, 4), halo=(2, 3, 1),
                               x=(0, 1), y=(0, 2), z=(0, 4),
                               topology=(Periodic, Periodic, Bounded))

        surface_grid = slice(grid, :, :, 1)
        @test topology(surface_grid) == (topology(grid, 1), topology(grid, 2), Flat)
        @test size(surface_grid) == (8, 6, 1)
        @test halo_size(surface_grid) == (2, 3, 0)
        @test architecture(surface_grid) == arch
        @test eltype(surface_grid) == FT
        @test xnodes(surface_grid, Center()) == xnodes(grid, Center())
        @test ynodes(surface_grid, Center()) == ynodes(grid, Center())

        # Slicing an already-Flat dimension is a no-op for that dimension; collapsing the
        # vertical of an (x, z) grid leaves a 1D horizontal grid (the coupling/SST case).
        xz = RectilinearGrid(arch, FT, size=(8, 4), halo=(2, 1),
                             x=(0, 1), z=(0, 4), topology=(Periodic, Flat, Bounded))
        line = slice(xz, :, :, 1)
        @test topology(line) == (topology(xz, 1), topology(xz, 2), Flat)
        @test size(line) == (8, 1, 1)
        @test line.Hx == xz.Hx
        @test xnodes(line, Center()) == xnodes(xz, Center())

        # Stretched coordinates are preserved on retained dimensions.
        zfaces = FT[0, 1, 3, 7]
        gz = RectilinearGrid(arch, FT, size=(4, 3), x=(0, 1), z=zfaces,
                             topology=(Periodic, Flat, Bounded))
        xsection = slice(gz, :, 1, :)
        @test topology(xsection) == (topology(gz, 1), Flat, topology(gz, 3))
        @test znodes(xsection, Face()) == znodes(gz, Face())

        # A collapsed dimension is a `Flat` dimension *located* at the sliced cell center, so
        # different integer indices produce grids at different positions.
        @test slice(grid, :, :, 1) != slice(grid, :, :, 2)
        @test only(znodes(slice(grid, :, :, 2), Center())) == only(znodes(grid, Center())[2:2])

        # A range retains the dimension as a `Bounded` sub-interval spanning the selected cells.
        sub = slice(grid, :, :, 2:4)
        @test topology(sub) == (topology(grid, 1), topology(grid, 2), Bounded)
        @test size(sub) == (8, 6, 3)
        @test znodes(sub, Face()) == znodes(grid, Face())[2:5]
        @test xnodes(sub, Center()) == xnodes(grid, Center())

        # A range collapses a `Periodic` dimension to `Bounded` (a window is not periodic).
        xsub = slice(grid, 2:5, :, :)
        @test topology(xsub) == (Bounded, topology(grid, 2), topology(grid, 3))
        @test size(xsub) == (4, 6, 4)
        @test xnodes(xsub, Face()) == xnodes(grid, Face())[2:6]

        # Stretched coordinates are preserved across a ranged slice.
        zsub = slice(gz, :, :, 2:3)
        @test topology(zsub) == (topology(gz, 1), topology(gz, 2), Bounded)
        @test znodes(zsub, Face()) == znodes(gz, Face())[2:4]

        # The collapsed coordinate can be set with a keyword named after it. By default the
        # Flat dimension is located at the sliced cell center; `z=0` places it at the surface.
        surface = slice(grid, :, :, 1; z=0)
        @test topology(surface) == (topology(grid, 1), topology(grid, 2), Flat)
        @test only(znodes(surface, Center())) == 0
        @test surface != slice(grid, :, :, 1)

        # `nothing` leaves the Flat dimension without a location.
        @test slice(grid, :, :, 1; z=nothing) != slice(grid, :, :, 1; z=0)

        # A horizontal coordinate keyword collapses and locates that dimension.
        @test only(xnodes(slice(grid, 2, :, :; x=1//4), Center())) == 1//4

        # A coordinate keyword is only valid for a collapsed (Integer-indexed) dimension.
        @test_throws ArgumentError slice(grid, :, :, :; z=0)
        @test_throws ArgumentError slice(grid, :, :, 2:4; z=0)
    end
end

@testset "Grid slicing [slice] — LatitudeLongitudeGrid" begin
    @info "  Testing slice(::LatitudeLongitudeGrid, ...)"
    for arch in archs, FT in float_types
        llg = LatitudeLongitudeGrid(arch, FT, size=(36, 18, 5), halo=(3, 3, 2),
                                    longitude=(-180, 180), latitude=(-80, 80), z=(-1000, 0),
                                    topology=(Periodic, Bounded, Bounded))

        sst_grid = slice(llg, :, :, 1)
        @test sst_grid isa LatitudeLongitudeGrid
        @test topology(sst_grid) == (Periodic, Bounded, Flat)
        @test size(sst_grid) == (36, 18, 1)
        @test halo_size(sst_grid) == (3, 3, 0)
        @test architecture(sst_grid) == arch
        @test eltype(sst_grid) == FT
        @test sst_grid.radius == llg.radius
        @test λnodes(sst_grid, Center()) == λnodes(llg, Center())
        @test φnodes(sst_grid, Center()) == φnodes(llg, Center())
        # Latitude-dependent horizontal metrics are retained and finite.
        @test all(isfinite, xspacings(sst_grid, Center(), Center()))

        # The vertical coordinate of the collapsed dimension can be set with `z`.
        surface = slice(llg, :, :, 5; z=0)
        @test only(znodes(surface, Center())) == 0
        @test surface != slice(llg, :, :, 5)
        # A coordinate keyword is only valid for a collapsed (Integer-indexed) dimension.
        @test_throws ArgumentError slice(llg, :, :, :; z=0)
    end
end
