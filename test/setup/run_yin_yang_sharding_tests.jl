# Virtual CPU devices, one process. The device count must be set before Reactant starts.
ENV["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

using Reactant, CUDA, Oceananigans, Test
using Oceananigans.Architectures: ReactantState
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: dependent_node_interpolation, fill_dependent_nodes!
using Oceananigans.Utils: getregion

Reactant.set_default_backend("cpu")

const OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)
const compile_options = OceananigansReactantExt.reactant_compile_options()

panel_data(field, r) = parent(getregion(field.data, r))
distinct_shards(array) = length(unique(array.sharding.device_to_array_slices))

function test_fields(grid)
    fields = (c = CenterField(grid), u = XFaceField(grid), v = YFaceField(grid))
    for (n, field) in enumerate(fields), r in 1:2
        data = panel_data(field, r)
        Nx, Ny, Nz = size(data)
        values = [sinpi(3i / Nx + n + r) * cospi(2j / Ny) + k / 7 for i in 1:Nx, j in 1:Ny, k in 1:Nz]
        copyto!(data, values)
    end
    return fields
end

# `fill!` changes a scalar and a horizontal vector on the sharded grid as on the serial grid
function test_sharded_fill(fill!, serial_grid, sharded_grid)
    serial = test_fields(serial_grid)
    sharded = test_fields(sharded_grid)

    fill!(serial.c)
    fill!((serial.u, serial.v))

    fill_scalar! = @compile compile_options = compile_options fill!(sharded.c)
    fill_vector! = @compile compile_options = compile_options fill!((sharded.u, sharded.v))
    fill_scalar!(sharded.c)
    fill_vector!((sharded.u, sharded.v))

    for name in keys(serial), r in 1:2
        data = panel_data(sharded[name], r)
        @test distinct_shards(data) == 4
        @test Array(data) ≈ panel_data(serial[name], r) rtol = 1e-14
    end

    # The panels exchange the values they interpolate, and no panel is gathered
    scalar_hlo = string(@code_xla compile_options = compile_options fill!(sharded.c))
    vector_hlo = string(@code_xla compile_options = compile_options fill!((sharded.u, sharded.v)))
    for hlo in (scalar_hlo, vector_hlo)
        @test occursin("all-reduce", hlo)
        @test !occursin("all-gather", hlo)
        @test !occursin("all-to-all", hlo)
    end
    return nothing
end

@testset "Sharded YinYangGrid" begin
    kw = (size = (96, 32, 4), z = (-1000, 0), halo = (5, 5, 4), overlap = 3, stencil_width = 2)
    serial_grid = YinYangGrid(CPU(); kw...)
    sharded_grid = YinYangGrid(Distributed(ReactantState(); partition = Partition(2, 2)); kw...)

    @testset "Halo filling" begin
        test_sharded_fill(fill_halo_regions!, serial_grid, sharded_grid)
    end

    @testset "Filling of the dependent nodes" begin
        @test length(dependent_node_interpolation(serial_grid).center_center) > 0
        test_sharded_fill(fill_dependent_nodes!, serial_grid, sharded_grid)
    end
end
