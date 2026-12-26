# Virtual CPU devices, one process. The device count must be set before Reactant starts.
ENV["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

using Reactant, CUDA, Oceananigans, Test
using Oceananigans.Architectures: ReactantState
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.OrthogonalSphericalShellGrids: RotatedLatitudeLongitudeGrid

Reactant.set_default_backend("cpu")

const OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)

bounded_grid(arch, Nx, H) = RotatedLatitudeLongitudeGrid(arch, Float64; size = (Nx, 22, 4), halo = (H, H, 2), z = (0, 1),
                                                         topology = (Bounded, Bounded, Bounded), latitude = (-50, 50),
                                                         longitude = (-140, 140), north_pole = (0, 90))

messages(hlo) = sum(count(Regex(" $kind(-start)?\\("), hlo) for kind in ("all-to-all", "all-gather", "all-reduce", "collective-permute"))

# Both numbers of nodes with their halos are multiples of the numbers of tiles
@testset "No-flux halos on $(px)x$py devices, halo $H, vertical location $ℓz" for (px, py, Nx) in ((2, 2, 54), (4, 2, 58), (1, 2, 54)), H in (1, 3), ℓz in (Center, Nothing)
    Nx = Nx + 2 * (3 - H)
    arch = Distributed(ReactantState(); devices = Reactant.devices()[1:px*py], partition = Partition(px, py))
    serial = Field{Center, Center, ℓz}(bounded_grid(CPU(), Nx, H))
    sharded = Field{Center, Center, ℓz}(bounded_grid(arch, Nx, H))
    values = reshape(sin.(1.0:length(parent(serial))), size(parent(serial)))
    copyto!(parent(serial), values)
    copyto!(parent(sharded), values)

    fill_halo_regions!(serial)
    compiled_fill! = @compile compile_options = OceananigansReactantExt.reactant_compile_options(arch) fill_halo_regions!(sharded)
    compiled_fill!(sharded)

    @test Array(parent(sharded)) == parent(serial)
    @test messages(string(first(Reactant.XLA.get_hlo_modules(compiled_fill!.exec)))) == 0
end

# The warnings that the compiled fill of a field of `Nx` × 22 cells on 4 × 1 devices gives
function fill_warnings(Nx, H)
    arch = Distributed(ReactantState(); devices = Reactant.devices()[1:4], partition = Partition(4, 1))
    c = CenterField(bounded_grid(arch, Nx, H))
    logs, _ = Test.collect_test_logs(min_level = Base.CoreLogging.Warn) do
        for _ in 1:2
            @compile compile_options = OceananigansReactantExt.reactant_compile_options(arch) fill_halo_regions!(c)
        end
    end
    return [log.message for log in logs if occursin("not filled tile by tile", log.message)]
end

@testset "Tiles too small for their halos warn once" begin
    @test isempty(fill_warnings(58, 3)) # tiles of 16 nodes
    small = fill_warnings(18, 3)        # tiles of 6 nodes, two halos
    @test length(small) == 1
    @test occursin("24 × 28 × 8 nodes", only(small)) && occursin("4 × 1 devices", only(small))
end
