# Virtual CPU devices, one process. The device count must be set before Reactant starts.
ENV["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

using Reactant, CUDA, Oceananigans, Test
using Oceananigans.Architectures: ReactantState
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.OrthogonalSphericalShellGrids: RotatedLatitudeLongitudeGrid

Reactant.set_default_backend("cpu")

const OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)
const compile_options = OceananigansReactantExt.reactant_compile_options(Distributed(ReactantState(); partition = Partition(2, 2)))

bounded_grid(arch, Nx, H) = RotatedLatitudeLongitudeGrid(arch, Float64; size = (Nx, 22, 4), halo = (H, H, 2), z = (0, 1),
                                                         topology = (Bounded, Bounded, Bounded), latitude = (-50, 50),
                                                         longitude = (-140, 140), north_pole = (0, 90))

messages(hlo) = sum(count(Regex(" $kind(-start)?\\("), hlo) for kind in ("all-to-all", "all-gather", "all-reduce", "collective-permute"))

# Both numbers of nodes with their halos are multiples of the numbers of tiles
@testset "No-flux halos on $(px)x$py devices, halo $H, vertical location $ℓz" for (px, py, Nx) in ((2, 2, 54), (4, 2, 58), (1, 2, 54)), H in (1, 3), ℓz in (Center, Nothing)
    Nx = Nx + 2 * (3 - H)
    serial = Field{Center, Center, ℓz}(bounded_grid(CPU(), Nx, H))
    sharded = Field{Center, Center, ℓz}(bounded_grid(Distributed(ReactantState(); devices = Reactant.devices()[1:px*py], partition = Partition(px, py)), Nx, H))
    values = reshape(sin.(1.0:length(parent(serial))), size(parent(serial)))
    copyto!(parent(serial), values)
    copyto!(parent(sharded), values)

    fill_halo_regions!(serial)
    compiled_fill! = @compile compile_options = compile_options fill_halo_regions!(sharded)
    compiled_fill!(sharded)

    @test Array(parent(sharded)) == parent(serial)
    @test messages(string(first(Reactant.XLA.get_hlo_modules(compiled_fill!.exec)))) == 0
end
