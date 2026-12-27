# Virtual CPU devices, one process. The device count must be set before Reactant starts.
ENV["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

using Reactant, CUDA, Oceananigans, Test
using Oceananigans.Architectures: ReactantState
using Oceananigans.BoundaryConditions: fill_halo_regions!

Reactant.set_default_backend("cpu")

const OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)

polar_grid(arch, H) = LatitudeLongitudeGrid(arch, Float64; size = (56 - 2H, 56 - 2H, 4), halo = (H, H, 2), z = (0, 1),
                                            longitude = (0, 360), latitude = (-90, 90), topology = (Periodic, Bounded, Bounded))

count_messages(hlo, kinds) = sum(count(Regex(" $kind(-start)?\\("), hlo) for kind in kinds)

# Both numbers of nodes with their halos are multiples of the numbers of tiles
@testset "Halos across the poles on $(px)x$py devices, halo $H, $location" for (px, py) in ((1, 4), (2, 2), (4, 2)), H in (1, 3),
                                                                             location in ((Face, Center, Center), (Center, Face, Center), (Center, Center, Face))
    arch = Distributed(ReactantState(); devices = Reactant.devices()[1:px*py], partition = Partition(px, py))
    serial = Field{location...}(polar_grid(CPU(), H))
    sharded = Field{location...}(polar_grid(arch, H))
    values = reshape(sin.(1.0:length(parent(serial))), size(parent(serial)))
    stored = axes(parent(sharded))   # a sharded field at faces stores one halo row or level fewer
    copyto!(parent(serial), values)
    copyto!(parent(sharded), values[stored...])

    fill_halo_regions!(serial)
    compiled_fill! = @compile compile_options = OceananigansReactantExt.reactant_compile_options(arch) fill_halo_regions!(sharded)
    compiled_fill!(sharded)

    @test Array(parent(sharded)) == parent(serial)[stored...]
    hlo = string(first(Reactant.XLA.get_hlo_modules(compiled_fill!.exec)))
    @test count_messages(hlo, ("all-to-all", "all-gather", "all-reduce")) == 0
    @test count_messages(hlo, ("collective-permute",)) == (px == 1 ? 0 : 5)   # three across the poles and two of the periodic halos
end
