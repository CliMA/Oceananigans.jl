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

skip_normal_flow!(field) = fill_halo_regions!(field; fill_normal_flow_bcs = false)

# Both numbers of nodes with their halos are multiples of the numbers of tiles
@testset "Halos across the poles on $(px)x$py devices, halo $H, $location" for (px, py) in ((1, 4), (2, 2), (4, 2)), H in (1, 3),
                                                                             location in ((Face, Center, Center), (Center, Face, Center), (Center, Center, Face),
                                                                                          (Center, Center, Nothing), (Center, Face, Nothing))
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

    # The faces at the poles are filled with the other halos also where normal flow is skipped
    if location[2] === Face && H == 3
        copyto!(parent(serial), values)
        copyto!(parent(sharded), values[stored...])
        skip_normal_flow!(serial)
        skip_normal_flow!(sharded)
        @test Array(parent(sharded)) == parent(serial)[stored...]
    end
end

# One device reads the rows across the poles as slices too, for one field and for a tuple of fields
@testset "Halos across the poles on one device, halo $H, fill_normal_flow_bcs=$fill_normal_flow_bcs" for H in (1, 3), fill_normal_flow_bcs in (true, false)
    fields(grid) = (Field{Face, Center, Center}(grid), Field{Center, Face, Center}(grid), Field{Center, Center, Face}(grid),
                    Field{Center, Center, Nothing}(grid), CenterField(grid), CenterField(grid))
    serial, compiled = fields(polar_grid(CPU(), H)), fields(polar_grid(ReactantState(), H))
    for (a, b) in zip(serial, compiled)
        values = reshape(sin.(1.0:length(parent(a))), size(parent(a)))
        copyto!(parent(a), values)
        copyto!(parent(b), values)
    end

    function fill!(fields)
        foreach(field -> fill_halo_regions!(field; fill_normal_flow_bcs), fields[1:4])
        fill_halo_regions!(fields[5:6]; fill_normal_flow_bcs)
        return nothing
    end

    fill!(serial)
    compiled_fill! = @compile compile_options = OceananigansReactantExt.reactant_compile_options() fill!(compiled)
    compiled_fill!(compiled)

    @test all(Array(parent(b)) == parent(a) for (a, b) in zip(serial, compiled))
    @test count_messages(string(first(Reactant.XLA.get_hlo_modules(compiled_fill!.exec))), ("gather", "scatter")) == 0
end
