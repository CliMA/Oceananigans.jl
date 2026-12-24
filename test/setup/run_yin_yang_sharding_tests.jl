# Virtual CPU devices, one process. The device count must be set before Reactant starts.
ENV["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

using Reactant, CUDA, Enzyme, Oceananigans, Random, Test
using Oceananigans.Architectures: ReactantState
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: fill_unowned_nodes!
using Oceananigans.Utils: getregion

Reactant.set_default_backend("cpu")

const OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)
const compile_options = OceananigansReactantExt.reactant_compile_options()

tupled(fields) = fields isa Tuple ? fields : (fields,)
panel_data(field, r) = parent(getregion(field.data, r))
panels(fields) = [panel_data(field, r) for field in tupled(fields), r in 1:2]
distinct_shards(array) = length(unique(array.sharding.device_to_array_slices))

# On a sharded grid the last face of a bounded direction is a halo node, so that a field at vertical faces
# holds one level fewer than on a serial grid
shared_levels(serial, sharded) = serial[:, :, 1:size(sharded, 3)]

# The same values on a serial and a sharded grid, halos and immersed nodes included
function set_panels!(serial, sharded, values)
    for (a, b) in zip(panels(serial), panels(sharded))
        copyto!(a, values(a))
        copyto!(b, shared_levels(a, b))
    end
    return nothing
end

smooth_values(a) = [sinpi(3i / size(a, 1) + length(a)) * cospi(2j / size(a, 2)) + k / 7 for i in axes(a, 1), j in axes(a, 2), k in axes(a, 3)]

# Each device exchanges messages with one other device at a time, and no array is gathered or reduced over all
only_pairwise_messages(hlo) = occursin("collective-permute", hlo) && !occursin("all-gather", hlo) && !occursin("all-reduce", hlo)

function test_fill(fill!, make_fields, serial_grid, sharded_grid, rtol)
    serial, sharded = make_fields(serial_grid), make_fields(sharded_grid)
    set_panels!(serial, sharded, smooth_values)
    before = copy.(panels(serial))
    fill!(serial)

    # A fill that does nothing cannot pass
    @test all(maximum(abs, a .- b) > 0.1 for (a, b) in zip(before, panels(serial)))

    @test only_pairwise_messages(string(@code_xla compile_options = compile_options fill!(sharded)))
    compiled_fill! = @compile compile_options = compile_options fill!(sharded)
    @test all(distinct_shards(b) == 4 for b in panels(sharded))
    compiled_fill!(sharded)
    @test all(distinct_shards(b) == 4 for b in panels(sharded))

    for (a, b) in zip(panels(serial), panels(sharded))
        @test Array(b) ≈ shared_levels(a, b) rtol = rtol
    end

    return nothing
end

weighted_sum(field, weights) = sum(panel_data(field, 1) .* panel_data(weights, 1)) + sum(panel_data(field, 2) .* panel_data(weights, 2))
weighted_sum(fields::Tuple, weights::Tuple) = weighted_sum(fields[1], weights[1]) + weighted_sum(fields[2], weights[2])

function weighted_fill(fields, weights, fill!)
    fill!(fields)
    return weighted_sum(fields, weights)
end

function transposed_fill!(fields, transposed, weights, fill!)
    Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.Reverse), weighted_fill, Enzyme.Active,
                    Enzyme.Duplicated(fields, transposed), Enzyme.Const(weights), Enzyme.Const(fill!))
    return nothing
end

# A fill `J` is linear. Reverse mode gives `Jᵀ w`, which is checked through `⟨Jᵀ w, v⟩ = ⟨w, J v⟩` with the serial `J v`.
function test_transposed_fill(fill!, make_fields, serial_grid, sharded_grid)
    rng = Xoshiro(1)
    random_values(a) = randn(rng, eltype(a), size(a))
    w, v = make_fields(serial_grid), make_fields(serial_grid)
    sharded_w, sharded_v, transposed = make_fields(sharded_grid), make_fields(sharded_grid), make_fields(sharded_grid)
    set_panels!(w, sharded_w, random_values)
    set_panels!(v, sharded_v, random_values)
    v₀ = copy.(panels(v))
    fill!(v)

    @test only_pairwise_messages(string(@code_xla compile_options = compile_options transposed_fill!(sharded_v, transposed, sharded_w, fill!)))
    compiled_transposed_fill! = @compile compile_options = compile_options transposed_fill!(sharded_v, transposed, sharded_w, fill!)
    compiled_transposed_fill!(sharded_v, transposed, sharded_w, fill!)

    Jᵀw = Array.(panels(transposed))
    @test sum(sum(a .* b) for (a, b) in zip(Jᵀw, v₀)) ≈ sum(sum(a .* b) for (a, b) in zip(panels(w), panels(v))) rtol = 1e-10
    @test maximum(maximum(abs, a .- b) for (a, b) in zip(Jᵀw, panels(w))) > 0.1

    return nothing
end

# Islands across the edges of the panels, and a ridge
seabed(λ, φ) = -1000 + 1100 * exp(-((φ - 50)^2 + 6000 * sind((λ - 135) / 2)^2 * cosd(φ)^2) / 300) +
               700 * exp(-((φ + 20)^2 + (λ - 60)^2) / 200) + 500 * cosd(3λ)^2 * exp(-(φ - 10)^2 / 100)

scalar(LX, LY, LZ; kw...) = grid -> Field{LX, LY, LZ}(grid; kw...)
vector(LZ) = grid -> (Field{Face, Center, LZ}(grid), Field{Center, Face, LZ}(grid))

@testset "Exchange between the panels of a sharded YinYangGrid" begin
    arch = Distributed(ReactantState(); partition = Partition(2, 2))
    Nz = 6
    free_surface = scalar(Center, Center, Face; indices = (:, :, Nz + 1))
    tracer, velocities = scalar(Center, Center, Center), vector(Center)
    every_location = (tracer, scalar(Face, Center, Center), scalar(Center, Face, Center), scalar(Face, Face, Center),
                      scalar(Center, Center, Face), free_surface, velocities, vector(Nothing))

    @testset "$FT, $stencil_width × $stencil_width stencils, immersed: $immersed" for (FT, stencil_width, immersed, fields) in
            ((Float64, 2, false, every_location),
             (Float32, 4, false, (tracer, free_surface, velocities)),
             (Float64, 4, true, every_location))

        kw = (size = (96, 32, Nz), z = (-1000, 0), halo = (5, 5, 4), stencil_width)
        build(arch) = immersed ? ImmersedBoundaryGrid(YinYangGrid(arch, FT; kw...), GridFittedBottom(seabed)) : YinYangGrid(arch, FT; kw...)
        serial_grid, sharded_grid = build(CPU()), build(arch)
        rtol = FT == Float64 ? 1e-12 : 1f-4

        for make_fields in fields, fill! in (fill_halo_regions!, fill_unowned_nodes!)
            test_fill(fill!, make_fields, serial_grid, sharded_grid, rtol)
        end

        if FT == Float64
            for make_fields in (tracer, velocities), fill! in (fill_halo_regions!, fill_unowned_nodes!)
                test_transposed_fill(fill!, make_fields, serial_grid, sharded_grid)
            end
        end
    end

    # Panels that the devices do not divide evenly
    @test_throws ArgumentError YinYangGrid(Distributed(ReactantState(); partition = Partition(4, 1));
                                           size = (96, 32, Nz), z = (-1000, 0), halo = (5, 5, 4), stencil_width = 4)
end
