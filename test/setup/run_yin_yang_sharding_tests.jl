# Virtual CPU devices, one process. The device count must be set before Reactant starts.
ENV["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

using Reactant, CUDA, Enzyme, Oceananigans, Random, Test
using Oceananigans.Architectures: ReactantState
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: bound_seam_halos!, fill_unowned_nodes!
using Oceananigans.Utils: getregion

Reactant.set_default_backend("cpu")

const OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)
const compile_options = OceananigansReactantExt.reactant_compile_options()

tupled(fields) = fields isa Tuple ? fields : (fields,)
panel_data(field, r) = parent(getregion(field.data, r))
panels(fields) = [panel_data(field, r) for field in tupled(fields), r in 1:2]
all_panels(cases) = reduce(vcat, vec.(panels.(cases)))
distinct_shards(array) = length(unique(array.sharding.device_to_array_slices))

# On a sharded grid the last face of a bounded direction is a halo node, so that a field at vertical faces
# holds one level fewer than on a serial grid
shared_levels(serial, sharded) = serial[:, :, 1:size(sharded, 3)]

# The same values on a serial and a sharded grid, halos and immersed nodes included
function set_panels!(serial, sharded, values)
    for (a, b) in zip(all_panels(serial), all_panels(sharded))
        copyto!(a, values(a))
        copyto!(b, shared_levels(a, b))
    end
    return nothing
end

smooth_values(a) = [sinpi(3i / size(a, 1) + length(a)) * cospi(2j / size(a, 2)) + k / 7 for i in axes(a, 1), j in axes(a, 2), k in axes(a, 3)]

# Each of `cases` is a field or a pair of velocities. The two fills write different nodes.
fill_all!(cases) = (foreach(fill_unowned_nodes!, cases); foreach(fill_halo_regions!, cases); nothing)

# Both panels, and both components of velocity, share the all-to-all of a fill. Reverse mode repeats the fill and adds its
# transpose, one all-to-all each.
# Finding the immersed receivers of velocities reads the neighbouring cells of the bottom, by collective permutes.
function test_messages(compiled, all_to_alls, immersed)
    hlo = string(first(Reactant.XLA.get_hlo_modules(compiled.exec)))
    @test count(r" all-to-all(-start)?\(", hlo) == all_to_alls
    @test !occursin(r" (all-gather|all-reduce|collective-broadcast|reduce-scatter)(-start)?\(", hlo)
    @test immersed || !occursin(r" collective-permute(-start)?\(", hlo)
    return nothing
end

# The seam halos of `bounded` are clamped as they are, rather than filled first, so that the bounds bind
fill_and_bound!(cases, bounded) = (fill_all!(cases); foreach(bound_seam_halos!, bounded); nothing)

function test_fills(make_cases, serial_grid, sharded_grid, immersed, rtol)
    cases(grid) = (make_cases(grid), (CenterField(grid), ZFaceField(grid)))
    serial, serial_bounded = cases(serial_grid)
    sharded, sharded_bounded = cases(sharded_grid)
    set_panels!((serial..., serial_bounded...), (sharded..., sharded_bounded...), smooth_values)

    # A fill that does nothing cannot pass
    for (fill!, fields) in ((fill_unowned_nodes!, serial), (fill_halo_regions!, serial), (bound_seam_halos!, serial_bounded))
        before = copy.(all_panels(fields))
        foreach(fill!, fields)
        @test all(maximum(abs, a .- b) > 0.1 for (a, b) in zip(before, all_panels(fields)))
    end

    compiled_fill! = @compile compile_options = compile_options fill_and_bound!(sharded, sharded_bounded)
    test_messages(compiled_fill!, 2length(sharded) + length(sharded_bounded), immersed)
    compiled_fill!(sharded, sharded_bounded)

    for (a, b) in zip(all_panels((serial..., serial_bounded...)), all_panels((sharded..., sharded_bounded...)))
        @test distinct_shards(b) == 4
        @test Array(b) ≈ shared_levels(a, b) rtol = rtol
    end

    return nothing
end

weighted_sum(cases, weights) = sum(sum(a .* w) for (a, w) in zip(all_panels(cases), all_panels(weights)))

function weighted_fill(cases, weights)
    fill_all!(cases)
    return weighted_sum(cases, weights)
end

function transposed_fill!(cases, transposed, weights)
    Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.Reverse), weighted_fill, Enzyme.Active,
                    Enzyme.Duplicated(cases, transposed), Enzyme.Const(weights))
    return nothing
end

# The fills `J` are linear. Reverse mode gives `Jᵀ w`, which is checked through `⟨Jᵀ w, v⟩ = ⟨w, J v⟩` with the
# serial `J v`.
function test_transposed_fills(make_cases, serial_grid, sharded_grid, immersed)
    rng = Xoshiro(1)
    random_values(a) = randn(rng, eltype(a), size(a))
    w, v = make_cases(serial_grid), make_cases(serial_grid)
    sharded_w, sharded_v, transposed = make_cases(sharded_grid), make_cases(sharded_grid), make_cases(sharded_grid)
    set_panels!(w, sharded_w, random_values)
    set_panels!(v, sharded_v, random_values)
    v₀ = map(case -> copy.(panels(case)), v)
    fill_all!(v)

    compiled_transposed_fill! = @compile compile_options = compile_options transposed_fill!(sharded_v, transposed, sharded_w)
    test_messages(compiled_transposed_fill!, 4length(sharded_v), immersed)
    compiled_transposed_fill!(sharded_v, transposed, sharded_w)

    inner_product(as, bs) = sum(sum(a .* b) for (a, b) in zip(as, bs))
    for n in eachindex(v)
        Jᵀw = Array.(panels(transposed[n]))
        @test inner_product(Jᵀw, v₀[n]) ≈ inner_product(panels(w[n]), panels(v[n])) rtol = 1e-10
        @test maximum(maximum(abs, a .- b) for (a, b) in zip(Jᵀw, panels(w[n]))) > 0.1
    end

    return nothing
end

# Islands across the edges of the panels, and a ridge
seabed(λ, φ) = -1000 + 1100 * exp(-((φ - 50)^2 + 6000 * sind((λ - 135) / 2)^2 * cosd(φ)^2) / 300) +
               700 * exp(-((φ + 20)^2 + (λ - 60)^2) / 200) + 500 * cosd(3λ)^2 * exp(-(φ - 10)^2 / 100)

velocities(grid, LZ) = (Field{Face, Center, LZ}(grid), Field{Center, Face, LZ}(grid))
free_surface(grid) = Field{Center, Center, Face}(grid; indices = (:, :, size(grid, 3) + 1))

prognostic_fields(grid) = (CenterField(grid), velocities(grid, Center), free_surface(grid))
tracer_and_velocities(grid) = (CenterField(grid), velocities(grid, Center))

fields_at_every_location(grid) = (prognostic_fields(grid)..., velocities(grid, Nothing), XFaceField(grid), YFaceField(grid),
                                  ZFaceField(grid), Field{Face, Face, Center}(grid))

@testset "Exchange between the panels of a sharded YinYangGrid" begin
    sharded_arch = Distributed(ReactantState(); partition = Partition(2, 2))

    @testset "$FT, $stencil_width × $stencil_width stencils, immersed: $immersed" for (FT, stencil_width, immersed, make_cases) in
            ((Float64, 2, false, fields_at_every_location),
             (Float32, 4, false, prognostic_fields),
             (Float64, 4, true, fields_at_every_location))

        kw = (size = (96, 32, 6), z = (-1000, 0), halo = (5, 5, 4), stencil_width)
        build(arch) = immersed ? ImmersedBoundaryGrid(YinYangGrid(arch, FT; kw...), GridFittedBottom(seabed)) : YinYangGrid(arch, FT; kw...)
        serial_grid, sharded_grid = build(CPU()), build(sharded_arch)

        test_fills(make_cases, serial_grid, sharded_grid, immersed, FT == Float64 ? 1e-12 : 1f-4)
        FT == Float64 && test_transposed_fills(tracer_and_velocities, serial_grid, sharded_grid, immersed)
    end

    # Outside compiled code, and on a single device
    @testset "Eager fill on $(summary(arch))" for arch in (sharded_arch, ReactantState())
        kw = (size = (96, 32, 6), z = (-1000, 0), halo = (5, 5, 4))
        serial, reactant = CenterField(YinYangGrid(CPU(); kw...)), CenterField(YinYangGrid(arch; kw...))
        set_panels!((serial,), (reactant,), smooth_values)
        fill_halo_regions!(serial)
        fill_halo_regions!(reactant)
        @test all(Array(b) ≈ a for (a, b) in zip(panels(serial), panels(reactant)))
    end

    # A single column, whose horizontal directions have no coordinates
    column = RectilinearGrid(sharded_arch; size = 4, z = (0, 1), topology = (Flat, Flat, Bounded))
    @test size(column) == (1, 1, 4)

    # Panels that the devices do not divide evenly
    @test_throws ArgumentError YinYangGrid(Distributed(ReactantState(); partition = Partition(4, 1));
                                           size = (96, 32, 6), z = (-1000, 0), halo = (5, 5, 4))
end
