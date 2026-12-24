# Virtual CPU devices, one process. The device count must be set before Reactant starts.
ENV["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

using Reactant, CUDA, Enzyme, Oceananigans, Random, Test
using Oceananigans.Architectures: ReactantState
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: bound_seam_halos!, fill_seams!, fill_unowned_nodes!, owned_weights, unowned_node_interpolation, yin_yang_interpolation
using Oceananigans.Utils: getregion

Reactant.set_default_backend("cpu")

const OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)
const compile_options = OceananigansReactantExt.reactant_compile_options()

tupled(fields) = fields isa Tuple ? fields : (fields,)
panel_data(field, r) = parent(getregion(field.data, r))
panels(fields) = [panel_data(field, r) for field in tupled(fields), r in 1:2]
all_panels(cases) = reduce(vcat, vec.(panels.(cases)))
distinct_shards(array) = length(unique(array.sharding.device_to_array_slices))
horizontal_slices(array) = [slices[1:2] for slices in array.sharding.device_to_array_slices]

# Whether Yang is split along the other axes of the mesh of devices than Yin
transposed_yang(grid) = getregion(grid, 2).architecture.connectivity isa OceananigansReactantExt.Architectures.TransposedMesh

# On a sharded grid the last face of a bounded direction is a halo node, so that a field at vertical faces
# holds one level fewer than on a serial grid: its uppermost halo level. The top face itself is shared.
function shared_levels(serial, sharded)
    @test size(serial, 3) - size(sharded, 3) in (0, 1)
    return serial[:, :, 1:size(sharded, 3)]
end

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

# The fields of `cases` are filled together: their unowned nodes, their halos, and the bounds of the first
fill_together!(cases) = fill_seams!(cases; unowned_nodes = true, bounded = (first(cases),))

# One all-to-all serves all the fields of a call, with the values of the fills of one field after the other
function test_seams(make_cases, serial_grid, sharded_grid, immersed, rtol)
    serial, sharded, serial_together = make_cases(serial_grid), make_cases(sharded_grid), make_cases(serial_grid)
    set_panels!(serial, sharded, smooth_values)
    set_panels!(serial, serial_together, smooth_values)
    fill_all!(serial)
    bound_seam_halos!(first(serial))

    # On a serial grid the fields are filled one after the other
    fill_together!(serial_together)
    @test all(a == b for (a, b) in zip(all_panels(serial), all_panels(serial_together)))

    compiled_fill! = @compile compile_options = compile_options fill_together!(sharded)
    test_messages(compiled_fill!, 1, immersed)
    compiled_fill!(sharded)

    for (a, b) in zip(all_panels(serial), all_panels(sharded))
        @test Array(b) ≈ shared_levels(a, b) rtol = rtol
    end

    return nothing
end

# Every table of both interpolations reads the same donors of each panel
function test_shared_donors(grid)
    tables = [getfield(interpolation, name) for interpolation in (yin_yang_interpolation(grid), unowned_node_interpolation(grid))
              for name in fieldnames(typeof(interpolation))]
    @test all(table.panels[r].donors === first(tables).panels[r].donors for table in tables, r in 1:2)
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

        # Each device holds the tile (a, b) of Yin and the tile (b, a) of Yang
        c = CenterField(sharded_grid)
        @test horizontal_slices(panel_data(c, 2))[[1, 3, 2, 4]] == horizontal_slices(panel_data(c, 1))
        @test distinct_shards(panel_data(c, 2)) == 4

        for (w, sharded_w) in zip(panels(owned_weights(serial_grid)), panels(owned_weights(sharded_grid)))
            @test Array(sharded_w) == w
        end

        test_shared_donors(sharded_grid)
        test_fills(make_cases, serial_grid, sharded_grid, immersed, FT == Float64 ? 1e-12 : 1f-4)
        test_seams(prognostic_fields, serial_grid, sharded_grid, immersed, FT == Float64 ? 1e-12 : 1f-4)
        FT == Float64 && test_transposed_fills(tracer_and_velocities, serial_grid, sharded_grid, immersed)
    end

    # Devices in a row: Yang is split in y where the devices divide its 48 rows, and as Yin where they do not divide 54
    @testset "Yang $(transposed ? "split in y" : "split as Yin") over 4 × 1 devices" for (size, halo, transposed) in
            (((96, 32, 6), (5, 5, 4), true), ((102, 34, 6), (5, 6, 4), false))
        arch = Distributed(ReactantState(); partition = Partition(4, 1))
        kw = (; size, z = (-1000, 0), halo, stencil_width = 2)
        serial_grid, sharded_grid = YinYangGrid(CPU(); kw...), YinYangGrid(arch; kw...)
        @test transposed_yang(sharded_grid) == transposed

        serial, sharded = tracer_and_velocities(serial_grid), tracer_and_velocities(sharded_grid)
        set_panels!(serial, sharded, smooth_values)
        fill_all!(serial)
        compiled_fill! = @compile compile_options = compile_options fill_all!(sharded)
        test_messages(compiled_fill!, 2length(sharded), false)
        compiled_fill!(sharded)

        for (a, b) in zip(all_panels(serial), all_panels(sharded))
            @test distinct_shards(b) == 4
            @test Array(b) ≈ a rtol = 1e-12
        end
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
