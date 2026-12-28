# Virtual CPU devices, one process. The device count must be set before Reactant starts.
ENV["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

using Reactant, CUDA, Enzyme, Oceananigans, Random, Test
using Oceananigans.Architectures: Adapt, ReactantState, on_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: AbstractVerticalCoordinate, with_halo
using Oceananigans.MultiRegion: all_levels, bound_seam_halos!, fill_seams!, fill_unowned_nodes!, interpolate_from_other_panel!,
                                owned_weights, unowned_node_interpolation, yin_yang_interpolation, _bound_yin_yang_scalar!
using Oceananigans.Utils: StaticStridesOffsetArray, getregion

Reactant.set_default_backend("cpu")

const OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)
using .OceananigansReactantExt.MultiRegion: AllToAll, CheapestLayout, PointToPoint, SameLayout
const compile_options = OceananigansReactantExt.reactant_compile_options()
const sharded_compile_options = OceananigansReactantExt.reactant_compile_options(Distributed(ReactantState(); partition = Partition(2, 2)))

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

    compiled_fill! = @compile compile_options = sharded_compile_options fill_and_bound!(sharded, sharded_bounded)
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

    compiled_fill! = @compile compile_options = sharded_compile_options fill_together!(sharded)
    test_messages(compiled_fill!, 1, immersed)
    compiled_fill!(sharded)

    for (a, b) in zip(all_panels(serial), all_panels(sharded))
        @test Array(b) ≈ shared_levels(a, b) rtol = rtol
    end

    return nothing
end

# As `test_messages`, for the rounds of collective permutes
function test_permutes(compiled, permutes)
    hlo = string(first(Reactant.XLA.get_hlo_modules(compiled.exec)))
    @test count(r" collective-permute(-start)?\(", hlo) == permutes
    @test !occursin(r" (all-to-all|all-gather|all-reduce|collective-broadcast|reduce-scatter)(-start)?\(", hlo)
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

# Whether the compiler library has the reverse rule of `PointToPoint()` communication. The released ones do not.
const transposes_permutes = get(ENV, "REACTANT_TRANSPOSES_PERMUTES", "false") == "true"

# The fills `J` are linear. Reverse mode gives `Jᵀ w`, which is checked through `⟨Jᵀ w, v⟩ = ⟨w, J v⟩` with the
# serial `J v`.
function test_transposed_fills(test_reverse_messages, make_cases, serial_grid, sharded_grid)
    rng = Xoshiro(1)
    random_values(a) = randn(rng, eltype(a), size(a))
    w, v = make_cases(serial_grid), make_cases(serial_grid)
    sharded_w, sharded_v = make_cases(sharded_grid), make_cases(sharded_grid)
    transposed = Enzyme.make_zero(sharded_v) # on a grid of its own, which reverse mode adds the slopes of the weights to
    set_panels!(w, sharded_w, random_values)
    set_panels!(v, sharded_v, random_values)
    v₀ = map(case -> copy.(panels(case)), v)
    fill_all!(v)

    compiled_transposed_fill! = @compile compile_options = sharded_compile_options transposed_fill!(sharded_v, transposed, sharded_w)
    test_reverse_messages(compiled_transposed_fill!, 4length(sharded_v))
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

# A vertical coordinate that only the package defining it knows, with the height of the terrain
struct TerrainCoordinate{F, C, H} <: AbstractVerticalCoordinate
    faces :: F
    decay :: C
    height :: H
end

Adapt.adapt_structure(to, z::TerrainCoordinate) =
    TerrainCoordinate(Adapt.adapt(to, z.faces), Adapt.adapt(to, z.decay), Adapt.adapt(to, z.height))

@testset "Vertical coordinate of another package over $px × $py devices" for (px, py) in ((2, 2), (4, 1), (1, 4))
    arch = Distributed(ReactantState(); partition = Partition(px, py))
    nx, ny, Hx, Hy = 24, 32, 3, 4   # nx and ny include the halos
    z = TerrainCoordinate(StaticStridesOffsetArray(collect(0.0:4.0), -1),
                          StaticStridesOffsetArray(rand(1, 1, 5), 0, 0, -1),
                          StaticStridesOffsetArray(rand(nx, ny, 1), -Hx, -Hy, 0))
    sharded = OceananigansReactantExt.Grids.shard_vertical_discretization(arch, z)
    @test sharded isa TerrainCoordinate

    for name in fieldnames(TerrainCoordinate)
        a, b = getfield(z, name), getfield(sharded, name)
        @test axes(a) == axes(b)
        @test Array(parent(b)) == parent(a)
        @test distinct_shards(parent(b)) == (name === :height ? 4 : 1)
    end
    @test all(length.(slices) == (nx ÷ px, ny ÷ py) for slices in horizontal_slices(parent(sharded.height)))
end

# As the vertical velocity at a sloping surface: the last column and row of a panel read halos of u and v
@inline surface_velocity(i, j, grid, clock, fields) = @inbounds fields.u[i+1, j, 1] + 2 * fields.v[i, j+1, 1]

function surface_flow(grid)
    bottom = NormalFlowBoundaryCondition(surface_velocity; discrete_form = true)
    w = ZFaceField(grid; boundary_conditions = FieldBoundaryConditions(grid, (Center(), Center(), Face()); bottom))
    return XFaceField(grid), YFaceField(grid), w
end

fill_surface_flow!((u, v, w)) = fill_seams!(((u, v), w), nothing, (; u, v))

@testset "Bottom value that reads other fields of the same fill over 2 × 2 devices" begin
    kw = (size = (96, 32, 6), z = (-1000, 0), halo = (5, 5, 4), stencil_width = 2)
    serial_grid = YinYangGrid(CPU(); kw...)
    serial = surface_flow(serial_grid)
    sharded = surface_flow(YinYangGrid(Distributed(ReactantState(); partition = Partition(2, 2)); kw...))
    set_panels!(serial, sharded, smooth_values)
    fill_surface_flow!(serial)

    # No halo node takes its value from the last column or row, whose bottom values change with the halos
    (; donors) = yin_yang_interpolation(serial_grid).center_center
    Nx, Ny = size(getregion(serial_grid, 1))
    @test maximum(donors.i) + 1 < Nx && maximum(donors.j) + 1 < Ny

    compiled_fill! = @compile compile_options = sharded_compile_options fill_surface_flow!(sharded)
    compiled_fill!(sharded)
    for (a, b) in zip(all_panels(serial), all_panels(sharded))
        @test distinct_shards(b) == 4
        @test Array(b) ≈ shared_levels(a, b) rtol = 1e-12
    end
end

@testset "Exchange between the panels of a sharded YinYangGrid" begin
    sharded_arch = Distributed(ReactantState(); partition = Partition(2, 2))

    @testset "$FT, $stencil_width × $stencil_width stencils, immersed: $immersed" for (FT, stencil_width, immersed, make_cases) in
            ((Float64, 2, false, fields_at_every_location),
             (Float32, 4, false, prognostic_fields),
             (Float64, 4, true, fields_at_every_location))

        kw = (size = (96, 32, 6), z = (-1000, 0), halo = (5, 5, 4), stencil_width)
        build(arch; layout...) = immersed ? ImmersedBoundaryGrid(YinYangGrid(arch, FT; kw..., layout...), GridFittedBottom(seabed)) :
                                            YinYangGrid(arch, FT; kw..., layout...)
        serial_grid, sharded_grid = build(CPU()), build(sharded_arch; layout = CheapestLayout())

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
        if FT == Float64
            test_transposed_fills(tracer_and_velocities, serial_grid, sharded_grid) do compiled, all_to_alls
                test_messages(compiled, all_to_alls, immersed)
            end
        end
    end

    # Devices in a row: Yang is split in y where the devices divide its 48 rows, and as Yin where they do not divide 54
    @testset "Yang $(transposed ? "split in y" : "split as Yin") over 4 × 1 devices" for (dimensions, halo, transposed) in
            (((96, 32, 6), (5, 5, 4), true), ((102, 34, 6), (5, 6, 4), false))
        arch = Distributed(ReactantState(); partition = Partition(4, 1))
        kw = (; size = dimensions, z = (-1000, 0), halo, stencil_width = 2)
        serial_grid, sharded_grid = YinYangGrid(CPU(); kw...), YinYangGrid(arch; kw..., layout = CheapestLayout())
        @test transposed_yang(sharded_grid) == transposed
        @test !transposed_yang(YinYangGrid(arch; kw...))   # by default both panels are split alike

        serial, sharded = tracer_and_velocities(serial_grid), tracer_and_velocities(sharded_grid)
        set_panels!(serial, sharded, smooth_values)
        fill_all!(serial)
        compiled_fill! = @compile compile_options = sharded_compile_options fill_all!(sharded)
        test_messages(compiled_fill!, 2length(sharded), false)
        compiled_fill!(sharded)

        for (a, b) in zip(all_panels(serial), all_panels(sharded))
            @test distinct_shards(b) == 4
            @test Array(b) ≈ a rtol = 1e-12
        end
    end

    # Rounds of permutes between the devices that share a part of a panel edge, in place of the all-to-all
    @testset "Point-to-point communication, $layout, on $px × $py devices" for layout in (SameLayout(), CheapestLayout()), (px, py) in ((2, 2), (4, 1))
        arch = Distributed(ReactantState(); partition = Partition(px, py))
        kw = (size = (96, 32, 6), z = (-1000, 0), halo = (5, 5, 4), stencil_width = 2)
        serial_grid, sharded_grid = YinYangGrid(CPU(); kw...), YinYangGrid(arch; kw..., layout, communication = PointToPoint())
        (; rounds) = yin_yang_interpolation(sharded_grid).center_center.panels[1].donors.route

        # A grid with other halos has the same layout and way to communicate
        deeper_grid = with_halo((9, 9, 4), sharded_grid)
        @test all(r -> getregion(deeper_grid, r).architecture.connectivity == getregion(sharded_grid, r).architecture.connectivity, 1:2)
        @test yin_yang_interpolation(deeper_grid).center_center.panels[1].donors.route isa typeof(yin_yang_interpolation(sharded_grid).center_center.panels[1].donors.route)

        # A device sends to and receives from at most one other in a round
        @test all(round -> allunique(first.(round.pairs)) && allunique(last.(round.pairs)), rounds)

        serial, sharded = fields_at_every_location(serial_grid), fields_at_every_location(sharded_grid)
        set_panels!(serial, sharded, smooth_values)
        fill_all!(serial)
        bound_seam_halos!(first(serial))
        compiled_fill! = @compile compile_options = sharded_compile_options fill_together!(sharded)
        test_permutes(compiled_fill!, length(rounds))
        compiled_fill!(sharded)

        for (a, b) in zip(all_panels(serial), all_panels(sharded))
            @test Array(b) ≈ shared_levels(a, b) rtol = 1e-12
        end

        if transposes_permutes
            test_transposed_fills(tracer_and_velocities, serial_grid, sharded_grid) do compiled, fills
                test_permutes(compiled, fills * length(rounds))
            end
        else
            @test_skip "Reverse mode through collective permutes"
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

    @testset "Host copy of a sharded grid" begin
        kw = (size = (96, 32, 6), z = (-1000, 0), halo = (5, 5, 4))
        host_grid = on_architecture(CPU(), YinYangGrid(sharded_arch; kw...))
        @test typeof(yin_yang_interpolation(host_grid)) == typeof(yin_yang_interpolation(YinYangGrid(CPU(); kw...)))
        serial, host = tracer_and_velocities(YinYangGrid(CPU(); kw...)), tracer_and_velocities(host_grid)
        foreach(a -> copyto!(a, smooth_values(a)), (all_panels(serial)..., all_panels(host)...))
        fill_all!(serial)
        fill_all!(host)
        @test all(a ≈ b for (a, b) in zip(all_panels(serial), all_panels(host)))
    end

    # A single column, whose horizontal directions have no coordinates
    column = RectilinearGrid(sharded_arch; size = 4, z = (0, 1), topology = (Flat, Flat, Bounded))
    @test size(column) == (1, 1, 4)

    # Panels that the devices do not divide evenly
    @test_throws ArgumentError YinYangGrid(Distributed(ReactantState(); partition = Partition(4, 1));
                                           size = (96, 32, 6), z = (-1000, 0), halo = (5, 5, 4))
end

# Yin and a transposed Yang are split along different axes of the mesh. A write of part of an array into an array
# with the other split must move the values between the devices. A copy of a whole array does not yet: the compiled
# program returns nothing and the target is bound to the tiles of the source, each on the device of the other layout.
function test_writes_between_layouts(arch)
    transposed = OceananigansReactantExt.Architectures.transposed(arch)
    on(layout, a) = Reactant.to_rarray(a; sharding = OceananigansReactantExt.Architectures.horizontal_sharding(layout))
    N = 8

    writes = (rows    = (t, s) -> (t[1:2, :, :] = s[1:2, :, :]; nothing),
              columns = (t, s) -> (t[:, N-1:N, :] = s[:, N-1:N, :]; nothing),
              turned  = (t, s) -> (t[:, 1:2, :] = permutedims(s[1:2, :, :], (2, 1, 3)); nothing),
              block   = (t, s) -> (t[2:5, 3:8, :] = s[4:7, 1:6, :]; nothing),
              levels  = (t, s) -> (t[:, :, 2:3] = s[:, :, 1:2]; nothing),
              sum     = (t, s) -> (t .= t .+ 2 .* s; nothing),
              whole   = (t, s) -> (t .= s; nothing))

    for (name, write!) in pairs(writes), (target, source) in ((transposed, arch), (arch, transposed))
        t₀, s₀ = rand(N, N, 3), rand(N, N, 3)
        expected = copy(t₀)
        write!(expected, s₀)
        t, s = on(target, t₀), on(source, s₀)
        @test horizontal_slices(t) != horizontal_slices(s)
        compiled_write! = @compile compile_options = sharded_compile_options write!(t, s)
        compiled_write!(t, s)
        if name == :whole
            @test_broken Array(t) ≈ expected
        else
            @test Array(t) ≈ expected
        end
        @test Array(s) == s₀
    end

    return nothing
end

@testset "Writes between arrays split along different axes of $px × $py devices" for (px, py) in ((2, 2), (4, 1))
    test_writes_between_layouts(Distributed(ReactantState(); partition = Partition(px, py)))
end

# The interpolation of the halos of `cases` from the other panel, and of the bounds of `bounded`, without the fills of
# the vertical halos, which are kernels
first_field(case) = first(tupled(case))
function interpolate_halos!(cases, bounded)
    interpolation(case) = yin_yang_interpolation(first_field(case).grid)
    foreach(case -> interpolate_from_other_panel!(case, interpolation(case), all_levels), cases)
    foreach(field -> interpolate_from_other_panel!(field, interpolation(field), all_levels, _bound_yin_yang_scalar!), bounded)
    return nothing
end

# On one Reactant device the fills are operations on whole arrays: one gather of the donors of all the receivers,
# and the halos written as the four sides of a panel. The traced kernels of the serial grid compute an index for
# every receiver at every level instead, and scatter.
function test_whole_array_fills(FT, stencil_width)
    kw = (size = (96, 32, 6), z = (-1000, 0), halo = (5, 5, 4), stencil_width)
    serial_grid, traced_grid = YinYangGrid(CPU(), FT; kw...), YinYangGrid(ReactantState(), FT; kw...)
    cases(grid) = (fields_at_every_location(grid), (CenterField(grid), ZFaceField(grid)))
    serial, serial_bounded = cases(serial_grid)
    traced, traced_bounded = cases(traced_grid)
    set_panels!((serial..., serial_bounded...), (traced..., traced_bounded...), smooth_values)
    fill_and_bound!(serial, serial_bounded)

    program = string(@code_hlo compile_options = compile_options interpolate_halos!(traced, traced_bounded))
    receivers = length(yin_yang_interpolation(serial_grid).center_center)
    index_sizes = [prod(parse.(Int, split(m[1], 'x'))) for m in eachmatch(r"tensor<([\dx]+)xi(?:32|64)>", program)]

    # The halos are filled and bounded without a scatter, and no index is computed for every level
    @test !occursin("stablehlo.scatter", program)
    @test occursin("stablehlo.gather", program)
    @test maximum(index_sizes) ≤ 2 * receivers

    compiled_fill! = @compile compile_options = compile_options fill_and_bound!(traced, traced_bounded)
    compiled_fill!(traced, traced_bounded)

    for (a, b) in zip(all_panels((serial..., serial_bounded...)), all_panels((traced..., traced_bounded...)))
        @test Array(b) ≈ a rtol = (FT == Float64 ? 1e-13 : 1f-5)
    end

    return nothing
end

# As `test_transposed_fills`, on one device
function test_whole_array_transposed_fills()
    kw = (size = (96, 32, 6), z = (-1000, 0), halo = (5, 5, 4), stencil_width = 4)
    serial_grid, traced_grid = YinYangGrid(CPU(); kw...), YinYangGrid(ReactantState(); kw...)
    rng = Xoshiro(1)
    random_values(a) = randn(rng, eltype(a), size(a))
    w, v = tracer_and_velocities(serial_grid), tracer_and_velocities(serial_grid)
    traced_w, traced_v = tracer_and_velocities(traced_grid), tracer_and_velocities(traced_grid)
    transposed = Enzyme.make_zero(traced_v)
    set_panels!(w, traced_w, random_values)
    set_panels!(v, traced_v, random_values)
    v₀ = map(case -> copy.(panels(case)), v)
    fill_all!(v)

    compiled_transposed_fill! = @compile compile_options = compile_options transposed_fill!(traced_v, transposed, traced_w)
    compiled_transposed_fill!(traced_v, transposed, traced_w)

    inner_product(as, bs) = sum(sum(a .* b) for (a, b) in zip(as, bs))
    for n in eachindex(v)
        Jᵀw = Array.(panels(transposed[n]))
        @test inner_product(Jᵀw, v₀[n]) ≈ inner_product(panels(w[n]), panels(v[n])) rtol = 1e-10
        @test maximum(maximum(abs, a .- b) for (a, b) in zip(Jᵀw, panels(w[n]))) > 0.1
    end

    return nothing
end

@testset "Fills between the panels of a YinYangGrid on one Reactant device" begin
    test_whole_array_fills(Float64, 2)
    test_whole_array_fills(Float32, 4)
    test_whole_array_transposed_fills()
end
