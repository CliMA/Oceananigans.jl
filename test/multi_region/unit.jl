include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Diagnostics: hasnan
using Oceananigans.Fields: dot!
using Oceananigans.Utils: getregion, _getregion

# To be extended as we find new use cases
@testset "Test @apply_regionally macro" begin
    a = 1
    b = 2
    @apply_regionally a = b + 1

    @test a == 3
    a = MultiRegionObject((1, 2, 3))
    b = MultiRegionObject((4, 5, 6))

    @apply_regionally a = b + 1
    @test a == MultiRegionObject((5, 6, 7))

    # Keyword arguments after a semicolon, in a call, an assignment and a block
    shifted(x; shift=0) = x + shift
    store!(out, x; shift=0) = (out[1] = x + shift; nothing)
    kwargs = (; shift=2)
    out = MultiRegionObject(([0], [0], [0]))

    @apply_regionally c = shifted(b; shift=1)
    @test c == MultiRegionObject((5, 6, 7))

    @apply_regionally store!(out, b; shift=1)
    @test out.regional_objects == ([5], [6], [7])

    @apply_regionally begin
        store!(out, b; kwargs...)
        c = shifted(a; kwargs...)
    end
    @test out.regional_objects == ([6], [7], [8])
    @test c == MultiRegionObject((7, 8, 9))
end

struct RegionalPair{A, B}
    a :: A
    b :: B
end

struct TaggedRegionalValue{T, V}
    value :: V
end

TaggedRegionalValue{T}(value::V) where {T, V} = TaggedRegionalValue{T, V}(value)

@regional RegionalPair, TaggedRegionalValue{T}

@testset "Test @regional macro" begin
    pair = RegionalPair(MultiRegionObject((1, 2)), :shared)
    @test getregion(pair, 2) == RegionalPair(2, :shared)
    @test _getregion(pair, 1) == RegionalPair(1, :shared)

    tagged = TaggedRegionalValue{:tag}(MultiRegionObject((3, 4)))
    @test getregion(tagged, 2) == TaggedRegionalValue{:tag}(4)
end

@kernel function _test_kernel!(a)
    i, j = @index(Global, NTuple)
    @inbounds a[i, j, 1] = 1
end

@testset "Test @apply_regionally with regional kernels" begin
    for arch in archs
        grid = RectilinearGrid(arch, size=(10, 10, 1), x=(0, 1), y=(0, 1), z=(0, 1))
        mrg = MultiRegionGrid(grid, partition=XPartition(2))
        field = CenterField(mrg)

        # Configure regional kernels with different work sizes per region
        # Region 1: 5x10, Region 2: 5x10 (each region has half the x-extent)
        regional_sizes = MultiRegionObject(((5, 10), (5, 5)))
        @apply_regionally loops, sizes = configure_kernel(arch, mrg, regional_sizes, _test_kernel!)

        @test loops isa MultiRegionObject  # The loop
        @test sizes isa MultiRegionObject  # The worksize

        # Launch the configured kernels using @apply_regionally with MultiRegionObject function
        @apply_regionally loops(field)

        regional_field = getregion(field, 1)
        interior_data = interior(regional_field)
        @test all(isone, interior_data)

        regional_field = getregion(field, 2)
        interior_data = interior(regional_field)
        @test !(all(isone, interior_data))
        @test any(isone, interior_data)
    end
end

@testset "Testing multi region grids" begin
    for arch in archs

        regions = [2, 4, 5]
        partition_types = [XPartition]

        lat_lon_grid = LatitudeLongitudeGrid(arch,
                                             size = (20, 20, 1),
                                             latitude = (-80, 80),
                                             longitude = collect(range(-180, 180, length=21)),
                                             z = (0, 1))

        rectilinear_grid = RectilinearGrid(arch,
                                           size = (20, 20, 1),
                                           x = (0, 1),
                                           y = collect(range(0, 1, length=21)),
                                           z = (0, 1))

        grids = [lat_lon_grid, rectilinear_grid]

        immersed_boundaries = [GridFittedBottom((x, y) -> 0.5),
                               GridFittedBoundary((x, y, z) -> z>0.5)]

        field_types = [CenterField, XFaceField, YFaceField]

        for grid in grids
            single_region_fields = map(field_types) do FieldType
                single_region_field = FieldType(grid)
                set!(single_region_field, (x, y, z) -> x)
                fill_halo_regions!(single_region_field)
                return single_region_field
            end

            @testset "Multi region $(nameof(typeof(grid))) on $regions $(Partition)s" for Partition in partition_types, region in regions
                mrg = MultiRegionGrid(grid, partition = Partition(region))

                @test minimum_xspacing(mrg) == minimum(minimum_xspacing(mrg[r]) for r in 1:length(mrg.region_grids))
                @test minimum_yspacing(mrg) == minimum(minimum_yspacing(mrg[r]) for r in 1:length(mrg.region_grids))
                @test minimum_zspacing(mrg) == minimum(minimum_zspacing(mrg[r]) for r in 1:length(mrg.region_grids))

                @test reconstruct_global_grid(mrg) == grid

                @testset "Multi region $(FieldType)" for (FieldType, single_region_field) in zip(field_types, single_region_fields)
                    multi_region_field = FieldType(mrg)
                    set!(multi_region_field, (x, y, z) -> x)
                    fill_halo_regions!(multi_region_field)

                    # Remember that fields are reconstructed on the CPU!!
                    reconstructed_field = reconstruct_global_field(multi_region_field)

                    @test parent(reconstructed_field) ≈ Array(parent(single_region_field))
                end

                @testset "Multi region immersed boundaries" for immersed_boundary in immersed_boundaries
                    ibg = ImmersedBoundaryGrid(grid, immersed_boundary)
                    mribg = ImmersedBoundaryGrid(mrg, immersed_boundary)

                    @test reconstruct_global_grid(mribg) == ibg
                end
            end
        end
    end
end

# A region's parent array, halos included, is a contiguous slab of the single-region parent array
# along the partitioned dimension, so comparing them checks both the seams and the outer halos.
function regional_slab(single_region_field, multi_region_field, region)
    mrg = multi_region_field.grid
    dim = mrg.partition isa XPartition ? 1 : 2
    offset = sum(size(mrg[r], dim) for r in 1:region-1; init=0)
    total = size(parent(getregion(multi_region_field, region)), dim)
    return selectdim(Array(parent(single_region_field)), dim, offset+1:offset+total)
end

@testset "Testing multi region halo filling" begin
    for arch in archs
        rectilinear_grids = [RectilinearGrid(arch, size=(12, 12, 1), x=(0, 1), y=(0, 1), z=(0, 1), topology=(TX, TY, Bounded))
                             for TX in (Periodic, Bounded), TY in (Periodic, Bounded)]

        lat_lon_grid = LatitudeLongitudeGrid(arch, size=(12, 12, 1), longitude=(-180, 180), latitude=(-60, 60), z=(0, 1))

        for grid in (rectilinear_grids..., lat_lon_grid), Partition in (XPartition, YPartition), regions in (2, 3)
            @testset "Halo filling on $(nameof(typeof(grid))) with topology $(topology(grid)) on $regions $(Partition)s on $arch" begin
                mrg = MultiRegionGrid(grid, partition = Partition(regions))

                for FieldType in (CenterField, XFaceField, YFaceField)
                    single_region_field = FieldType(grid)
                    set!(single_region_field, (x, y, z) -> x + 10y)
                    fill_halo_regions!(single_region_field)

                    multi_region_field = FieldType(mrg)
                    set!(multi_region_field, (x, y, z) -> x + 10y)
                    fill_halo_regions!(multi_region_field)

                    for region in 1:regions
                        @test Array(parent(getregion(multi_region_field, region))) ≈ regional_slab(single_region_field, multi_region_field, region)
                    end
                end
            end
        end
    end
end

@testset "Multi region dot products [$(summary(arch))]" for arch in archs
    grid = RectilinearGrid(arch; size=(8, 8, 4), extent=(1, 1, 1))
    mrg = MultiRegionGrid(grid; partition=XPartition(2))

    a = CenterField(mrg)
    b = CenterField(mrg)
    set!(a, 2)
    set!(b, 3)

    Ncells = prod(size(grid))
    @test dot(a, b) == 2 * 3 * Ncells
    @test norm(a) == 2 * sqrt(Ncells)

    # `dot!` sums the regional dot products into the one-element array `r`
    r = zeros(mrg, 1)
    @test dot!(r, a, b) === r
    @test Array(r)[1] == 2 * 3 * Ncells

    # The condition is evaluated on each regional grid
    western_half(i, j, k, grid, c) = i <= size(grid, 1) ÷ 2
    @test dot(a, b; condition=western_half) == 2 * 3 * Ncells ÷ 2
    @test Array(dot!(r, a, b; condition=western_half))[1] == 2 * 3 * Ncells ÷ 2
end

@testset "NaN in one region of a multi-region field [$(summary(arch))]" for arch in archs
    c = CenterField(MultiRegionGrid(RectilinearGrid(arch; size=(8, 8, 1), extent=(1, 1, 1)); partition=XPartition(2)))
    @test !hasnan(c)
    set!(getregion(c, 2), NaN)
    @test hasnan(c)
end

@testset "Multi-region grid held by reference [$(summary(arch))]" for arch in archs
    grid = RectilinearGrid(arch; size=(8, 8, 1), extent=(1, 1, 1))
    mrg = MultiRegionGrid(grid; partition=XPartition(2))
    @test on_architecture(arch, mrg) === mrg
    @test sizeof(typeof(CenterField(mrg))) < sizeof(typeof(grid))
end

@testset "Inferred results of construct_regionally" begin
    a = MultiRegionObject((1, 2.0)) # regions whose results have different types
    b = MultiRegionObject((3, 4))
    shift(x, y; offset=0) = x + y + offset
    scaled_shift(x, y; scale=1, offset=0) = scale * (x + y) + offset
    pair(x, y) = (x, 2y)

    @test (@inferred construct_regionally(+, a, 1)) == MultiRegionObject((2, 3.0))
    @test (@inferred construct_regionally(shift, 1, b; offset=a)) == MultiRegionObject((5, 7.0)) # regional keyword argument
    @test (@inferred construct_regionally(shift, 1, 2; offset=b)) == MultiRegionObject((6, 7))   # only a keyword is regional
    @test (@inferred construct_regionally(scaled_shift, 1, 2; scale=2, offset=b)) == MultiRegionObject((9, 10))

    c = MultiRegionObject((1, 2.0, 3, 4f0, 5, 6))
    @test (@inferred construct_regionally(+, c, 1)) == MultiRegionObject((2, 3.0, 4, 5f0, 6, 7))

    construct_pair(x, y) = construct_regionally(2, pair, x, y)
    @test (@inferred construct_pair(b, 1)) == (b, MultiRegionObject((2, 2)))

    @apply_regionally x, y = pair(a, b)
    @test x == a
    @test y == MultiRegionObject((6, 8))
end
