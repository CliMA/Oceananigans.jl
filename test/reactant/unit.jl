include(joinpath(@__DIR__, "..", "setup", "reactant_test_utils.jl"))

using CUDA
using KernelAbstractions: get_backend
using Statistics: mean
using Oceananigans.Fields: FractionalIndices
using Oceananigans.OutputReaders: cpu_interpolating_time_indices, Clamp, Cyclical, update_field_time_series!, InMemory,
                                  TimeSeriesInterpolation
using Oceananigans.Units: Time

arch = ReactantState()

ridge(λ, φ) = 0.1 * exp((λ - 2)^2 / 2)

# A vertical discretization that holds a struct beside its coordinate arrays, as Breeze's
# terrain-following discretization holds its decay formulation
struct DecayFormulation{FT}
    scale :: FT
end

struct StructuredVerticalDiscretization{C, D, E, F, FM} <: Oceananigans.Grids.AbstractVerticalCoordinate
    cᵃᵃᶠ :: C
    cᵃᵃᶜ :: D
    Δᵃᵃᶠ :: E
    Δᵃᵃᶜ :: F
    formulation :: FM
end

Adapt.adapt_structure(to, z::StructuredVerticalDiscretization) =
    StructuredVerticalDiscretization(Adapt.adapt(to, z.cᵃᵃᶠ),
                                     Adapt.adapt(to, z.cᵃᵃᶜ),
                                     Adapt.adapt(to, z.Δᵃᵃᶠ),
                                     Adapt.adapt(to, z.Δᵃᵃᶜ),
                                     Adapt.adapt(to, z.formulation))

@testset "Reactant unit tests" begin
    @testset "Checkbounds = auto" begin
        @test Base.JLOptions().check_bounds == 0
    end

    @info "Performing Reactanigans unit tests..."

    times = 0:1.0:4
    t = 2.1
    times = Reactant.to_rarray(times, track_numbers=Number)
    @test times isa Reactant.TracedStepRangeLen

    ñ, n₁, n₂ = @jit compile_options=reactant_compile_options(raise=false, raise_first=false) Oceananigans.OutputReaders.find_time_index(times, t)
    @test ñ ≈ 0.1
    @test n₁ == 3 # eg times = [0 1 2 ⟨⟨2.1⟩⟩ 3]
    @test n₂ == 4

    grid = RectilinearGrid(arch; size=(4, 4, 4), extent=(1, 1, 1))
    c = CenterField(grid)
    @test parent(c) isa Reactant.ConcreteRArray

    cpu_grid = on_architecture(CPU(), grid)
    @test architecture(cpu_grid) isa CPU

    cpu_c = on_architecture(CPU(), c)
    @test parent(cpu_c) isa Array
    @test architecture(cpu_c.grid) isa CPU

    @info "  Testing field set! with a number..."
    set!(c, 1)
    @test all(c .≈ 1)

    @info "  Testing field set! with a function..."
    set!(c, (x, y, z) -> 1)
    @test all(c .≈ 1)

    @info "  Testing field set! with an array..."
    a = ones(size(c)...)
    set!(c, a)
    @test all(c .≈ 1)

    @info "  Testing simple kernel launch!..."
    add_one!(c)
    @test all(c .≈ 2)

    @info "  Testing set!..."
    set!(c, (x, y, z) -> x + y * z)
    x, y, z = nodes(c)

    @allowscalar begin
        @test c[1, 1, 1] == x[1] + y[1] * z[1]
        @test c[1, 2, 1] == x[1] + y[2] * z[1]
        @test c[1, 2, 3] == x[1] + y[2] * z[3]
    end

    @info "  Testing fill halo regions!..."
    fill_halo_regions!(c)

    @allowscalar begin
        @test c[1, 1, 0] == c[1, 1, 1]
    end

    d = CenterField(grid)
    parent(d) .= 2

    @info "  Testing computed field..."
    cd = Field(c * d)
    compute!(cd)

    @allowscalar begin
        @test cd[1, 1, 1] == 2 * (x[1] + y[1] * z[1])
        @test cd[1, 2, 1] == 2 * (x[1] + y[2] * z[1])
        @test cd[1, 2, 3] == 2 * (x[1] + y[2] * z[3])
    end

    # Deconcretization / nondeconcretization
    @info "  Testing Field deconcretization..."
    c′ = OceananigansReactantExt.deconcretize(c)
    @test parent(c′) isa Array
    @test architecture(c′) isa ReactantState

    for FT in (Float64, Float32)
        @info "  Testing RectilinearGrid construction [$FT]..."
        sgrid = RectilinearGrid(arch, FT; size=(4, 4, 4), x=[0, 1, 2, 3, 4], y=(0, 1), z=(0, 1))
        @test architecture(sgrid) isa ReactantState
        @test architecture(sgrid.xᶠᵃᵃ) isa ReactantState
        @test architecture(sgrid.xᶜᵃᵃ) isa ReactantState

        @info "  Testing LatitudeLongitudeGrid construction [$FT]..."
        llg = LatitudeLongitudeGrid(arch, FT; size = (4, 4, 4),
                                    longitude = [0, 1, 2, 3, 4],
                                    latitude = [0, 1, 2, 3, 4],
                                    z = (0, 1))

        @info "  Testing RectilinearGrid eltype..."
        RFT = @jit compile_options=reactant_compile_options(raise=false, raise_first=false) eltype(sgrid)
        @test RFT == Reactant.TracedRNumber{FT}

        @info "  Testing LatitudeLongitudeGrid eltype..."
        RFT = @jit compile_options=reactant_compile_options(raise=false, raise_first=false) eltype(llg)
        @test RFT == Reactant.TracedRNumber{FT}

        @test architecture(llg) isa ReactantState

        for name in propertynames(llg)
            p = getproperty(llg, name)
            if !(name ∈ (:architecture, :z, :south_pole, :north_pole))
                @test (p isa Number) || (p isa StaticStridesOffsetArray{FT, <:Any, <:Any, <:Any, <:Reactant.AbstractConcreteArray})
            end
        end

        @info "  Testing constantified LatitudeLongitudeGrid construction [$FT]..."
        cpu_llg = LatitudeLongitudeGrid(CPU(), FT; size = (4, 4, 4),
                                        longitude = [0, 1, 2, 3, 4],
                                        latitude = [0, 1, 2, 3, 4],
                                        z = (0, 1))

        constant_llg = OceananigansReactantExt.constant_with_arch(cpu_llg, ReactantState())

        for name in propertynames(constant_llg)
            p = getproperty(constant_llg, name)
            if !(name ∈ (:architecture, :z, :south_pole, :north_pole))
                @test (p isa Number) || (p isa StaticStridesOffsetArray{FT, <:Any, <:Any, <:Any, <:Array})
            end
        end

        @info "  Testing ImmersedBoundaryGrid construction [$FT]..."
        ibg = ImmersedBoundaryGrid(llg, GridFittedBottom(ridge))
        @test architecture(ibg) isa ReactantState
        @test architecture(ibg.immersed_boundary.bottom_height) isa ReactantState

        @info "  Testing constantified ImmersedBoundaryGrid construction [$FT]..."
        cpu_ibg = ImmersedBoundaryGrid(cpu_llg, GridFittedBottom(ridge))
        constant_ibg = OceananigansReactantExt.constant_with_arch(cpu_ibg, ReactantState())
        @test architecture(constant_ibg) isa ReactantState
        @test architecture(constant_ibg.immersed_boundary.bottom_height) isa CPU

        top_ibg = ImmersedBoundaryGrid(llg, GridFittedVerticalBoundaries(bottom_height=ridge, top_height=0.9))
        top_ib′ = OceananigansReactantExt.deconcretize(top_ibg.immersed_boundary)
        @test parent(top_ib′.bottom_height) isa Array
        @test parent(top_ib′.top_height) isa Array

        @info "  Testing constantified OrthogonalSphericalShellGrid construction [$FT]..."
        rllg = RotatedLatitudeLongitudeGrid(arch, FT; size = (4, 4, 4),
                                            north_pole = (0, 0),
                                            longitude = [0, 1, 2, 3, 4],
                                            latitude = [0, 1, 2, 3, 4],
                                            z = (0, 1))

        @test architecture(rllg) isa ReactantState

        for name in propertynames(rllg)
            p = getproperty(rllg, name)
            if !(name ∈ (:architecture, :z, :conformal_mapping))
                @test (p isa Number) || (p isa StaticStridesOffsetArray{FT, <:Any, <:Any, <:Any, <:Reactant.AbstractConcreteArray})
            end
        end

        @info "  Testing constantified OrthogonalSphericalShellGrid construction [$FT]..."
        @info "    Building CPU grid [$FT]..."
        cpu_rllg = RotatedLatitudeLongitudeGrid(CPU(), FT; size = (4, 4, 4),
                                                north_pole = (0, 0),
                                                longitude = [0, 1, 2, 3, 4],
                                                latitude = [0, 1, 2, 3, 4],
                                                z = (0, 1))

        @info "    Replacing architecture with ReactantState [$FT]..."
        constant_rllg = OceananigansReactantExt.constant_with_arch(cpu_rllg, ReactantState())

        for name in propertynames(constant_rllg)
            p = getproperty(constant_rllg, name)
            if !(name ∈ (:architecture, :z, :conformal_mapping))
                @test (p isa Number) || (p isa StaticStridesOffsetArray{FT, <:Any, <:Any, <:Any, <:Array})
            end
        end

        @info "  Testing constantified immersed OrthogonalSphericalShellGrid construction [$FT]..."
        cpu_ribg = ImmersedBoundaryGrid(cpu_rllg, GridFittedBottom(ridge))
        constant_ribg = OceananigansReactantExt.constant_with_arch(cpu_ribg, ReactantState())
        @test architecture(constant_ribg) isa ReactantState
        @test architecture(constant_ribg.immersed_boundary.bottom_height) isa CPU
    end

    @testset "KernelFunctionOperation reductions on LatitudeLongitudeGrid" begin
        grid = LatitudeLongitudeGrid(arch;
                                     size = (40, 40, 10),
                                     longitude = (0, 360),
                                     latitude = (-10, 10),
                                     z = (-1000, 0),
                                     halo = (5, 5, 5))

        returnone(i, j, k, grid) = 1
        kfo = KernelFunctionOperation{Center, Center, Center}(returnone, grid)

        @test minimum(kfo) == 1
        @test maximum(kfo) == 1

        @test minimum_xspacing(grid) > 0
        @test minimum_yspacing(grid) > 0
        @test minimum_zspacing(grid) > 0

        @test minimum_xspacing(grid) ≈ minimum(xspacings(grid))
        @test minimum_yspacing(grid) ≈ minimum(yspacings(grid))
        @test minimum_zspacing(grid) ≈ minimum(zspacings(grid))
    end

    @testset "KernelFunctionOperation reductions on RectilinearGrid" begin
        grid = RectilinearGrid(arch;
                               size = (10, 10, 10),
                               extent = (1, 1, 1))

        returnone(i, j, k, grid) = 1
        kfo = KernelFunctionOperation{Center, Center, Center}(returnone, grid)

        @test minimum(kfo) == 1
        @test maximum(kfo) == 1

        @test minimum_xspacing(grid) > 0
        @test minimum_yspacing(grid) > 0
        @test minimum_zspacing(grid) > 0

        @test minimum_xspacing(grid) ≈ minimum(xspacings(grid))
        @test minimum_yspacing(grid) ≈ minimum(yspacings(grid))
        @test minimum_zspacing(grid) ≈ minimum(zspacings(grid))
    end

    @testset "KernelFunctionOperation as a kernel argument on LatitudeLongitudeGrid" begin
        grid = LatitudeLongitudeGrid(arch; size=(4, 4, 2), longitude=(0, 1), latitude=(0, 1), z=(-1, 0))
        c = CenterField(grid)
        out = CenterField(grid)
        set!(c, 1)

        @jit compile_options=reactant_compile_options(raise=false, raise_first=false) compute_doubled!(out, c)
        @test all(Array(interior(out)) .== 2)
    end

    @testset "Field reductions on LatitudeLongitudeGrid" begin
        grid = LatitudeLongitudeGrid(arch;
                                     size = (10, 10, 10),
                                     longitude = (0, 360),
                                     latitude = (-60, 60),
                                     z = (-1000, 0),
                                     halo = (5, 5, 5))

        c = CenterField(grid)
        set!(c, (x, y, z) -> z)

        @test minimum(c) ≈ -950.0
        @test maximum(c) ≈ -50.0
    end

    @testset "AbstractOperation on LatitudeLongitudeGrid under trace" begin
        grid = LatitudeLongitudeGrid(arch;
                                     size = (4, 4, 4),
                                     longitude = (0, 360),
                                     latitude = (-60, 60),
                                     z = (0, 1))

        # The Reactant LatitudeLongitudeGrid `==` must return a plain `Bool`. The
        # generic grid `==` compares node values, which under Reactant trace to a
        # `TracedRNumber{Bool}` that cannot drive the `||` in validate_grid.
        @test (grid == grid) isa Bool
        @test grid == grid

        value_c = 2
        c  = CenterField(grid); set!(c, value_c)
        value_d = 3
        d  = CenterField(grid); set!(d, value_d)
        cd = CenterField(grid)

        # `c * d` builds a BinaryOperation -> validate_grid(c, d) -> (c.grid == d.grid).
        # Compiling the assignment exercises the Reactant grid `==` while materializing
        # into the preallocated `cd` (so we avoid the reduction allocation path).
        multiply!(cd, c, d) = (cd .= c * d; nothing)
        compiled_multiply! = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) multiply!(cd, c, d)
        compiled_multiply!(cd, c, d)
        @test all(≈(value_c * value_d), Array(interior(cd)))
    end

    @testset "set! from a reduced field under trace" begin
        grid = LatitudeLongitudeGrid(arch;
                                     size = (4, 4, 4),
                                     longitude = (0, 360),
                                     latitude = (-60, 60),
                                     z = (0, 1))

        # A reduced column field (as used for reference states) must broadcast into
        # a full 3D field inside a compiled function: the interpolation fallback in
        # `set_to_field!` hops the grid to the CPU with `on_architecture(CPU(), grid)`,
        # which cannot work on a traced grid (its validating reconstruction drives
        # `||` with a `TracedRNumber{Bool}`, and traced data cannot be materialized
        # on the CPU mid-trace).
        u = CenterField(grid)
        v = Field{Nothing, Nothing, Center}(grid)
        column = reshape([1.0, 2.0, 3.0, 4.0], 1, 1, 4)
        set!(v, column)

        set_column!(u, v) = (set!(u, v); nothing)
        compiled_set_column! = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) set_column!(u, v)
        compiled_set_column!(u, v)

        @test Array(interior(u)) == repeat(column, outer=(4, 4, 1))
    end

    @testset "Indexing fields with a traced element type" begin
        grid = RectilinearGrid(arch; size = (4, 4, 4), extent = (1, 1, 1))
        u = CenterField(grid)
        values = reshape(collect(1.0:64.0), 4, 4, 4)
        set!(u, values)

        # Fields allocated inside a compiled function have a traced element type. Indexing them must not
        # be ambiguous with Reactant's methods for arrays of traced numbers, and must drop the index along
        # reduced dimensions.
        function index_traced_fields!(u)
            full = CenterField(u.grid)
            interior(full) .= interior(u)
            column = Field{Nothing, Nothing, Center}(u.grid)
            interior(column) .= 3
            @allowscalar begin
                column[1, 1, 2] = 2 * column[3, 4, 2]
                u[1, 1, 1] = full[2, 2, 1] + column[2, 3, 2]
            end
            return nothing
        end

        compiled_index_traced_fields! = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) index_traced_fields!(u)
        compiled_index_traced_fields!(u)

        @test Array(interior(u))[1, 1, 1] ≈ values[2, 2, 1] + 6
    end

    @testset "LatitudeLongitudeGrid with a non-static vertical coordinate" begin
        # `on_architecture(::ReactantState, ::LatitudeLongitudeGrid)` rebuilds the grid field by
        # field. Vertical coordinates other than `StaticVerticalDiscretization` used to hit a
        # MethodError there.
        @info "  Testing LatitudeLongitudeGrid with MutableVerticalDiscretization..."
        grid = LatitudeLongitudeGrid(arch; size = (4, 4, 4),
                                     longitude = [0, 1, 2, 3, 4],
                                     latitude = [0, 1, 2, 3, 4],
                                     z = MutableVerticalDiscretization((0, 1)))

        @test architecture(grid) isa ReactantState
        @test grid.z isa MutableVerticalDiscretization
        @test grid.z.cᵃᵃᶠ isa StaticStridesOffsetArray{Float64, 1, <:Any, <:Any, <:Reactant.AbstractConcreteArray}
        @test architecture(grid.z.σᶜᶜⁿ) isa ReactantState
        @test architecture(grid.z.ηⁿ) isa ReactantState
    end

    @testset "Computed fields on a grid with an array-valued vertical coordinate" begin
        Nz = 4
        z = collect(range(-1, 0, length = Nz + 1))
        grid = RectilinearGrid(arch; size = (2, 2, Nz), x = (0, 1), y = (0, 1), z)

        value_c = 2
        c = CenterField(grid); set!(c, value_c)
        value_d = 3
        d = CenterField(grid); set!(d, value_d)

        cd = Field(c * d)
        @test all(≈(value_c * value_d), Array(interior(cd)))

        Δz = Field(zspacings(grid, Center(), Center(), Center()))
        @test all(≈(1 / Nz), Array(interior(Δz)))
    end

    @testset "Tracing a RectilinearGrid whose vertical discretization holds a struct" begin
        Nz = 4
        z = collect(range(-1, 0, length = Nz + 1))
        static = RectilinearGrid(arch; size = (2, 2, Nz), x = (0, 1), y = (0, 1), z,
                                 topology = (Periodic, Periodic, Bounded))

        zˢ = StructuredVerticalDiscretization(static.z.cᵃᵃᶠ, static.z.cᵃᵃᶜ, static.z.Δᵃᵃᶠ, static.z.Δᵃᵃᶜ,
                                              DecayFormulation(0.5))

        grid = RectilinearGrid{Periodic, Periodic, Bounded}(arch,
                                                            static.Nx, static.Ny, static.Nz,
                                                            static.Hx, static.Hy, static.Hz,
                                                            static.Lx, static.Ly, static.Lz,
                                                            static.Δxᶠᵃᵃ, static.Δxᶜᵃᵃ, static.xᶠᵃᵃ, static.xᶜᵃᵃ,
                                                            static.Δyᵃᶠᵃ, static.Δyᵃᶜᵃ, static.yᵃᶠᵃ, static.yᵃᶜᵃ,
                                                            zˢ,
                                                            static.Δx⁻¹ᶠᵃᵃ, static.Δx⁻¹ᶜᵃᵃ, static.Δy⁻¹ᵃᶠᵃ, static.Δy⁻¹ᵃᶜᵃ)

        # Any kernel launch traces the grid's type, which promoted the grid's float type over `eltype`
        # of the formulation, `Any`
        @test minimum_zspacing(grid) ≈ 1 / Nz

        Δz = Field(zspacings(grid, Center(), Center(), Center()))
        @test all(≈(1 / Nz), Array(interior(Δz)))
    end

    @testset "Reductions of AbstractOperations" begin
        Nz = 4
        uniform_grid = RectilinearGrid(arch; size = (2, 2, Nz), x = (0, 1), y = (0, 1), z = (-1, 0))
        stretched_grid = RectilinearGrid(arch; size = (2, 2, Nz), x = (0, 1), y = (0, 1),
                                         z = collect(range(-1, 0, length = Nz + 1)))

        # Base's generic `mapreducedim!` walks a lazy operation element-by-element, which traced
        # arrays reject with "Scalar indexing is disallowed". Reductions must materialize first.
        for grid in (uniform_grid, stretched_grid)
            value_c = 2
            c = CenterField(grid); set!(c, value_c)
            value_d = 3
            d = CenterField(grid); set!(d, value_d)
            cd = value_c * value_d

            @test sum(c * d) ≈ cd * prod(size(grid))
            @test maximum(c * d) ≈ cd
            @test minimum(-c) ≈ -value_c
            @test mean(c * d) ≈ cd

            ∫cd = Field(Integral(c * d, dims = 3))
            @test all(≈(cd), Array(interior(∫cd)))
        end
    end

    @testset "set! from a function under trace" begin
        grid = RectilinearGrid(arch;
                               size = (4, 4, 4),
                               halo = (3, 3, 3),
                               extent = (1, 1, 1),
                               topology = (Periodic, Periodic, Bounded))

        # `set_to_function!` evaluates the function into a CPU twin of the field and then moves
        # the data in. That move has to broadcast: `copyto!(::SubArray{TracedRArray},
        # ::SubArray{Array})` has no specialized method, so Base walks it elementwise and hits
        # scalar `setindex!`, which makes the whole function uncompilable. Shapes agree by
        # construction, since the twin carries the field's own location and indices.
        #
        # A staggered location is included because that is where this first showed up in
        # practice, setting a model's velocities from a function.
        profile(x, y, z) = z

        for FieldType in (CenterField, XFaceField)
            u = FieldType(grid)
            set_from_function!(u) = (set!(u, profile); nothing)
            compiled_set! = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) set_from_function!(u)
            compiled_set!(u)

            # Eager `set!` takes the same path without tracing, so it is the reference.
            reference = FieldType(grid)
            set!(reference, profile)

            @test Array(interior(u)) == Array(interior(reference))
        end
    end

    @testset "Field reductions on RectilinearGrid" begin
        grid = RectilinearGrid(arch;
                               size = (10, 10, 10),
                               extent = (1, 1, 1))

        c = CenterField(grid)
        set!(c, (x, y, z) -> z)

        @test minimum(c) ≈ -0.95
        @test maximum(c) ≈ -0.05
    end

    @testset "Compiled Field reductions return numbers" begin
        grid = RectilinearGrid(arch; size = (2, 2, 4), extent = (1, 1, 1))
        c = CenterField(grid)
        set!(c, 2)

        # With Reactant on Julia 1.13, linear indexing into a traced view returns a one-element
        # array, so reductions to a number must extract their result with Cartesian indexing
        for reduction in (sum, maximum, minimum, mean)
            compiled_reduction = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) reduction(c)
            @test compiled_reduction(c) isa Number
        end
    end
end

select_snapshot!(c, fts, n) = set!(c, fts[n])
interpolate_in_time!(c, fts, t) = set!(c, fts[Time(t)])

@testset "Reactant FieldTimeSeries tests" begin
    @info "Testing the use of a `FieldTimeSeries` on a `ReactantState` arch..."

    arch = ReactantState()
    Nx, Ny, Nz = (10, 10, 10) # number of cells
    grid = RectilinearGrid(arch; size=(Nx, Ny, Nz), extent=(1, 1, 1))
    fts  = FieldTimeSeries{Center, Center, Center}(grid, sort(rand(10)))

    # Test I can index into a Reactant FieldTimeSeries
    @test fts[5] isa Field

    # Index and interpolate in time with a traced index and time, as a compiled model does
    # with `clock.time`, and compare with the CPU
    cpu_grid = on_architecture(CPU(), grid)
    for times in (0:3600.0:7200.0, [0.0, 1000.0, 7200.0]), time_indexing in (Clamp(), Cyclical())
        fts     = FieldTimeSeries{Center, Center, Center}(grid, times; time_indexing)
        cpu_fts = FieldTimeSeries{Center, Center, Center}(cpu_grid, times; time_indexing)
        for (n, value) in enumerate((1, 4, 2))
            set!(fts[n], value)
            set!(cpu_fts[n], value)
        end

        c = CenterField(grid)
        cpu_c = CenterField(cpu_grid)

        r_select! = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) select_snapshot!(c, fts, Reactant.ConcreteRNumber(1))
        r_select!(c, fts, Reactant.ConcreteRNumber(2))
        select_snapshot!(cpu_c, cpu_fts, 2)
        @test Array(interior(c)) == Array(interior(cpu_c))

        r_interpolate! = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) interpolate_in_time!(c, fts, Reactant.ConcreteRNumber(0.0))
        for t in (-1800.0, 900.0, 3600.0, 5400.0, 9000.0)
            r_interpolate!(c, fts, Reactant.ConcreteRNumber(t))
            interpolate_in_time!(cpu_c, cpu_fts, t)
            @test Array(interior(c)) ≈ Array(interior(cpu_c))
        end
    end
end

@testset "Field materialize traced" begin
    Nx, Nz = (128, 64)
    Lx, Lz = (1_000, 200)
    grid_ad = RectilinearGrid(ReactantState(); size = (Nx, Nz),
                              x = (-Lx/2, Lx/2), z = (0, Lz),
                              topology = (Periodic, Flat, Bounded))
    δρᵢ  = CenterField(grid_ad)
    @test maximum(δρᵢ) == maximum(Array(interior(δρᵢ)))
end

@testset "Fields allocated inside a compiled function on a lat-lon grid" begin
    # `c = λ`, so a polar halo (the zonal mean) differs from a zero-gradient one
    doubled(c) = parent(compute!(Field(2c)))

    for latitude in ((30, 40), (0, 90), (-90, 0), (-90, 90))
        kw = (; size=(8, 8, 4), longitude=(0, 360), latitude, z=(0, 1000))
        cpu_grid = LatitudeLongitudeGrid(CPU(); kw...)
        grid = LatitudeLongitudeGrid(ReactantState(); kw...)
        pole(reaches) = reaches ? Oceananigans.Grids.Pole() : nothing
        @test (grid.south_pole, grid.north_pole) === (cpu_grid.south_pole, cpu_grid.north_pole) ===
              (pole(latitude[1] == -90), pole(latitude[2] == 90))

        cpu_c = CenterField(cpu_grid)
        c = CenterField(grid)
        set!(cpu_c, (λ, φ, z) -> λ)
        set!(c, (λ, φ, z) -> λ)
        @test Array(@jit compile_options=reactant_compile_options(raise=false, raise_first=false) doubled(c)) ≈ Array(doubled(cpu_c))
    end
end

# A field set from another one on a different grid is interpolated on the CPU, with the source's halos
# filled: the cells next to a boundary read them
@testset "set! between ReactantState fields on different grids" begin
    function coarse_to_fine(arch)
        coarse = CenterField(RectilinearGrid(arch; size = (2, 1, 1), x = (0, 1), y = (0, 1), z = (0, 1)))
        fine = CenterField(RectilinearGrid(arch; size = (4, 1, 1), x = (0, 1), y = (0, 1), z = (0, 1)))
        set!(coarse, (x, y, z) -> x)
        set!(fine, coarse)
        return Array(interior(fine))
    end

    @test coarse_to_fine(ReactantState()) ≈ coarse_to_fine(CPU())
end

# Host data with missing values (a NetCDF read) reaches ReactantState as a float array with NaN, plain, viewed or
# reshaped, and reshaped host data keeps its shape
@testset "on_architecture of host data with missing values and reshaped host data" begin
    data = Union{Missing, Float32}[1, missing, 1, 2]
    for (host, expected) in ((data, Float32[1, NaN, 1, 2]),
                             (view(data, 1:3), Float32[1, NaN, 1]),
                             (reshape(data, 2, 2), Float32[1 1; NaN 2]),
                             (reshape(view(data, 1:4), 2, 2), Float32[1 1; NaN 2]),
                             (reshape(view(Float32[1, 2, 3, 4], 1:4), 1, 4), Float32[1 2 3 4]))
        device = on_architecture(ReactantState(), host)
        @test device isa Reactant.AbstractConcreteArray{Float32}
        @test size(device) == size(host)
        @test isequal(Array(device), expected)
    end
end

@kernel function _shift_fractional_indices!(shifted, fractional_indices, cells)
    i, j = @index(Global, NTuple)
    δi, δj = cells[i]
    fi = fractional_indices[i, j]
    @inbounds shifted[i, j] = FractionalIndices(fi.i + δi, fi.j + δj, fi.k)
end

shift_fractional_indices!(arch, shifted, fractional_indices, cells) =
    _shift_fractional_indices!(device(arch), 16)(shifted, fractional_indices, cells; ndrange=size(shifted))

@testset "on_architecture of index tuples and fractional indices" begin
    cells = [(Int16(i), Int16(2i)) for i in 1:4]
    fractional_indices = [FractionalIndices(i + 0.5, j / 4, nothing) for i in 1:4, j in 1:3]
    shifted = similar(fractional_indices)
    shift_fractional_indices!(CPU(), shifted, fractional_indices, cells)

    reactant_cells = on_architecture(arch, cells)
    reactant_fractional_indices = on_architecture(arch, fractional_indices)
    reactant_shifted = on_architecture(arch, similar(fractional_indices))

    @allowscalar begin
        @test collect(reactant_cells) == cells
        @test collect(reactant_fractional_indices) == fractional_indices
    end

    compiled_shift! = @compile compile_options=reactant_compile_options() shift_fractional_indices!(arch, reactant_shifted, reactant_fractional_indices, reactant_cells)
    compiled_shift!(arch, reactant_shifted, reactant_fractional_indices, reactant_cells)
    @test @allowscalar collect(reactant_shifted) == shifted
end

@kernel function _label_cells!(c)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = i + 10j + 100k
end

@kernel function _label_columns!(c)
    i, j = @index(Global, NTuple)
    @inbounds c[i, j, 1] = i + 10j
end

label_cells!(c) = launch!(architecture(c.grid), c.grid, :xyz, _label_cells!, c)
label_columns!(c) = launch!(architecture(c.grid), c.grid, :xy, _label_columns!, c)

# The columns with x > 0.75 are immersed, so a kernel that visits them would label them
@testset "Kernels over the active cells map of an ImmersedBoundaryGrid on ReactantState" begin
    grid_kw = (size=(8, 6, 4), halo=(3, 3, 3), x=(0, 1), y=(0, 1), z=(-1, 0), topology=(Periodic, Bounded, Bounded))
    step_bottom(x, y) = ifelse(x > 0.75, 0, -0.5)
    cpu_grid = ImmersedBoundaryGrid(RectilinearGrid(CPU(); grid_kw...), GridFittedBottom(step_bottom); active_cells_map=true)
    cpu_cells = CenterField(cpu_grid)
    cpu_columns = Field{Center, Center, Nothing}(cpu_grid)
    label_cells!(cpu_cells)
    label_columns!(cpu_columns)

    built_grid = ImmersedBoundaryGrid(RectilinearGrid(arch; grid_kw...), GridFittedBottom(step_bottom); active_cells_map=true)
    moved_grid = on_architecture(arch, cpu_grid)
    constant_grid = OceananigansReactantExt.constant_with_arch(cpu_grid, arch)

    @testset "$name grid" for (name, grid) in (("Built", built_grid), ("Moved", moved_grid), ("Constant", constant_grid))
        cells = CenterField(grid)
        columns = Field{Center, Center, Nothing}(grid)
        compiled_label_cells! = @compile compile_options=reactant_compile_options() label_cells!(cells)
        compiled_label_columns! = @compile compile_options=reactant_compile_options() label_columns!(columns)
        compiled_label_cells!(cells)
        compiled_label_columns!(columns)
        @test Array(interior(cells)) == Array(interior(cpu_cells))
        @test Array(interior(columns)) == Array(interior(cpu_columns))
    end
end

# Without host copies, reducing or broadcasting over a node view reads device arrays element by element: a
# scalar-indexing error
@testset "Node accessors of ReactantState grids return host arrays" begin
    latlon_grid(arch) = LatitudeLongitudeGrid(arch; size=(16, 16, 4), longitude=(-100, -90), latitude=(30, 40), z=(0, 1000))
    stretched_grid(arch) = RectilinearGrid(arch; size=(4, 4, 4), x=[0, 1, 3, 6, 10], y=[0, 2, 3, 7, 8], z=[0, 1, 3, 6, 10])

    reactant_latlon, cpu_latlon = latlon_grid(ReactantState()), latlon_grid(CPU())
    reactant_stretched, cpu_stretched = stretched_grid(ReactantState()), stretched_grid(CPU())

    for ℓ in (Center(), Face()), with_halos in (false, true)
        @test xnodes(reactant_latlon, ℓ, ℓ; with_halos) ≈ xnodes(cpu_latlon, ℓ, ℓ; with_halos)
        @test ynodes(reactant_latlon, ℓ; with_halos) ≈ ynodes(cpu_latlon, ℓ; with_halos)
        @test extrema(λnodes(reactant_latlon, ℓ; with_halos)) == extrema(λnodes(cpu_latlon, ℓ; with_halos))
        @test extrema(φnodes(reactant_latlon, ℓ; with_halos)) == extrema(φnodes(cpu_latlon, ℓ; with_halos))
        @test extrema(znodes(reactant_latlon, ℓ; with_halos)) == extrema(znodes(cpu_latlon, ℓ; with_halos))

        @test extrema(xnodes(reactant_stretched, ℓ; with_halos)) == extrema(xnodes(cpu_stretched, ℓ; with_halos))
        @test extrema(ynodes(reactant_stretched, ℓ; with_halos)) == extrema(ynodes(cpu_stretched, ℓ; with_halos))
        @test extrema(znodes(reactant_stretched, ℓ; with_halos)) == extrema(znodes(cpu_stretched, ℓ; with_halos))
    end
end

@testset "Updating a FieldTimeSeries whose window holds every snapshot, at a traced time" begin
    times = [0.0, 1.0, 2.0, 3.0]
    grid = RectilinearGrid(ReactantState(); size = (2, 2, 2), extent = (1, 1, 1))
    fts = FieldTimeSeries{Center, Center, Center}(grid, times; backend = InMemory(length(times)))
    refresh!(fts, t) = (update_field_time_series!(fts, Time(t)); nothing)

    t = Reactant.ConcreteRNumber(1.5)
    @jit compile_options=reactant_compile_options(raise=false, raise_first=false) refresh!(fts, t)
    @test fts.backend.start == 1
    @test length(fts.backend) == length(times)
end

@testset "A Field of a TimeSeriesInterpolation on a device clock, at a traced time" begin
    grid = RectilinearGrid(ReactantState(); size = (2, 2, 2), extent = (1, 1, 1))
    fts = FieldTimeSeries{Center, Center, Center}(grid, [0.0, 10.0])
    set!(fts[1], 1)
    set!(fts[2], 3)
    clock = Clock(grid)
    interpolated = Field(TimeSeriesInterpolation(fts, grid; clock))

    refresh!(field, clock, t) = (clock.time = t; compute!(field); nothing)
    @jit compile_options=reactant_compile_options(raise_first=false) refresh!(interpolated, clock, Reactant.ConcreteRNumber(5.0))
    @test all(Array(interior(interpolated)) .≈ 2)
end

@kernel function _bracket!(low, high, column, z, N)
    n = @index(Global, Linear)
    i₁, i₂ = Oceananigans.Fields.index_binary_search(column, z[n], N)
    @inbounds low[n] = i₁
    @inbounds high[n] = i₂
end

bracket!(low, high, column, z) = _bracket!(get_backend(low), 16)(low, high, column, z, length(column); ndrange=length(low))

# A search with an early `return` inside its loop cannot be raised ("cannot raise op to stablehlo")
@testset "index_binary_search inside a raised kernel" begin
    column = Float32.(cumsum(1:16))
    midpoints = (column[1:end-1] .+ column[2:end]) ./ 2
    points = vcat(column, midpoints, column[1] - 1, column[end] + 1)

    low = Reactant.to_rarray(zeros(Int, length(points)))
    high = Reactant.to_rarray(zeros(Int, length(points)))
    reactant_column, reactant_points = Reactant.to_rarray(column), Reactant.to_rarray(points)
    raised_bracket! = @compile compile_options=reactant_compile_options() bracket!(low, high, reactant_column, reactant_points)
    raised_bracket!(low, high, reactant_column, reactant_points)

    expected = [Oceananigans.Fields.index_binary_search(column, z, length(column)) for z in points]
    @test Array(low) == first.(expected)
    @test Array(high) == last.(expected)
end

@kernel function _double_shifted!(data, s)
    i, j, k = @index(Global, NTuple)
    data[i + s, j, k] = 2 * data[i + s, j, k]
end

# Without `@inbounds`, and with a traced offset, the bounds check of `StaticStridesOffsetArray` reaches Reactant's raising
double_shifted!(c, s) = launch!(architecture(c.grid), c.grid, :xyz, _double_shifted!, c.data, s)

@testset "Bounds-checked StaticStridesOffsetArray indexing inside a raised kernel" begin
    grid = RectilinearGrid(ReactantState(); size = (4, 4, 2), extent = (1, 1, 1))
    c = CenterField(grid)
    set!(c, 1)
    s = Reactant.ConcreteRNumber(0)
    @test c.data isa StaticStridesOffsetArray
    compiled_double! = @compile compile_options=reactant_compile_options() double_shifted!(c, s)
    compiled_double!(c, s)
    @test all(Array(interior(c)) .== 2)
end

@kernel function _store_adaptive_Δt!(c, td)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = td.Δt
end

function store_adaptive_Δt!(c, td, Δt)
    td.Δt[] = Δt
    grid = c.grid
    launch!(architecture(grid), grid, :xyz, _store_adaptive_Δt!, c, td)
    return nothing
end

@kernel function _add_constant_fields!(c, zero_field, one_field)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = c[i, j, k] + zero_field[i, j, k] + one_field[i, j, k]
end

# `eltype(grid)` is traced inside a compiled function: the ZeroField and OneField built from it hold the plain type
function add_constant_fields!(c)
    grid = c.grid
    FT = eltype(grid)
    launch!(architecture(grid), grid, :xyz, _add_constant_fields!, c, ZeroField(FT), Oceananigans.Fields.OneField(FT))
    return nothing
end

@testset "ZeroField and OneField of a traced element type in a kernel" begin
    @test ZeroField(Reactant.TracedRNumber{Float64}) isa ZeroField{Float64, 3}
    @test Oceananigans.Fields.OneField(Reactant.TracedRNumber{Float32}) isa Oceananigans.Fields.OneField{Float32, 3}
    @test ZeroField(Float64) isa ZeroField{Float64, 3}

    grid = LatitudeLongitudeGrid(ReactantState(); size = (4, 4, 2), longitude = (0, 40), latitude = (20, 50), z = (0, 1000))
    c = CenterField(grid)
    set!(c, 2)
    compiled_add! = @compile compile_options=reactant_compile_options() add_constant_fields!(c)
    compiled_add!(c)
    @test all(Array(interior(c)) .== 3)
end

# A traced Δt held by AdaptiveVerticallyImplicitDiscretization must be adapted when it is passed to a kernel
@testset "AdaptiveVerticallyImplicitDiscretization with a traced Δt in a kernel" begin
    grid = RectilinearGrid(ReactantState(); size = (2, 2, 2), extent = (1, 1, 1))
    c = CenterField(grid)
    td = Oceananigans.TimeSteppers.AdaptiveVerticallyImplicitDiscretization(0.5, Ref(Reactant.ConcreteRNumber(0.0)))
    @jit compile_options=reactant_compile_options(raise=false, raise_first=false) store_adaptive_Δt!(c, td, Reactant.ConcreteRNumber(3.0))
    @test all(Array(interior(c)) .== 3)
end

# An eagerly computed average divides its sum over the whole array: a broadcast into the interior,
# a `SubArray`, indexes a device array element by element. Over a stretched direction the volume
# it divides by is a field.
@testset "Eager averages of fields on ReactantState" begin
    kw = (size = (4, 4, 4), x = (0, 4), y = (0, 4), z = [0, 0.5, 1.5, 3, 4], topology = (Periodic, Periodic, Bounded))
    profile(x, y, z) = z + x / 10
    averages = map((CPU(), ReactantState())) do arch
        c = CenterField(RectilinearGrid(arch; kw...))
        set!(c, profile)
        (horizontal = Field(Average(c, dims = (1, 2))), vertical = Field(Average(c, dims = 3)), total = Field(Average(c)))
    end
    cpu, reactant = averages
    @testset "$name" for name in keys(cpu)
        @test Array(interior(reactant[name])) ≈ Array(interior(cpu[name]))
        @test all(isfinite, Array(parent(reactant[name])))
    end
end

@testset "Sharded grid stride-alignment validation" begin
    aligned = OceananigansReactantExt.Grids.aligned_sharded_axis_size
    warn_straddling = OceananigansReactantExt.Grids.warn_straddling_sharded_size

    function mock_sharded_arch(Rx, Ry; local_rank = 0)
        mesh = Reactant.Sharding.Mesh(reshape(collect(0:(Rx * Ry - 1)), Rx, Ry), (:x, :y))
        return Distributed{nothing}(ReactantState(), Partition(Rx, Ry), (Rx, Ry, 1),
                                    local_rank, (1, 1, 1), mesh, nothing,
                                    Threads.Atomic{UInt64}(0), Int[])
    end

    # Regular 8,192-chip (128x128) TPU grid (R=128, H=4): 145408 -> 145400 (128 * 1136 - 8)
    @test aligned(145408, 4, 8, 128) == 145400
    @test cld(145400, 128) == cld(145408, 128) == 1136

    # Stretched axis / FaceFolded y-axis (extra = 2H + 1 = 9): 145408 -> 145399
    @test aligned(145408, 4, 9, 128) == 145399
    @test cld(145399, 128) == cld(145408, 128) == 1136

    # Small N where R*S - extra < H bumps to the first stride with R*S - extra >= H
    @test aligned(10, 4, 8, 10) == 12
    @test cld(12, 10) == cld(20, 10) == 2

    # Impossible alignment returns nothing
    @test aligned(16, 4, 8, 8) === nothing
    @test aligned(10, 4, 9, 10; require_even = true) === nothing

    # Even-Nx preservation (TripolarGrid)
    @test aligned(145408, 4, 8, 128; require_even = true) == 145400
    @test aligned(13, 4, 8, 13; require_even = true) == 4
    @test aligned(99, 4, 8, 9; require_even = true) == 100
    @test aligned(12, 3, 9, 12; require_even = true) == 14
    for (N, H, extra, R) in ((145408, 4, 8, 128), (13, 4, 8, 13), (99, 4, 8, 9), (12, 3, 9, 12))
        Na = aligned(N, H, extra, R; require_even = true)
        @test iseven(Na)
        @test Na >= max(H, 1)
        @test cld(Na, R) == cld(Na + extra, R)
    end

    arch128 = mock_sharded_arch(128, 1)
    withenv("OCEANANIGANS_WARN_SHARD_STRIDE_DRIFT" => nothing) do
        @test_logs (:warn, r"x-axis size N=145408.*max haloed size 145416.*up to 127 elements.*Consider N=145400.*stride 1136.*evenly divisible by 128.*OCEANANIGANS_WARN_SHARD_STRIDE_DRIFT=false") warn_straddling(arch128, 145408, 4, 8, 1, "x")
        @test_logs (:warn, r"x-axis size N=145408.*max haloed size 145417.*Consider N=145399.*stride 1136.*evenly divisible by 128") warn_straddling(arch128, 145408, 4, 9, 1, "x")
        @test_logs warn_straddling(arch128, 145400, 4, 8, 1, "x")
        @test_logs warn_straddling(arch128, 145399, 4, 9, 1, "x")
        @test_logs warn_straddling(arch128, 145408, 0, 0, 1, "x")
        @test_logs warn_straddling(mock_sharded_arch(128, 1; local_rank = 1), 145408, 4, 8, 1, "x")

        # Small meshes (R <= extra) and impossible require_even cases stay silent
        @test_logs warn_straddling(mock_sharded_arch(4, 2), 4544, 4, 8, 1, "x")
        @test_logs warn_straddling(mock_sharded_arch(8, 1), 16, 4, 8, 1, "x")
        @test_logs warn_straddling(mock_sharded_arch(10, 1), 10, 4, 9, 1, "x"; require_even = true)

        # When require_even decrements by 1, N_aligned + extra is not divisible by R
        @test_logs (:warn, r"Consider N=4 so both interior and haloed arrays share shard stride 1\. Set ") warn_straddling(mock_sharded_arch(13, 1), 13, 4, 8, 1, "x"; require_even = true)

        # Grid-level `extra` accounting: regular LLG (2H), stretched LLG (2H + 1), CenterFolded (2H), FaceFolded (2H + 1)
        arch16 = mock_sharded_arch(16, 16)
        regular_llg = LatitudeLongitudeGrid(CPU(); size = (16, 14, 2), halo = (1, 1, 1), longitude = (0, 360), latitude = (-60, 60), z = (0, 1))
        @test_logs (:warn, r"x-axis size N=16.*Consider N=14") warn_straddling(arch16, regular_llg)

        stretched_llg = LatitudeLongitudeGrid(CPU(); size = (14, 14, 2), halo = (1, 1, 1),
                                              longitude = collect(range(0, 360, length = 15)),
                                              latitude = collect(range(-60, 60, length = 15)),
                                              z = (0, 1))
        @test_logs (:warn, r"x-axis size N=14.*max haloed size 17.*Consider N=13") (:warn, r"y-axis size N=14.*max haloed size 17.*Consider N=13") warn_straddling(arch16, stretched_llg)

        cf_tripolar = TripolarGrid(CPU(); size = (24, 24, 2), halo = (4, 4, 4))
        @test_logs warn_straddling(arch16, cf_tripolar; require_even_x = true)

        ff_tripolar = TripolarGrid(CPU(); size = (32, 24, 2), halo = (4, 4, 4), fold_topology = Oceananigans.Grids.FaceFolded)
        @test_logs (:warn, r"x-axis size N=32.*Consider N=24") (:warn, r"y-axis size N=24.*max haloed size 33.*Consider N=23") warn_straddling(arch16, ff_tripolar; require_even_x = true)
    end

    for disabled in ("false", "0")
        withenv("OCEANANIGANS_WARN_SHARD_STRIDE_DRIFT" => disabled) do
            @test_logs warn_straddling(arch128, 145408, 4, 8, 1, "x")
        end
    end
    withenv("OCEANANIGANS_WARN_SHARD_STRIDE_DRIFT" => "true") do
        @test_logs (:warn, r"Consider N=145400") warn_straddling(arch128, 145408, 4, 8, 1, "x")
    end

    # Single-device ShardedDistributed constructors remain silent and execute cleanly
    arch1 = Distributed(ReactantState(); devices = Reactant.devices()[1:1], partition = Partition(1, 1))
    @test_logs LatitudeLongitudeGrid(arch1; size = (4, 4, 2), halo = (1, 1, 1), longitude = (0, 360), latitude = (-60, 60), z = (0, 1))
    @test_logs RectilinearGrid(arch1; size = (4, 4, 2), halo = (1, 1, 1), extent = (1, 1, 1))
    @test_logs TripolarGrid(arch1; size = (12, 12, 2), halo = (4, 4, 4))
end

@testset "MultiRegionField Adapt.parent_type and tracing on ReactantState" begin
    grid = RectilinearGrid(ReactantState(); size = (8, 4, 2), extent = (1, 1, 1))
    mrg = Oceananigans.MultiRegion.MultiRegionGrid(grid; partition = Oceananigans.MultiRegion.XPartition(2))
    c = CenterField(mrg)
    @test Adapt.parent_type(typeof(c)) === typeof(c)

    set!(c, 1)
    increment_regions!(f) = (for r in 1:length(f.grid); parent(Oceananigans.MultiRegion.getregion(f, r)) .+= 1; end; nothing)
    compiled_inc! = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) increment_regions!(c)
    compiled_inc!(c)
    for r in 1:length(mrg)
        @test all(Array(interior(c[r])) .== 2)
    end
end

@testset "Reductions of conditioned and multi-region operations on ReactantState" begin
    llg_cpu = LatitudeLongitudeGrid(CPU(); size = (8, 6, 4), longitude = (0, 360), latitude = (-60, 60), z = (-1000, 0))
    llg_r = LatitudeLongitudeGrid(ReactantState(); size = (8, 6, 4), longitude = (0, 360), latitude = (-60, 60), z = (-1000, 0))
    bottom(λ, φ) = -500 + 200 * cosd(λ) * cosd(φ)
    ibg_cpu = ImmersedBoundaryGrid(llg_cpu, GridFittedBottom(bottom))
    ibg_r = ImmersedBoundaryGrid(llg_r, GridFittedBottom(bottom))

    c_cpu = CenterField(ibg_cpu)
    c_r = CenterField(ibg_r)
    set!(c_cpu, (λ, φ, z) -> 1 + sind(λ) + z / 1000)
    set!(c_r, (λ, φ, z) -> 1 + sind(λ) + z / 1000)

    @test sum(c_r) ≈ sum(c_cpu)
    @test maximum(c_r) ≈ maximum(c_cpu)
    @test minimum(c_r) ≈ minimum(c_cpu)
    @test mean(c_r) ≈ mean(c_cpu)

    ∫c_cpu = Field(Integral(c_cpu))
    ∫c_r = Field(Integral(c_r))
    @test Array(interior(∫c_r)) ≈ Array(interior(∫c_cpu))

    @test minimum_xspacing(ibg_r) ≈ minimum_xspacing(ibg_cpu)
    @test minimum_yspacing(ibg_r) ≈ minimum_yspacing(ibg_cpu)
    @test minimum_zspacing(ibg_r) ≈ minimum_zspacing(ibg_cpu)

    # Single panel of a MultiRegionGrid has connected halos that cannot be filled standalone;
    # non-uniform spacings produce a KernelFunctionOperation (`ReactantOperation`).
    x = [0, 1, 3, 6, 10, 15, 21, 28, 36]
    y = [0, 1, 3, 6, 10]
    z = [0, 1, 3]
    mrg_cpu = Oceananigans.MultiRegion.MultiRegionGrid(RectilinearGrid(CPU(); size = (8, 4, 2), x, y, z);
                                                       partition = Oceananigans.MultiRegion.XPartition(2))
    mrg_r = Oceananigans.MultiRegion.MultiRegionGrid(RectilinearGrid(ReactantState(); size = (8, 4, 2), x, y, z);
                                                     partition = Oceananigans.MultiRegion.XPartition(2))
    @test minimum_xspacing(mrg_r) ≈ minimum_xspacing(mrg_cpu)
    @test minimum_yspacing(mrg_r) ≈ minimum_yspacing(mrg_cpu)
    @test minimum_zspacing(mrg_r) ≈ minimum_zspacing(mrg_cpu)
end

@testset "cpu_interpolating_time_indices on ReactantState with traced vector times" begin
    grid = RectilinearGrid(ReactantState(); size = (2, 2, 2), extent = (1, 1, 1))
    cpu_grid = on_architecture(CPU(), grid)
    times = [0.0, 1000.0, 7200.0]

    time_indices(fts, t) = cpu_interpolating_time_indices(architecture(fts), fts.times, fts.time_indexing, t)

    for time_indexing in (Clamp(), Cyclical())
        fts = FieldTimeSeries{Center, Center, Center}(grid, times; time_indexing)
        cpu_fts = FieldTimeSeries{Center, Center, Center}(cpu_grid, times; time_indexing)
        compiled_indices = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) time_indices(fts, Reactant.ConcreteRNumber(0.0))

        for t in (-100.0, 0.0, 500.0, 4100.0, 9000.0)
            r_interp = compiled_indices(fts, Reactant.ConcreteRNumber(t))
            cpu_interp = time_indices(cpu_fts, t)
            @test Reactant.to_number(r_interp.fractional_index) ≈ cpu_interp.fractional_index
            @test Reactant.to_number(r_interp.first_index) == cpu_interp.first_index
            @test Reactant.to_number(r_interp.second_index) == cpu_interp.second_index
        end
    end
end

const traced_time_step_type = Ref{Any}()

# The type of the step the time steppers hand to their kernels, as seen while a step is traced
function record_time_step_type(grid, Δt)
    traced_time_step_type[] = typeof(Oceananigans.Utils.kernel_time_step(architecture(grid), grid, Δt))
    return nothing
end

# Inside a compiled function `eltype(grid)` is plain on a regularly spaced RectilinearGrid and traced on a LatitudeLongitudeGrid
@testset "kernel_time_step converts Δt to the float type of the grid" begin
    for FT in (Float32, Float64)
        grids = (RectilinearGrid(ReactantState(), FT; size = (2, 2, 2), extent = (1, 1, 1)),
                 LatitudeLongitudeGrid(ReactantState(), FT; size = (4, 4, 2), longitude = (0, 40), latitude = (20, 50), z = (0, 1000)))

        for grid in grids
            @jit compile_options=reactant_compile_options(raise=false, raise_first=false) record_time_step_type(grid, 60.0)
            @test traced_time_step_type[] == FT

            @jit compile_options=reactant_compile_options(raise=false, raise_first=false) record_time_step_type(grid, Reactant.ConcreteRNumber(60.0))
            @test traced_time_step_type[] == Reactant.TracedRNumber{FT}
        end
    end

    grid = RectilinearGrid(ReactantState(), Float32; size = (4, 4, 4), extent = (1, 1, 1))
    model = HydrostaticFreeSurfaceModel(grid;
                                        free_surface = ExplicitFreeSurface(),
                                        momentum_advection = nothing,
                                        tracer_advection = nothing,
                                        timestepper = :QuasiAdamsBashforth2)
    for Δt in (1.0, Reactant.ConcreteRNumber(1.0))
        hlo = string(Reactant.@code_hlo time_step!(model, Δt))
        @test !occursin(r"tensor<[^>]+xf64>", hlo)
    end
end

# A compiled step assigns a traced Δt to the discretization, which a host number cannot hold
@testset "materialize_advection puts the Δt of AdaptiveVerticallyImplicitDiscretization on the device" begin
    for FT in (Float32, Float64)
        grid = RectilinearGrid(ReactantState(), FT; size = (2, 2, 2), extent = (1, 1, 1))
        grids = Any[grid]
        if length(Reactant.devices()) >= 2
            arch2 = Distributed(ReactantState(); devices = Reactant.devices()[1:2], partition = Partition(2, 1))
            push!(grids, RectilinearGrid(arch2, FT; size = (4, 4, 2), halo = (1, 1, 1), extent = (1, 1, 1)))
        end

        for g in grids, scheme in (Centered, UpwindBiased, WENO)
            advection = scheme(time_discretization = Oceananigans.TimeSteppers.AdaptiveVerticallyImplicitDiscretization(FT))
            advection = Oceananigans.Advection.materialize_advection(advection, g)
            td = Oceananigans.TimeSteppers.time_discretization(advection)
            @test td.Δt[] isa Reactant.ConcreteRNumber{FT}
            Oceananigans.Advection.set_adaptive_timestep!(td.Δt, 5.0)
            @test Reactant.to_number(td.Δt[]) == FT(5.0)
            clk = Clock(g)
            clk.last_Δt = 12.5
            Oceananigans.Advection.set_adaptive_timestep!(td.Δt, clk.last_Δt)
            @test Reactant.to_number(td.Δt[]) == FT(12.5)
        end
    end
end

@testset "convert_time and ProgressiveSlowForcing with traced clock/Δτ" begin
    for FT in (Float32, Float64)
        for grid in (RectilinearGrid(ReactantState(), FT; size = (2, 2, 2), extent = (1, 1, 1)),
                     LatitudeLongitudeGrid(ReactantState(), FT; size = (4, 4, 2), longitude = (0, 40), latitude = (20, 50), z = (0, 1000)))
            clock = Clock(grid)
            converted_time(g, c) = Oceananigans.TimeSteppers.convert_time(g, c).time
            t = @jit compile_options=reactant_compile_options(raise=false, raise_first=false) converted_time(grid, clock)
            @test t isa Reactant.ConcreteRNumber{FT}
        end

        grid = RectilinearGrid(ReactantState(), FT; size = (2, 2, 2), extent = (1, 1, 1))
        ts = Oceananigans.TimeSteppers.SplitRungeKuttaTimeStepper(stages = 3)
        SFS = Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces
        sf = SFS.materialize_slow_forcing(SFS.ProgressiveSlowForcing(ts), grid, nothing, nothing)
        get_w(sf, ts, Δτ) = SFS.stage_reconstruction(sf, ts, 2, Δτ)[3]
        w = @jit compile_options=reactant_compile_options(raise=false, raise_first=false) get_w(sf, ts, Reactant.ConcreteRNumber(60.0))
        @test w[2][1] isa Reactant.ConcreteRNumber{FT}
        @test w[3][1] isa Reactant.ConcreteRNumber{FT}
    end
end

@testset "Sharded MutableVerticalDiscretization grids" begin
    arch1 = Distributed(ReactantState(); devices = Reactant.devices()[1:1], partition = Partition(1, 1))
    z_mut = MutableVerticalDiscretization((-1000, 0))

    for grid in (RectilinearGrid(arch1, Float32; size = (4, 4, 2), halo = (1, 1, 1), x = (0, 1), y = (0, 1), z = z_mut),
                 LatitudeLongitudeGrid(arch1, Float32; size = (4, 4, 2), halo = (1, 1, 1), longitude = (0, 40), latitude = (20, 50), z = z_mut),
                 TripolarGrid(arch1, Float32; size = (12, 12, 2), halo = (4, 4, 2), z = z_mut))
        @test grid.z isa MutableVerticalDiscretization
        @test parent(grid.z.ηⁿ) isa Reactant.AbstractConcreteArray{Float32}
        @test parent(grid.z.σᶜᶜⁿ) isa Reactant.AbstractConcreteArray{Float32}
        @test parent(grid.z.∂t_σ) isa Reactant.AbstractConcreteArray{Float32}
    end
end

@kernel function _eval_column_heights!(depth, zb_out, zt_out, grid)
    i, j = @index(Global, NTuple)
    @inbounds depth[i, j, 1] = Oceananigans.Grids.static_column_depthᶜᶜᵃ(i, j, grid)
    @inbounds zb_out[i, j, 1] = Oceananigans.ImmersedBoundaries.bottom_height(i, j, grid)
    @inbounds zt_out[i, j, 1] = Oceananigans.ImmersedBoundaries.top_height(i, j, grid)
end

function run_column_heights!(d, zb, zt, grid)
    Oceananigans.Utils.launch!(Oceananigans.Architectures.architecture(grid), grid, :xy, _eval_column_heights!, d, zb, zt, grid)
    return nothing
end

@testset "GridFittedVerticalBoundaries reads materialized heights directly on Reactant" begin
    z_faces = Float32[-1000, -700, -450, -250, -100, -30, 0]

    for ib_maker in (
        () -> GridFittedBottom((x, y) -> Float32(-600 + 200 * sin(x) * cos(y))),
        () -> Oceananigans.ImmersedBoundaries.GridFittedVerticalBoundaries(
            bottom_height = (x, y) -> Float32(-600 + 700 * (x / 100)),
            top_height = (x, y) -> Float32(-100 - 300 * (y / 100)),
        ),
        () -> Oceananigans.ImmersedBoundaries.GridFittedVerticalBoundaries(
            bottom_height = nothing,
            top_height = (x, y) -> Float32(-150 - 200 * (y / 100)),
        ),
    )
        cpu_ug = RectilinearGrid(CPU(), Float32; size = (8, 8, 6), x = (0, 100), y = (0, 100), z = z_faces, halo = (2, 2, 2))
        cpu_g = ImmersedBoundaryGrid(cpu_ug, ib_maker())
        cpu_d, cpu_zb, cpu_zt = (CenterField(cpu_g; indices = (:, :, 1)) for _ in 1:3)
        run_column_heights!(cpu_d, cpu_zb, cpu_zt, cpu_g)

        r_ug = RectilinearGrid(ReactantState(), Float32; size = (8, 8, 6), x = (0, 100), y = (0, 100), z = z_faces, halo = (2, 2, 2))
        r_g = ImmersedBoundaryGrid(r_ug, ib_maker())
        r_d, r_zb, r_zt = (CenterField(r_g; indices = (:, :, 1)) for _ in 1:3)

        hlo = string(Reactant.@code_hlo run_column_heights!(r_d, r_zb, r_zt, r_g))
        @test !occursin("stablehlo.gather", hlo)
        @test !occursin("stablehlo.scatter", hlo)

        compiled! = Reactant.@compile run_column_heights!(r_d, r_zb, r_zt, r_g)
        compiled!(r_d, r_zb, r_zt, r_g)
        @test Array(interior(r_d)) == Array(interior(cpu_d))
        @test Array(interior(r_zb)) == Array(interior(cpu_zb))
        @test Array(interior(r_zt)) == Array(interior(cpu_zt))
    end
end

@testset "Host and compiled minimum_*spacing on ReactantState grids" begin
    llg_cpu = LatitudeLongitudeGrid(CPU(), Float32; size = (8, 6, 4), longitude = (0, 360), latitude = (-60, 60), z = [-1000, -500, -200, -50, 0])
    llg_r = LatitudeLongitudeGrid(ReactantState(), Float32; size = (8, 6, 4), longitude = (0, 360), latitude = (-60, 60), z = [-1000, -500, -200, -50, 0])

    ibg_cpu = ImmersedBoundaryGrid(llg_cpu, GridFittedBottom((λ, φ) -> -500))
    ibg_r = ImmersedBoundaryGrid(llg_r, GridFittedBottom((λ, φ) -> -500))

    x = Float32[0, 1, 3, 6, 10, 15, 21, 28, 36]
    y = Float32[0, 1, 3, 6, 10]
    z = Float32[0, 1, 3]
    mrg_cpu = Oceananigans.MultiRegion.MultiRegionGrid(RectilinearGrid(CPU(), Float32; size = (8, 4, 2), x, y, z);
                                                       partition = Oceananigans.MultiRegion.XPartition(2))
    mrg_r = Oceananigans.MultiRegion.MultiRegionGrid(RectilinearGrid(ReactantState(), Float32; size = (8, 4, 2), x, y, z);
                                                     partition = Oceananigans.MultiRegion.XPartition(2))

    for (g_r, g_cpu) in ((llg_r, llg_cpu), (ibg_r, ibg_cpu), (mrg_r, mrg_cpu))
        for min_fn in (minimum_xspacing, minimum_yspacing, minimum_zspacing)
            @test min_fn(g_r) ≈ min_fn(g_cpu)
            @test min_fn(g_r, Center(), Center(), Center()) ≈ min_fn(g_cpu, Center(), Center(), Center())
        end
    end

    # Inside @compile, Reactant.within_compile() keeps spacing reductions on device
    for min_fn in (minimum_xspacing, minimum_yspacing, minimum_zspacing)
        compiled_min = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) min_fn(llg_r)
        @test Reactant.to_number(compiled_min(llg_r)) ≈ min_fn(llg_cpu)

        compiled_min_loc = @compile compile_options=reactant_compile_options(raise=false, raise_first=false) min_fn(llg_r, Center(), Center(), Center())
        @test Reactant.to_number(compiled_min_loc(llg_r, Center(), Center(), Center())) ≈ min_fn(llg_cpu, Center(), Center(), Center())
    end
end
