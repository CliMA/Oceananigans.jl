# Virtual CPU devices, one process. The device count must be set before Reactant starts.
ENV["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

using Reactant, CUDA, Enzyme, Oceananigans, Random, Test
using Oceananigans.Architectures: ReactantState
using Oceananigans.Operators: Δxᶜᶠᶜ, δyTᵃᶜᵃ, δyTᵃᶠᵃ
using Oceananigans.Utils: KernelParameters, launch!
using KernelAbstractions: @kernel, @index
using Oceananigans.BoundaryConditions: UPivot, TPivot, FPivot, fill_halo_regions!,
                                       UPivotZipperBoundaryCondition, TPivotZipperBoundaryCondition, FPivotZipperBoundaryCondition

Reactant.set_default_backend("cpu")

const OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)
const reactant_compile_options = OceananigansReactantExt.reactant_compile_options

fold_boundary_condition(::Type{UPivot}, sign) = UPivotZipperBoundaryCondition(sign)
fold_boundary_condition(::Type{TPivot}, sign) = TPivotZipperBoundaryCondition(sign)
fold_boundary_condition(::Type{FPivot}, sign) = FPivotZipperBoundaryCondition(sign)

# Tracers, both velocities and corners, with and without a change of sign, a reduced field and the surface of a field
function folded_fields(grid, pivot)
    fields = Pair{String, Any}[]
    for LX in (Center, Face), LY in (Center, Face), sign in (1, -1)
        north = fold_boundary_condition(pivot, sign)
        boundary_conditions = FieldBoundaryConditions(grid, (LX(), LY(), Center()); north)
        push!(fields, "($LX, $LY), sign $sign" => Field{LX, LY, Center}(grid; boundary_conditions))
    end
    Nz = size(grid, 3)
    push!(fields, "(Center, Center, Nothing)" => Field{Center, Center, Nothing}(grid),
                  "surface of (Center, Center, Face)" => Field{Center, Center, Face}(grid; indices = (:, :, Nz+1:Nz+1)))
    return Tuple(first.(fields)), Tuple(last.(fields))
end

arrays(fields) = map(parent, fields)
random_arrays(fields, seed) = (rng = Xoshiro(seed); map(a -> randn(rng, Reactant.unwrapped_eltype(a), size(a)), arrays(fields)))
set_arrays!(fields, values) = foreach(copyto!, arrays(fields), values)

fill_all!(fields) = (foreach(fill_halo_regions!, fields); nothing)
weighted_squares(fields, weights) = (fill_all!(fields); sum(sum(w .* a .^ 2) for (w, a) in zip(weights, arrays(fields))))

function weighted_squares_gradient!(fields, dfields, weights)
    Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.Reverse), weighted_squares, Enzyme.Active,
                    Enzyme.Duplicated(fields, dfields), Enzyme.Const(weights))
    return nothing
end

has_no_lookups(text) = !occursin("stablehlo.gather", text) & !occursin("stablehlo.scatter", text)

function tripolar_grid(arch, FT, pivot; size = (12, 14, 3), immersed = false)
    fold_topology = pivot === FPivot ? FaceFolded : CenterFolded
    grid = TripolarGrid(arch, FT; size, halo = (4, 4, 3), z = (-1000, 0), fold_topology, pivot)
    return immersed ? ImmersedBoundaryGrid(grid, GridFittedBottom((λ, φ) -> φ < -60 ? 100 : -600 + 300 * cosd(2λ))) : grid
end

# All halos start with random numbers, so that a node that should not be written shows
function test_fold_values(arch, FT, pivot; kw...)
    options = reactant_compile_options(arch)
    _, vanilla = folded_fields(tripolar_grid(CPU(), FT, pivot; kw...), pivot)
    names, compiled = folded_fields(tripolar_grid(arch, FT, pivot; kw...), pivot)
    start = random_arrays(vanilla, 1)
    set_arrays!(vanilla, start)
    set_arrays!(compiled, start)
    fill_all!(vanilla)
    compiled_fill! = @compile compile_options = options fill_all!(compiled)
    compiled_fill!(compiled)
    for (name, a, b) in zip(names, arrays(compiled), arrays(vanilla))
        equal = isequal(Array(a), b)
        equal || println("different: $name, $FT, $pivot, $(typeof(arch).name.name), $kw")
        @test equal
    end
    return nothing
end

function test_fold_lookups_and_gradient(pivot; kw...)
    options = reactant_compile_options()
    names, fields = folded_fields(tripolar_grid(ReactantState(), Float64, pivot; kw...), pivot)
    dfields = Enzyme.make_zero(fields)
    start, direction = random_arrays(fields, 1), random_arrays(fields, 2)
    weights = map(Reactant.to_rarray, random_arrays(fields, 3))

    @test has_no_lookups(string(@code_hlo compile_options = options fill_all!(fields)))
    @test has_no_lookups(string(@code_hlo compile_options = options weighted_squares_gradient!(fields, dfields, weights)))

    compiled_loss = @compile compile_options = options weighted_squares(fields, weights)
    compiled_gradient! = @compile compile_options = options weighted_squares_gradient!(fields, dfields, weights)
    set_arrays!(fields, start)
    set_arrays!(dfields, map(zero, start))
    compiled_gradient!(fields, dfields, weights)
    gradient = map(Array, arrays(dfields))

    # The loss is quadratic, so that a centered difference has no truncation error. One field is changed at a time.
    function loss_at(n, h)
        set_arrays!(fields, ntuple(m -> m == n ? start[m] .+ h .* direction[m] : start[m], length(start)))
        return Float64(compiled_loss(fields, weights))
    end

    for (n, name) in enumerate(names)
        h = 0.5
        difference = (loss_at(n, h) - loss_at(n, -h)) / 2h
        slope = sum(gradient[n] .* direction[n])
        println("$pivot $((; kw...)) $name: reverse $slope, centered difference $difference, relative difference $(abs(slope / difference - 1))")
        @test slope ≈ difference rtol=1e-10
    end
    return nothing
end

@testset "North fold on one device ($pivot, immersed = $immersed)" for pivot in (UPivot, TPivot, FPivot), immersed in (false, true)
    for FT in (Float32, Float64)
        test_fold_values(ReactantState(), FT, pivot; immersed)
    end
    test_fold_lookups_and_gradient(pivot; immersed)
end

#####
##### The differences that read across the fold themselves
#####

# Widths in units of the radius: in meters, the centered differences below would lose their digits
@inline scaled_transport(i, j, k, grid, V) = @inbounds Δxᶜᶠᶜ(i, j, k, grid) / grid.radius * V[i, j, k]

@kernel function _difference_across_fold!(D, grid, V, c)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        D[1][i, j, k] = δyTᵃᶜᵃ(i, j, k, grid, V)
        D[2][i, j, k] = δyTᵃᶜᵃ(i, j, k, grid, scaled_transport, V)
        D[3][i, j, k] = δyTᵃᶠᵃ(i, j, k, grid, c)
    end
end

function differences_across_fold!(D, grid, V, c)
    Nx, Ny, Nz = size(grid)
    launch!(Oceananigans.architecture(grid), grid, KernelParameters(1:Nx, 1:Ny, 1:Nz), _difference_across_fold!, D, grid, V, c)
    return nothing
end

function squared_differences(D, grid, V, c, weights)
    differences_across_fold!(D, grid, V, c)
    return sum(sum(w .* parent(d) .^ 2) for (w, d) in zip(weights, D))
end

function squared_differences_gradient!(D, dD, grid, V, dV, c, dc, weights)
    Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.Reverse), squared_differences, Enzyme.Active, Enzyme.Duplicated(D, dD), Enzyme.Const(grid),
                    Enzyme.Duplicated(V, dV), Enzyme.Duplicated(c, dc), Enzyme.Const(weights))
    return nothing
end

# The halo beyond the fold holds NaN: the differences do not depend on it, nor do their slopes
function difference_fields(arch, FT, pivot, seed)
    grid = tripolar_grid(arch, FT, pivot)
    D = ntuple(n -> CenterField(grid), 3)
    V, c = Field{Center, Face, Center}(grid), CenterField(grid)
    for (n, field) in enumerate((V, c))
        values = randn(Xoshiro(seed + n), FT, size(parent(field)))
        pivot === FPivot || (values[:, 4+size(grid, 2)+1:end, :] .= NaN)
        copyto!(parent(field), values)
    end
    foreach(d -> fill!(parent(d), 0), D)
    return D, grid, V, c
end

@testset "Differences across the fold ($pivot)" for pivot in (UPivot, TPivot, FPivot)
    options = reactant_compile_options()
    for FT in (Float32, Float64)
        D, grid, V, c = difference_fields(CPU(), FT, pivot, 1)
        differences_across_fold!(D, grid, V, c)
        compiled = difference_fields(ReactantState(), FT, pivot, 1)
        @jit compile_options = options differences_across_fold!(compiled...)
        @test all(d -> all(isfinite, parent(d)), D)
        @test all(map((a, b) -> isapprox(Array(parent(a)), parent(b); rtol = 10eps(FT)), compiled[1], D))
    end

    D, grid, V, c = difference_fields(ReactantState(), Float64, pivot, 1)
    dD, dV, dc = map(Enzyme.make_zero, (D, V, c))
    weights = map(d -> Reactant.to_rarray(randn(Xoshiro(7), size(parent(d)))), D)
    count_lookups(text) = (count("stablehlo.gather", text), count("stablehlo.scatter", text))
    forward = count_lookups(string(@code_hlo compile_options = options differences_across_fold!(D, grid, V, c)))
    reverse = count_lookups(string(@code_hlo compile_options = options squared_differences_gradient!(D, dD, grid, V, dV, c, dc, weights)))
    println("$pivot differences across the fold: gathers and scatters $forward, reverse $reverse")
    @test forward == (0, 0)
    @test reverse == (0, 0)

    @jit compile_options = options squared_differences_gradient!(D, dD, grid, V, dV, c, dc, weights)
    compiled_loss = @compile compile_options = options squared_differences(D, grid, V, c, weights)
    for (field, dfield) in ((V, dV), (c, dc))
        start, slopes = Array(parent(field)), Array(parent(dfield))
        @test all(isfinite, slopes)
        direction = randn(Xoshiro(8), size(start))
        loss_at(h) = (copyto!(parent(field), start .+ h .* direction); Float64(compiled_loss(D, grid, V, c, weights)))
        difference = (loss_at(0.5) - loss_at(-0.5)) / 1
        copyto!(parent(field), start)
        @test sum(slopes .* direction) ≈ difference rtol=1e-10
    end
end

# The arrays after the fill. All halos start with random numbers.
function filled_arrays(arch, pivot; kw...)
    names, fields = folded_fields(tripolar_grid(arch, Float64, pivot; kw...), pivot)
    set_arrays!(fields, random_arrays(folded_fields(tripolar_grid(CPU(), Float64, pivot; kw...), pivot)[2], 1))
    compiled_fill! = @compile compile_options = reactant_compile_options(arch) fill_all!(fields)
    compiled_fill!(fields)
    return names, map(Array, arrays(fields))
end

# The levels of the interior: the fold of a sharded grid also writes the halos below and above
interior_levels(a, Hz) = size(a, 3) > 2Hz ? a[:, :, Hz+1:end-Hz] : a

@testset "A sharded grid keeps its own fold" begin
    # The tiles of the first grid hold all donors of the fold. Those of the second do not, and the kernels fill the fold.
    cases = ((Partition(2, 2), (12, 14, 3)), (Partition(1, 4), (12, 12, 3)))
    sharded(partition, size) = filled_arrays(Distributed(ReactantState(); partition), UPivot; size)
    before = map(case -> sharded(case...), cases)

    for ((partition, size), (names, filled)) in zip(cases, before)
        vanilla = folded_fields(tripolar_grid(CPU(), Float64, UPivot; size), UPivot)[2]
        set_arrays!(vanilla, random_arrays(vanilla, 1))
        fill_all!(vanilla)
        for (name, a, b) in zip(names, filled, arrays(vanilla))
            isequal(a, b) || println("$partition, $name: levels that differ from the CPU ", findall(k -> !isequal(a[:, :, k], b[:, :, k]), axes(a, 3)))
            @test isequal(interior_levels(a, 3), interior_levels(b, 3))
        end
    end

    # The fold with slices throws an error: one device reaches it, a sharded grid does not
    FoldSlices = OceananigansReactantExt.FoldSlices
    @eval FoldSlices fill_fold!(c, bc, loc, grid, ks) = error("the fold of one device")
    @test_throws "the fold of one device" filled_arrays(ReactantState(), UPivot)
    @test all(map((case, (_, filled)) -> isequal(sharded(case...)[2], filled), cases, before))

    # Without the method of the fold with slices, a sharded grid gives the same numbers
    added = filter(m -> m.module === FoldSlices, collect(methods(Oceananigans.BoundaryConditions.fill_halo_event!)))
    @test length(added) == 1
    foreach(Base.delete_method, added)
    @test all(map((case, (_, filled)) -> isequal(sharded(case...)[2], filled), cases, before))
end
