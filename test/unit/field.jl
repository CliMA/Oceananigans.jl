include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Statistics

using Oceananigans.Fields: CenterField, ReducedField, has_velocities
using Oceananigans.Fields: VelocityFields, TracerFields, horizontal_view, interpolate, interpolate!
using Oceananigans.Fields: reduced_location
using Oceananigans.Fields: FractionalIndices, interpolator, instantiate
using Oceananigans.Fields: convert_to_0_360, convert_to_λ₀_λ₀_plus360
using Oceananigans.Fields: ZeroField, OneField, ConstantField, prognostic_state, restore_prognostic_state!
using Oceananigans.Fields: dot!
using Oceananigans.BoundaryConditions: getbc
using Oceananigans.Grids: ξnode, ηnode, rnode
using Oceananigans.Grids: total_length
using Oceananigans.Grids: λnode
using Oceananigans.Grids: RectilinearGrid
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid, GridFittedBottom
using Oceananigans.ImmersedBoundaries: mask_immersed_field!, mask_immersed_field_xy!

using Random
using GPUArraysCore: @allowscalar

using Oceananigans.ImmersedBoundaries: immersed_peripheral_node, inactive_node

# Reference for `dot` and `norm`: an explicit sum over the points of the field's window that are
# neither in the immersed periphery nor inactive (on immersed grids) and satisfy `condition`
window_range(::Colon, n) = 1:n
window_range(r, n) = r

wet_node(i, j, k, grid, ℓ) = true
wet_node(i, j, k, grid::ImmersedBoundaryGrid, ℓ) =
    !(immersed_peripheral_node(i, j, k, grid, ℓ...) | inactive_node(i, j, k, grid, ℓ...))

function reference_dot(a, b, condition = (i, j, k, A, B) -> true)
    grid = on_architecture(CPU(), a.grid)
    ℓ = instantiated_location(a)
    A, B = on_architecture(CPU(), a), on_architecture(CPU(), b)
    ranges = map(window_range, indices(a), size(a))
    Σ = zero(promote_type(eltype(a), eltype(b)))
    for k in ranges[3], j in ranges[2], i in ranges[1]
        if wet_node(i, j, k, grid, ℓ) && condition(i, j, k, A, B)
            Σ += A[i, j, k] * B[i, j, k]
        end
    end
    return Σ
end

"""
    correct_field_size(grid, FieldType, Tx, Ty, Tz)

Test that the field initialized by the FieldType constructor on `grid`
has size `(Tx, Ty, Tz)`.
"""
correct_field_size(grid, loc, Tx, Ty, Tz) = size(parent(Field(instantiate(loc), grid))) == (Tx, Ty, Tz)

function run_similar_field_tests(f)
    g = similar(f)
    @test typeof(f) == typeof(g)
    @test f.grid == g.grid
    @test location(f) === location(g)
    @test !(f.data === g.data)
    return nothing
end

"""
     correct_field_value_was_set(N, L, ftf, val)

Test that the field initialized by the field type function `ftf` on the grid g
can be correctly filled with the value `val` using the `set!(f::AbstractField, v)`
function.
"""
function correct_field_value_was_set(grid, FieldType, val::Number)
    arch = architecture(grid)
    f = FieldType(grid)
    set!(f, val)
    return all(interior(f) .≈ val * on_architecture(arch, ones(size(f))))
end

function run_field_reduction_tests(grid)
    u = XFaceField(grid)
    v = YFaceField(grid)
    w = ZFaceField(grid)
    c = CenterField(grid)
    η = Field{Center, Center, Nothing}(grid)

    f(x, y, z) = 1 + exp(x) * sin(y) * tanh(z)

    ϕs = [u, v, w, c]
    [set!(ϕ, f) for ϕ in ϕs]

    z_top = znodes(grid, Face())[end]
    set!(η, (x, y) -> f(x, y, z_top))
    push!(ϕs, η)
    ϕs = Tuple(ϕs)

    u_vals = f.(nodes(u, reshape=true)...)
    v_vals = f.(nodes(v, reshape=true)...)
    w_vals = f.(nodes(w, reshape=true)...)
    c_vals = f.(nodes(c, reshape=true)...)
    η_vals = f.(nodes(η, reshape=true)...)

    # Convert to CuArray if needed.
    arch = architecture(grid)
    u_vals = on_architecture(arch, u_vals)
    v_vals = on_architecture(arch, v_vals)
    w_vals = on_architecture(arch, w_vals)
    c_vals = on_architecture(arch, c_vals)
    η_vals = on_architecture(arch, η_vals)

    ϕs_vals = (u_vals, v_vals, w_vals, c_vals, η_vals)

    dims_to_test = (1, 2, 3, (1, 2), (1, 3), (2, 3), (1, 2, 3))

    for (ϕ, ϕ_vals) in zip(ϕs, ϕs_vals)
        ε = eps(eltype(grid)) * 10 * maximum(maximum.(ϕs_vals))
        @info "      Testing field reductions with tolerance $ε..."

        @test @allowscalar all(isapprox.(ϕ, ϕ_vals, atol=ε)) # if this isn't true, reduction tests can't pass

        # Important to make sure no scalar operations occur on GPU!
        GPUArraysCore.allowscalar(false)

        @test minimum(ϕ) ≈ minimum(ϕ_vals) atol=ε
        @test maximum(ϕ) ≈ maximum(ϕ_vals) atol=ε
        @test mean(ϕ) ≈ mean(ϕ_vals) atol=2ε
        @test minimum(∛, ϕ) ≈ minimum(∛, ϕ_vals) atol=ε
        @test maximum(abs, ϕ) ≈ maximum(abs, ϕ_vals) atol=ε
        @test mean(abs2, ϕ) ≈ mean(abs2, ϕ) atol=ε

        @test extrema(ϕ) == (minimum(ϕ), maximum(ϕ))
        @test extrema(∛, ϕ) == (minimum(∛, ϕ), maximum(∛, ϕ))

        # Index reductions locate extrema within `interior(ϕ)`, consistently with `nodes(ϕ)`,
        # and must be blind to the halo regions, poisoned here on a copy
        ψ = similar(ϕ)
        parent(ψ) .= convert(eltype(ψ), 1e6)
        interior(ψ) .= interior(ϕ)
        interior_values = Array(interior(ψ))
        @test argmax(ψ) == argmax(interior_values)
        @test findmax(ψ) == findmax(interior_values)

        parent(ψ) .= convert(eltype(ψ), -1e6)
        interior(ψ) .= interior(ϕ)
        @test argmin(ψ) == argmin(interior_values)
        @test findmin(ψ) == findmin(interior_values)

        # Windowed fields return indices in their own axes, preserving w[argmax(w)] == maximum(w)
        if size(ϕ, 3) > 1
            w = view(ϕ, :, :, 2:size(ϕ, 3))
            windowed_values = Array(interior(w))
            value, index = findmax(w)
            positional = argmax(windowed_values)
            @test value == maximum(windowed_values)
            @test index == CartesianIndex(Tuple(positional) .+ first.(axes(w)) .- 1)

            # Reductions of operations on windowed fields cover only the window
            @test sum(2 * w) ≈ 2 * sum(windowed_values)
            @test dot(w, w) ≈ sum(abs2, windowed_values)
        end

        for dims in dims_to_test
            @test all(isapprox(minimum(ϕ, dims=dims), minimum(ϕ_vals, dims=dims), atol=4ε))
            @test all(isapprox(maximum(ϕ, dims=dims), maximum(ϕ_vals, dims=dims), atol=4ε))
            @test all(isapprox(mean(ϕ, dims=dims), mean(ϕ_vals, dims=dims), atol=4ε))

            @test all(isapprox(minimum(sin, ϕ, dims=dims), minimum(sin, ϕ_vals, dims=dims), atol=4ε))
            @test all(isapprox(maximum(cos, ϕ, dims=dims), maximum(cos, ϕ_vals, dims=dims), atol=4ε))
            @test all(isapprox(mean(cosh, ϕ, dims=dims), mean(cosh, ϕ_vals, dims=dims), atol=5ε))
        end
    end

    return nothing
end

# Choose a trilinear function so trilinear interpolation can return values that
# are exactly correct.
@inline func(x, y, z) = convert(typeof(x), exp(-1) + 3x - y/7 + z + 2x*y - 3x*z + 4y*z - 5x*y*z)

function run_field_interpolation_tests(grid)
    arch = architecture(grid)
    velocities = VelocityFields(grid)
    tracers = TracerFields((:c,), grid)

    (u, v, w), c = velocities, tracers.c

    # Maximum expected rounding error is the unit in last place of the maximum value
    # of func over the domain of the grid.

    # TODO: remove this allowscalar when `nodes` returns broadcastable object on GPU
    xf, yf, zf = nodes(grid, (Face(), Face(), Face()), reshape=true)
    f_max = @allowscalar maximum(func.(xf, yf, zf))
    ε_max = eps(f_max)
    tolerance = 10 * ε_max

    set!(u, func)
    set!(v, func)
    set!(w, func)
    set!(c, func)

    # Check that interpolating to the field's own grid points returns
    # the same value as the field itself.
    for f in (u, v, w, c)
        loc = Tuple(L() for L in location(f))

        result = true
        @allowscalar begin
            for k in size(f, 3), j in size(f, 2), i in size(f, 1)
                x, y, z = Oceananigans.node(i, j, k, f)
                ℑf = interpolate((x, y, z), f, loc, f.grid)
                true_value = interior(f, i, j, k)[]

                # If at last one of the points is not approximately equal to the true value, set result to false and break
                if !isapprox(ℑf, true_value, atol=tolerance)
                    result = false
                    break
                end
            end
        end
        @test result
    end

    # Check that interpolating between grid points works as expected.

    xs = Array(reshape([0.3, 0.55, 0.73], (3, 1, 1)))
    ys = Array(reshape([-π/6, 0, 1+1e-7], (1, 3, 1)))
    zs = Array(reshape([-1.3, 1.23, 2.1], (1, 1, 3)))

    X = [(xs[i], ys[j], zs[k]) for i=1:3, j=1:3, k=1:3]
    X = on_architecture(arch, X)

    xs = on_architecture(arch, xs)
    ys = on_architecture(arch, ys)
    zs = on_architecture(arch, zs)

    @allowscalar begin
        for f in (u, v, w, c)
            loc = Tuple(L() for L in location(f))
            result = true
            for k in size(f, 3), j in size(f, 2), i in size(f, 1)
                xi, yi, zi = Oceananigans.node(i, j, k, f)
                ℑf = interpolate((xi, yi, zi), f, loc, f.grid)
                true_value = func(xi, yi, zi)

                # If at last one of the points is not approximately equal to the true value, set result to false and break
                if !isapprox(ℑf, true_value, atol=tolerance)
                    result = false
                    break
                end
            end
            @test result

            # for the next test we first call fill_halo_regions! on the
            # original field `f`
            # note, that interpolate! will call fill_halo_regions! on
            # the interpolated field after the interpolation
            fill_halo_regions!(f)

            f_copy = deepcopy(f)
            fill!(f_copy, 0)
            interpolate!(f_copy, f)

            @test all(interior(f_copy) .≈ interior(f))
        end
    end

    # Check interpolation on Windowed fields
    wf = ZFaceField(grid; indices=(:, :, grid.Nz+1))
    If = Field{Center, Center, Nothing}(grid)
    set!(If, (x, y)-> x * y)
    interpolate!(wf, If)

    @allowscalar begin
        @test all(interior(wf) .≈ interior(If))
    end

    return nothing
end

function run_longitude_interpolation_tests(arch)
    @info "    Testing the convert functions"
    for n in 1:30
        @test convert_to_0_360(- 10.e0^(-n)) > 359
        @test convert_to_0_360(- 10.f0^(-n)) > 359
        @test convert_to_0_360(10.e0^(-n))   < 1
        @test convert_to_0_360(10.f0^(-n))   < 1
    end

    # Generating a random longitude left bound between -1000 and 1000
    λs₀ = rand(1000) .* 2000 .- 1000

    # Generating a random interpolation longitude
    λsᵢ = rand(1000) .* 2000 .- 1000

    @test all(λ₀ ≤ convert_to_λ₀_λ₀_plus360(λᵢ, λ₀) ≤ λ₀ + 360 for λ₀ in λs₀, λᵢ in λsᵢ)

    # interpolation between fields on latitudelongitude grids with different longitudes
    grid1 = LatitudeLongitudeGrid(size=(10, 1, 1), longitude=(    0,       360), latitude=(-90, 90), z=(0, 1))
    grid2 = LatitudeLongitudeGrid(size=(10, 1, 1), longitude=( -180,       180), latitude=(-90, 90), z=(0, 1))
    grid3 = LatitudeLongitudeGrid(size=(10, 1, 1), longitude=(-1080, -1080+360), latitude=(-90, 90), z=(0, 1))
    grid4 = LatitudeLongitudeGrid(size=(10, 1, 1), longitude=(  180,       540), latitude=(-90, 90), z=(0, 1))

    f1 = CenterField(grid1)
    f2 = CenterField(grid2)
    f3 = CenterField(grid3)
    f4 = CenterField(grid4)

    set!(f1, (λ, y, z) -> λ)
    fill_halo_regions!(f1)
    interpolate!(f2, f1)
    interpolate!(f3, f1)
    interpolate!(f4, f1)

    @test all(interior(f2) .≈ map(convert_to_0_360, λnodes(grid2, Center())))
    @test all(interior(f3) .≈ map(convert_to_0_360, λnodes(grid3, Center())))
    @test all(interior(f4) .≈ map(convert_to_0_360, λnodes(grid4, Center())))

    # now interpolate back
    fill_halo_regions!(f2)
    fill_halo_regions!(f3)
    fill_halo_regions!(f4)

    interpolate!(f1, f2)
    @test all(interior(f1) .≈ λnodes(grid1, Center()))

    interpolate!(f1, f3)
    @test all(interior(f1) .≈ λnodes(grid1, Center()))

    interpolate!(f1, f4)
    @test all(interior(f1) .≈ λnodes(grid1, Center()))

    # Interpolating at a cell center must return that cell's value however fine the grid is.
    # On a grid whose coordinates are large compared with its spacing, recovering the spacing
    # by differencing two adjacent nodes costs most of its significant digits in Float32, and
    # the error is then multiplied by the cell index.
    for FT in (Float32, Float64)
        fine_λ_grid = LatitudeLongitudeGrid(arch, FT; size = (21600, 1, 1),
                                            longitude = (-180, 180), latitude = (-1, 1), z = (0, 1))
        fine_φ_grid = LatitudeLongitudeGrid(arch, FT; size = (1, 10800, 1),
                                            longitude = (-1, 1), latitude = (-90, 90), z = (0, 1))

        Δλ = 360 / size(fine_λ_grid, 1)
        Δφ = 180 / size(fine_φ_grid, 2)

        # Both locations: a regular grid has one spacing, so the index must be right at either.
        for ℓ in (Center, Face)
            λ_field = Field{ℓ, Center, Center}(fine_λ_grid)
            φ_field = Field{Center, ℓ, Center}(fine_φ_grid)
            set!(λ_field, (λ, φ, z) -> λ)
            set!(φ_field, (λ, φ, z) -> φ)

            @allowscalar begin
                for i in (1, 5001, 11280, size(fine_λ_grid, 1))
                    λi = λnodes(fine_λ_grid, ℓ())[i]
                    ℑλ = interpolate((λi, 0, 0.5), λ_field, (ℓ(), Center(), Center()), fine_λ_grid)
                    @test abs(ℑλ - λi) < Δλ / 10
                end

                for j in (1, 2501, 8130, size(fine_φ_grid, 2))
                    φj = φnodes(fine_φ_grid, ℓ())[j]
                    ℑφ = interpolate((0, φj, 0.5), φ_field, (Center(), ℓ(), Center()), fine_φ_grid)
                    @test abs(ℑφ - φj) < Δφ / 10
                end
            end
        end
    end

    return nothing
end

function nodes_of_field_views_are_consistent(grid)
    # Test with different field types
    test_fields = [CenterField(grid), XFaceField(grid), YFaceField(grid), ZFaceField(grid)]

    for field in test_fields
        loc = instantiated_location(field)

        # Test various view patterns
        test_indices = [
            (2:6, :, :),           # x slice
            (:, 2:4, :),           # y slice
            (:, :, 2:3),           # z slice
            (3:5, 2:4, :),         # xy slice
            (2:6, :, 2:3),         # xz slice
            (:, 2:4, 2:3),         # yz slice
            (3:5, 2:4, 2:3),       # xyz slice
        ]

        for test_idx in test_indices
            # Create field view with these indices
            field_view = view(field, test_idx...)

            # Get nodes from the view
            view_nodes = nodes(field_view)

            # Get nodes from the original field with the same indices
            # This is what should be equivalent to the view_nodes
            full_nodes = nodes(field.grid, loc...; indices=test_idx)

            # Test that they are equal
            @test view_nodes == full_nodes

            # Also test that the view's indices match what we expect
            @test indices(field_view) == test_idx

            # Test that view nodes have sizes consistent with the view indices
            for (i, coord_nodes) in enumerate(view_nodes)
                if coord_nodes !== nothing && full_nodes[i] !== nothing
                    @test coord_nodes == full_nodes[i]
                end
            end
        end
    end

    return nothing
end


#####
#####
#####

@testset "Fields" begin
    @info "Testing Fields..."

    @testset "StaticStridesOffsetArray constructor" begin
        underlying_data = reshape(collect(1.0:12.0), 4, 3)
        array = StaticStridesOffsetArray(underlying_data, Int32(-1), -2)
        @test parent(array) === underlying_data
        @test OffsetArrays.offsets(array) === (-1, -2)
        @test_throws OverflowError StaticStridesOffsetArray(underlying_data, typemax(Int), 0)

        wrapped_array = StaticStridesOffsetArray(array, 1, 1)
        @test parent(wrapped_array) === underlying_data
        @test OffsetArrays.offsets(wrapped_array) === (0, -1)

        # slicing along one dimension returns an OffsetArray that retains the offsets of the others
        array_slice = array[1:2, :]
        @test array_slice isa OffsetArray
        sliced_array = StaticStridesOffsetArray(array_slice, 3, 0)
        @test parent(sliced_array) isa Array
        @test OffsetArrays.offsets(sliced_array) === (3, -2)
        @test sliced_array[4, -1] == array_slice[1, -1] == underlying_data[2, 1]
        @test_throws OverflowError StaticStridesOffsetArray(array_slice, typemax(Int), 0)
    end

    @testset "StaticStridesOffsetArray indexing" begin
        underlying_data = reshape(collect(1.0:60.0), 3, 4, 5)
        array = StaticStridesOffsetArray(copy(underlying_data), -1, 2, 0)
        @test all(array[i, j, k] == underlying_data[i + 1, j - 2, k] for i in 0:2, j in 3:6, k in 1:5)

        array[2, 6, 5] = -1
        @test parent(array)[3, 4, 5] == -1

        @test_throws BoundsError(array, (3, 3, 1)) array[3, 3, 1]
        @test_throws BoundsError(array, (0, 2, 1)) array[0, 2, 1] = 0
    end

    @testset "Field initialization" begin
        @info "  Testing Field initialization..."

        N = (4, 6, 8)
        L = (2π, 3π, 5π)
        H = (1, 1, 1)

        for arch in archs, FT in float_types
            grid = RectilinearGrid(arch, FT, size=N, extent=L, halo=H, topology=(Periodic, Periodic, Periodic))
            @test correct_field_size(grid, (Center, Center, Center), N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 2 * H[3])
            @test correct_field_size(grid, (Face,   Center, Center), N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 2 * H[3])
            @test correct_field_size(grid, (Center, Face,   Center), N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 2 * H[3])
            @test correct_field_size(grid, (Center, Center, Face),   N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 2 * H[3])

            grid = RectilinearGrid(arch, FT, size=N, extent=L, halo=H, topology=(Periodic, Periodic, Bounded))
            @test correct_field_size(grid, (Center, Center, Center), N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 2 * H[3])
            @test correct_field_size(grid, (Face, Center, Center),   N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 2 * H[3])
            @test correct_field_size(grid, (Center, Face, Center),   N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 2 * H[3])
            @test correct_field_size(grid, (Center, Center, Face),   N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 2 * H[3] + 1)

            grid = RectilinearGrid(arch, FT, size=N, extent=L, halo=H, topology=(Periodic, Bounded, Bounded))
            @test correct_field_size(grid, (Center, Center, Center), N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 2 * H[3])
            @test correct_field_size(grid, (Face, Center, Center),   N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 2 * H[3])
            @test correct_field_size(grid, (Center, Face, Center),   N[1] + 2 * H[1], N[2] + 1 + 2 * H[2], N[3] + 2 * H[3])
            @test correct_field_size(grid, (Center, Center, Face),   N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 1 + 2 * H[3])

            grid = RectilinearGrid(arch, FT, size=N, extent=L, halo=H, topology=(Bounded, Bounded, Bounded))
            @test correct_field_size(grid, (Center, Center, Center), N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 2 * H[3])
            @test correct_field_size(grid, (Face, Center, Center),   N[1] + 1 + 2 * H[1], N[2] + 2 * H[2], N[3] + 2 * H[3])
            @test correct_field_size(grid, (Center, Face, Center),   N[1] + 2 * H[1], N[2] + 1 + 2 * H[2], N[3] + 2 * H[3])
            @test correct_field_size(grid, (Center, Center, Face),   N[1] + 2 * H[1], N[2] + 2 * H[2], N[3] + 1 + 2 * H[3])

            # Reduced fields
            @test correct_field_size(grid, (Nothing, Center,  Center),  1,               N[2] + 2 * H[2],     N[3] + 2 * H[3])
            @test correct_field_size(grid, (Nothing, Center,  Center),  1,               N[2] + 2 * H[2],     N[3] + 2 * H[3])
            @test correct_field_size(grid, (Nothing, Face,    Center),  1,               N[2] + 2 * H[2] + 1, N[3] + 2 * H[3])
            @test correct_field_size(grid, (Nothing, Face,    Face),    1,               N[2] + 2 * H[2] + 1, N[3] + 2 * H[3] + 1)
            @test correct_field_size(grid, (Center,  Nothing, Center),  N[1] + 2 * H[1], 1,                   N[3] + 2 * H[3])
            @test correct_field_size(grid, (Center,  Nothing, Center),  N[1] + 2 * H[1], 1,                   N[3] + 2 * H[3])
            @test correct_field_size(grid, (Center,  Center,  Nothing), N[1] + 2 * H[1], N[2] + 2 * H[2],     1)
            @test correct_field_size(grid, (Nothing, Nothing, Center),  1,               1,                   N[3] + 2 * H[3])
            @test correct_field_size(grid, (Center,  Nothing, Nothing), N[1] + 2 * H[1], 1,                   1)
            @test correct_field_size(grid, (Nothing, Nothing, Nothing), 1,               1,                   1)

            # "View" fields
            for f in [CenterField(grid), XFaceField(grid), YFaceField(grid), ZFaceField(grid)]

                test_indices = [(:, :, :), (1:2, 3:4, 5:6), (1, 1:6, :)]
                test_field_sizes  = [size(f), (2, 2, 2), (1, 6, size(f, 3))]
                test_parent_sizes = [size(parent(f)), (2, 2, 2), (1, 6, size(parent(f), 3))]

                for (t, indices) in enumerate(test_indices)
                    field_sz = test_field_sizes[t]
                    parent_sz = test_parent_sizes[t]
                    f_view = view(f, indices...)
                    f_sliced = Field(f; indices)
                    @test size(f_view) == field_sz
                    @test size(parent(f_view)) == parent_sz
                end
            end

            grid = RectilinearGrid(arch, FT, size=N, extent=L, halo=H, topology=(Periodic, Periodic, Periodic))
            for side in (:east, :west, :north, :south, :top, :bottom)
                for wrong_bc in (ValueBoundaryCondition(0),
                                 FluxBoundaryCondition(0),
                                 GradientBoundaryCondition(0))

                    wrong_kw = Dict(side => wrong_bc)
                    wrong_bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center()); wrong_kw...)
                    @test_throws ArgumentError CenterField(grid, boundary_conditions=wrong_bcs)
                end
            end

            grid = RectilinearGrid(arch, FT, size=N[2:3], extent=L[2:3], halo=H[2:3], topology=(Flat, Periodic, Periodic))
            for side in (:east, :west)
                for wrong_bc in (ValueBoundaryCondition(0),
                                 FluxBoundaryCondition(0),
                                 GradientBoundaryCondition(0))

                    wrong_kw = Dict(side => wrong_bc)
                    wrong_bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center()); wrong_kw...)
                    @test_throws ArgumentError CenterField(grid, boundary_conditions=wrong_bcs)
                end
            end

            grid = RectilinearGrid(arch, FT, size=N, extent=L, halo=H, topology=(Periodic, Bounded, Bounded))
            for side in (:east, :west, :north, :south)
                for wrong_bc in (ValueBoundaryCondition(0),
                                 FluxBoundaryCondition(0),
                                 GradientBoundaryCondition(0))

                    wrong_kw = Dict(side => wrong_bc)
                    wrong_bcs = FieldBoundaryConditions(grid, (Center(), Face(), Face()); wrong_kw...)

                    @test_throws ArgumentError Field{Center, Face, Face}(grid, boundary_conditions=wrong_bcs)
                end
            end

            if arch isa GPU
                wrong_bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center()),
                                                    top=FluxBoundaryCondition(zeros(FT, N[1], N[2])))
                @test_throws ArgumentError CenterField(grid, boundary_conditions=wrong_bcs)
            end
        end
    end

    @testset "Setting fields" begin
        @info "  Testing field setting..."

        FieldTypes = (CenterField, XFaceField, YFaceField, ZFaceField)

        N = (4, 6, 8)
        L = (2π, 3π, 5π)
        H = (1, 1, 1)

        int_vals = Any[0, Int8(-1), Int16(2), Int32(-3), Int64(4)]
        uint_vals = Any[6, UInt8(7), UInt16(8), UInt32(9), UInt64(10)]
        float_vals = Any[0.0, -0.0, 6e-34, 1.0f10]
        rational_vals = Any[1//11, -23//7]
        other_vals = Any[π]
        vals = vcat(int_vals, uint_vals, float_vals, rational_vals, other_vals)

        for arch in archs, FT in float_types
            ArrayType = array_type(arch)
            grid = RectilinearGrid(arch, FT, size=N, extent=L, topology=(Periodic, Periodic, Bounded))

            for FieldType in FieldTypes, val in vals
                @test correct_field_value_was_set(grid, FieldType, val)
            end

            for loc in ((Center, Center, Center),
                        (Face, Center, Center),
                        (Center, Face, Center),
                        (Center, Center, Face),
                        (Nothing, Center, Center),
                        (Center, Nothing, Center),
                        (Center, Center, Nothing),
                        (Nothing, Nothing, Center),
                        (Nothing, Nothing, Nothing))

                field = Field(instantiate(loc), grid)
                sz = size(field)
                A = rand(FT, sz...)
                set!(field, A)
                @test @allowscalar field.data[1, 1, 1] == A[1, 1, 1]
            end

            Nx = 8
            topo = (Bounded, Bounded, Bounded)
            grid = RectilinearGrid(arch, FT, topology=topo, size=(Nx, Nx, Nx), x=(-1, 1), y=(0, 2π), z=(-1, 1))

            @info "  Testing field construction with `field` function..."

            array_data = ones(FT, Nx, Nx, Nx)
            f = field((Center, Center, Center), array_data, grid)
            @test @allowscalar all(isone, interior(f))

            # With an OffsetArray or a Field, we point to the same data
            offset_data = Oceananigans.Grids.new_data(FT, grid, (Center(), Center(), Center()))
            fill!(offset_data, 1)
            f = field((Center, Center, Center), offset_data, grid)
            @test @allowscalar all(isone, f.data)
            @test f.data === offset_data

            field_data = CenterField(grid)
            set!(field_data, 1)
            f = field((Center, Center, Center), field_data, grid)
            @test @allowscalar all(isone, interior(f))
            @test f === field_data

            number_data = FT(1)
            f = field((Center, Center, Center), number_data, grid)
            @test f.constant == 1

            function_data = (x, y, z) -> 1
            f = field((Center, Center, Center), function_data, grid)
            @test @allowscalar all(isone, interior(f))

            @info "  Testing Field constructors..."

            u = XFaceField(grid)
            v = YFaceField(grid)
            w = ZFaceField(grid)
            c = CenterField(grid)

            f(x, y, z) = exp(x) * sin(y) * tanh(z)

            ϕs = (u, v, w, c)
            [set!(ϕ, f) for ϕ in ϕs]

            xu, yu, zu = nodes(u)
            xv, yv, zv = nodes(v)
            xw, yw, zw = nodes(w)
            xc, yc, zc = nodes(c)

            @test @allowscalar u[1, 2, 3] ≈ f(xu[1], yu[2], zu[3])
            @test @allowscalar v[1, 2, 3] ≈ f(xv[1], yv[2], zv[3])
            @test @allowscalar w[1, 2, 3] ≈ f(xw[1], yw[2], zw[3])
            @test @allowscalar c[1, 2, 3] ≈ f(xc[1], yc[2], zc[3])

            # Test for Field-to-Field setting on same architecture, and cross architecture.
            # The behavior depends on halo size: if the halos of two fields are the same, we can
            # (easily) copy halo data over.
            # Otherwise, we take the easy way out (for now) and only copy interior data.
            big_halo = (3, 3, 3)
            small_halo = (1, 1, 1)
            domain = (; x=(0, 1), y=(0, 1), z=(0, 1))
            sz = (3, 3, 3)

            grid = RectilinearGrid(arch, FT; halo=big_halo, size=sz, domain...)
            a = CenterField(grid)
            b = CenterField(grid)
            parent(a) .= 1
            set!(b, a)
            @test parent(b) == parent(a)

            grid_with_smaller_halo = RectilinearGrid(arch, FT; halo=small_halo, size=sz, domain...)
            c = CenterField(grid_with_smaller_halo)
            set!(c, a)
            @test interior(c) == interior(a)

            # Cross-architecture setting should have similar behavior
            if arch isa GPU
                cpu_grid = RectilinearGrid(CPU(), FT; halo=big_halo, size=sz, domain...)
                d = CenterField(cpu_grid)
                set!(d, a)
                @test parent(d) == Array(parent(a))
                @test d == a
                @test a == d

                cpu_grid_with_smaller_halo = RectilinearGrid(CPU(), FT; halo=small_halo, size=sz, domain...)
                e = CenterField(cpu_grid_with_smaller_halo)
                set!(e, a)
                @test e == a
                @test a == e
                @test Array(interior(e)) == Array(interior((a)))
            end

            # set!(::Field, ::Field) should auto-interpolate when sizes or locations differ.
            @info "  Testing field-to-field set! with differing sizes/locations..."

            interp_domain = (; x=(0, 1), y=(0, 1), z=(0, 1))
            f_linear = (x, y, z) -> x + 2y + 3z

            # Different sizes, same location, same arch
            coarse_grid = RectilinearGrid(arch, FT; size=(4, 4, 4), interp_domain...)
            fine_grid   = RectilinearGrid(arch, FT; size=(8, 8, 8), interp_domain...)

            coarse = CenterField(coarse_grid)
            set!(coarse, f_linear)
            fill_halo_regions!(coarse)

            fine = CenterField(fine_grid)
            set!(fine, coarse) # auto-interpolate

            expected_fine = CenterField(fine_grid)
            interpolate!(expected_fine, coarse)
            @test Array(interior(fine)) == Array(interior(expected_fine))

            # Same size, different location: route through interpolation rather than copying values
            # across staggered locations.
            same_size_grid = RectilinearGrid(arch, FT; size=(4, 4, 4),
                                             topology=(Periodic, Periodic, Bounded),
                                             interp_domain...)
            cf = CenterField(same_size_grid)
            set!(cf, f_linear)
            fill_halo_regions!(cf)

            xf = XFaceField(same_size_grid)
            set!(xf, cf)

            expected_xf = XFaceField(same_size_grid)
            interpolate!(expected_xf, cf)
            @test Array(interior(xf)) == Array(interior(expected_xf))

            # Cross-architecture interpolation: set! should migrate v to u's arch
            if arch isa GPU
                cpu_coarse_grid = RectilinearGrid(CPU(), FT; size=(4, 4, 4), interp_domain...)
                cpu_coarse = CenterField(cpu_coarse_grid)
                set!(cpu_coarse, f_linear)
                fill_halo_regions!(cpu_coarse)

                gpu_fine_grid = RectilinearGrid(arch, FT; size=(8, 8, 8), interp_domain...)
                gpu_fine = CenterField(gpu_fine_grid)
                set!(gpu_fine, cpu_coarse) # CPU source, GPU target, differing sizes

                gpu_coarse = CenterField(coarse_grid)
                set!(gpu_coarse, cpu_coarse)
                expected_gpu_fine = CenterField(gpu_fine_grid)
                interpolate!(expected_gpu_fine, gpu_coarse)
                @test Array(interior(gpu_fine)) == Array(interior(expected_gpu_fine))
            end

            # set!(::Field, ::ReducedField): the reduced direction should be
            # broadcast across the destination's full extent.
            reduced_grid = RectilinearGrid(arch, FT; size=(4, 4, 4), interp_domain...)
            f_xy = (x, y) -> x + 2y

            reduced_xy = Field{Center, Center, Nothing}(reduced_grid)
            set!(reduced_xy, f_xy)
            fill_halo_regions!(reduced_xy)

            full = CenterField(reduced_grid)
            set!(full, reduced_xy)

            # Every z-plane in `full` should match the reduced xy data.
            full_cpu = Array(interior(full))
            for k in 1:size(full, 3)
                @test full_cpu[:, :, k] == full_cpu[:, :, 1]
            end
            # And that plane should match `reduced_xy` itself.
            @test full_cpu[:, :, 1] == Array(interior(reduced_xy))[:, :, 1]

            # Same idea for a z-column reduced field on the other axis.
            reduced_z = Field{Nothing, Nothing, Center}(reduced_grid)
            set!(reduced_z, z -> 3z)
            fill_halo_regions!(reduced_z)

            full_from_z = CenterField(reduced_grid)
            set!(full_from_z, reduced_z)
            full_from_z_cpu = Array(interior(full_from_z))
            for i in 1:size(full_from_z, 1), j in 1:size(full_from_z, 2)
                @test full_from_z_cpu[i, j, :] == full_from_z_cpu[1, 1, :]
            end
            @test full_from_z_cpu[1, 1, :] == Array(interior(reduced_z))[1, 1, :]

            # set!(::Field, ::Field) when the source grid covers a strict
            # subset of the destination's domain. Inside the overlap the
            # destination should match interpolate!; outside, interpolate!
            # currently writes whatever is in the source's halo memory
            # (see https://github.com/CliMA/Oceananigans.jl/pull/5586 discussion).
            # Once that is fixed to leave outside-source-domain values
            # untouched, the @test_broken below should pass and we will
            # promote it to @test.
            big_grid = RectilinearGrid(arch, FT; size=(8, 8, 8),
                                       x=(0, 1), y=(0, 1), z=(0, 1))
            sub_grid = RectilinearGrid(arch, FT; size=(4, 4, 4),
                                       x=(FT(0.25), FT(0.75)),
                                       y=(FT(0.25), FT(0.75)),
                                       z=(FT(0.25), FT(0.75)))

            sub_field = CenterField(sub_grid)
            set!(sub_field, f_linear)
            fill_halo_regions!(sub_field)

            big_field = CenterField(big_grid)
            sentinel = FT(-9999)
            fill!(parent(big_field), sentinel)
            set!(big_field, sub_field)

            # Inside the overlap (z in (0.25, 0.75) i.e. k in 3:6 and similarly
            # for x and y): destination values should reflect the source.
            big_cpu = Array(interior(big_field))

            # Sanity check: the value at the center of the overlap should match
            # the linear function within interpolation tolerance.
            xs, ys, zs = nodes(big_field)
            mid_i, mid_j, mid_k = 5, 5, 5  # near domain center
            expected_mid = f_linear(xs[mid_i], ys[mid_j], zs[mid_k])
            @test isapprox(big_cpu[mid_i, mid_j, mid_k], expected_mid; atol=sqrt(eps(FT)))

            # Outside the overlap, the user-visible expectation (from the PR
            # discussion) is that values stay untouched. interpolate! does
            # not currently honor this, so we mark it broken.
            @test_broken big_cpu[1, 1, 1] == sentinel
        end
    end

    @testset "Setting fields with any Julia function [$(summary(arch))]" for arch in archs
        grid = RectilinearGrid(arch, size=(4, 6, 8), extent=(1, 2, 3))

        # Values of `func` at the nodes of `field`, computed on the CPU
        function expected_values(func, field)
            xs, ys, zs = map(Array, nodes(field))
            return [func(x, y, z) for x in xs, y in ys, z in zs]
        end

        # None of these functions can be compiled into a kernel
        FT = Float32
        captures_type(x, y, z) = FT(x + y + z)
        table = collect(1.0:3.0)
        captures_array(x, y, z) = table[end] * x + y * z
        shift = 1
        shift = 2 # assigned twice, so closures capture it in a `Core.Box`
        captures_box(x, y, z) = x + shift * z
        scale = 3
        refers_to_itself(x, z) = scale * x * z
        refers_to_itself(x, y, z) = refers_to_itself(x, z) + y
        allocates(x, y, z) = sum([x, 2y, 3z])

        for func in (captures_type, captures_array, captures_box, refers_to_itself, allocates)
            c = CenterField(grid)
            set!(c, func)
            @test Array(interior(c)) ≈ expected_values(func, c)
        end

        # Windowed and reduced fields are evaluated at their own nodes
        windowed = Field{Center, Center, Center}(grid; indices=(:, :, 8))
        set!(windowed, captures_array)
        @test Array(interior(windowed)) ≈ expected_values(captures_array, windowed)

        reduced = Field{Center, Center, Nothing}(grid)
        set!(reduced, (x, y) -> table[2] * x + y)
        xs, ys = map(Array, nodes(reduced))
        @test Array(interior(reduced))[:, :, 1] ≈ [table[2] * x + y for x in xs, y in ys]

        # The error thrown by the function is reported, not the threads' wrapper around it
        c = CenterField(grid)
        @test_logs (:warn, r"^An error was encountered within set!") @test_throws MethodError set!(c, (x, y) -> x)
    end

    @testset "isapprox on Fields" begin
        for arch in archs, FT in float_types
            # Make sure this doesn't require scalar indexing
            GPUArraysCore.allowscalar(false)

            rect_grid = RectilinearGrid(arch, FT; size=(8, 8, 8), x=(0, 1_000), y=(0, 1_000), z=(0, 1_000))

            H = 100.0
            W = 1000.0
            mountain(x, y) = H * exp(-(x^2 + y^2) / 2W^2)
            imm_grid = ImmersedBoundaryGrid(rect_grid, GridFittedBottom(mountain))

            for grid in (rect_grid, imm_grid)
                @info "  Testing isapprox on fields [$(typeof(arch)), $FT, $(nameof(typeof(grid)))]..."
                u = CenterField(grid)
                v = CenterField(grid)
                set!(u, 1)
                set!(v, 1)
                Oceananigans.ImmersedBoundaries.mask_immersed_field!(u, 1)
                Oceananigans.ImmersedBoundaries.mask_immersed_field!(v, 2)
                # Make sure the two fields are the same
                @test isapprox(u, v)
                @test isapprox(u, v; rtol=0, atol=0)

                set!(v, FT(1.1))
                @test !isapprox(u, v)
                @test isapprox(u, v; rtol=0.1)
                @test !isapprox(u, v; atol=2.0)
                # norm(u) = √512, norm(v) = 1.1 * √512, difference is 0.1 * √512 ∼ 2.26274,
                # we use a slightly larger tolerance to make the check successful.
                @test isapprox(u, v; atol=2.26275)
            end
        end
    end

    @testset "Field reductions" begin
        for arch in archs, FT in float_types
            @info "  Testing field reductions [$(typeof(arch)), $FT]..."
            N = 8
            topo = (Bounded, Bounded, Bounded)
            size = (N, N, N)
            y = (0, 2π)
            z = (-1, 1)

            x = (-1, 1)
            regular_grid = RectilinearGrid(arch, FT; topology=topo, size, x, y, z)

            x = range(-1, stop=1, length=N+1)
            variably_spaced_grid = RectilinearGrid(arch, FT; topology=topo, size, x, y, z)

            for (name, grid) in [(:regular_grid => regular_grid),
                                 (:variably_spaced_grid => variably_spaced_grid)]
                @info "    Testing field reductions on $name..."
                run_field_reduction_tests(grid)
            end

            @testset "Index reductions on an immersed grid [$(typeof(arch)), $FT]" begin
                immersed_grid = ImmersedBoundaryGrid(regular_grid, GridFittedBottom(0))
                c = CenterField(immersed_grid)
                set!(c, (x, y, z) -> -z) # the raw extremum hides in the immersed region
                values = Array(interior(c))
                @test argmax(values) != argmax(c)
                @test values[argmax(c)] == maximum(c)
                @test values[argmin(c)] == minimum(c)
                @test findmax(c) == (maximum(c), argmax(c))
            end

            @testset "Conditional index reductions of reduced fields [$(typeof(arch)), $FT]" begin
                r = Field{Center, Center, Nothing}(regular_grid)
                set!(r, (x, y) -> (x - 1/3)^2 + (y - 2)^2)
                reduced_values = Array(interior(r))
                everywhere(i, j, k, grid, r) = true
                @test findmin(r; condition = everywhere) == findmin(reduced_values)
                @test argmin(r; condition = everywhere) == argmin(reduced_values)
                @test argmax(-r; condition = everywhere) == argmin(reduced_values)

                # Adapted operations drop their indices but keep their size
                conditioned_r = Oceananigans.Fields.condition_operand(r, everywhere, zero(FT))
                @test Base.size(Adapt.adapt(Array, conditioned_r)) == Base.size(r)
            end

            @testset "Coordinates at extrema [$(typeof(arch)), $FT]" begin
                c = CenterField(regular_grid)
                set!(c, (x, y, z) -> - (x - 1/3)^2 - (y - 2)^2 - (z + 1/2)^2)
                i, j, k = Tuple(argmax(c))
                xᶜ = Array(xnodes(c))
                yᶜ = Array(ynodes(c))
                zᶜ = Array(znodes(c))
                @test at_maximum(c, :x) == xᶜ[i]
                @test at_maximum(c, (:y, :z)) == (yᶜ[j], zᶜ[k])
                @test at_minimum(c, :z) == zᶜ[last(Tuple(argmin(c)))]
                @test at_maximum(abs, c, :z) == zᶜ[last(Tuple(argmin(c)))]
                @test findmax(abs, c) == (abs(minimum(c)), argmin(c))
                @test_throws ArgumentError at_maximum(c, :q)

                # Fields at other locations are interpolated to the location of the extremum
                w = ZFaceField(regular_grid)
                set!(w, (x, y, z) -> z)
                @test at_maximum(c, w) ≈ zᶜ[k]
                @test at_maximum(c, c) == maximum(c)
            end
        end

        @testset "Boolean reductions [$(typeof(arch))]" for arch in archs
            @info "  Testing Boolean field reductions [$(typeof(arch))]..."
            grid = RectilinearGrid(arch; size=(4, 5, 3), extent=(1, 1, 1))
            pattern = [(i + j + k) % 3 == 0 for i in 1:4, j in 1:5, k in 1:3]
            b = CenterField(grid, Bool)
            interior(b) .= on_architecture(arch, pattern)

            @test any(b) == any(pattern)
            @test all(b) == all(pattern)
            for dims in (1, 2, 3, (1, 2), (1, 2, 3))
                @test Array(interior(any(b; dims))) == any(pattern; dims)
                @test Array(interior(all(b; dims))) == all(pattern; dims)
            end

            r = Field{Nothing, Center, Center}(grid, Bool)
            any!(r, b)
            @test Array(interior(r)) == any(pattern; dims=1)
            all!(r, b)
            @test Array(interior(r)) == all(pattern; dims=1)

            # A `condition` and immersed cells wrap the operand in a `ConditionalOperation`
            condition = (i, j, k, grid, b) -> i > 2
            @test any(b; condition) == any(pattern[3:end, :, :])
            @test all(b; condition) == all(pattern[3:end, :, :])
            @test Array(interior(all(b; condition, dims=1))) == all(pattern[3:end, :, :]; dims=1)

            # Immersed cells (k = 1 here) count as the neutral element of the reduction
            immersed_grid = ImmersedBoundaryGrid(grid, GridFittedBottom(-0.6))
            bᵢ = CenterField(immersed_grid, Bool)
            interior(bᵢ) .= on_architecture(arch, pattern)
            @test any(bᵢ) == any(pattern[:, :, 2:3])
            @test all(bᵢ) == all(pattern[:, :, 2:3])
            @test Array(interior(all(bᵢ; dims=3))) == all(pattern[:, :, 2:3]; dims=3)
            wet_pattern = copy(pattern)
            wet_pattern[:, :, 1] .= false
            @test Array(interior(any(bᵢ; dims=(1, 2)))) == any(wet_pattern; dims=(1, 2))

            # Boolean functions of a floating-point field, where immersed cells are masked
            for c in (CenterField(grid), CenterField(immersed_grid))
                set!(c, 1)
                @test !any(isnan, c)
                @test all(isfinite, c)
                @test maximum(isnan, c) == 0
                @test !any(Array(interior(any(isnan, c; dims=1))))
            end
        end

        for arch in archs, FT in float_types
            @info "    Test reductions on WindowedFields [$(typeof(arch)), $FT]..."

            grid = RectilinearGrid(arch, FT, size=(2, 3, 4), x=(0, 1), y=(0, 1), z=(0, 1))
            c = CenterField(grid)
            Random.seed!(42)
            set!(c, rand(size(c)...))

            windowed_c = view(c, :, 2:3, 1:2)

            for fun in (sum, maximum, minimum)
                @test fun(c) ≈ fun(interior(c))
                @test fun(windowed_c) ≈ fun(interior(windowed_c))
            end

            @test mean(c) ≈ @allowscalar mean(interior(c))
            @test mean(windowed_c) ≈ @allowscalar mean(interior(windowed_c))
        end
    end

    @testset "index_binary_search matches the early-return search it replaces" begin
        function early_return_search(vec, val, N)
            low, high = 0, N - 1
            while low + 1 < high
                mid = Oceananigans.Fields.middle_point(low, high)
                vec[mid + 1] == val && return (mid + 1, mid + 1)
                vec[mid + 1] < val ? (low = mid) : (high = mid)
            end
            return (low + 1, high + 1)
        end

        Random.seed!(1234)
        for N in 1:64, vec in (cumsum(rand(N)), collect(1.0:N), sort(rand(1:5, N) .* 1.0))
            for val in vcat(vec, vec .+ 1e-3, vec .- 1e-3, [-1e9, 1e9, NaN])
                @test Oceananigans.Fields.index_binary_search(vec, val, N) == early_return_search(vec, val, N)
            end
        end
    end

    @testset "Unit interpolation" begin
        for arch in archs
            hu = (-1, 1)
            hs = range(-1, 1, length=21)
            zu = (-100, 0)
            zs = range(-100, 0, length=33)

            for latitude in (hu, hs), longitude in (hu, hs), z in (zu, zs)
                grid = LatitudeLongitudeGrid(arch; size = (20, 20, 32), longitude, latitude, z, halo = (5, 5, 5))

                for loc in (Center(), Face())
                    @info "    Testing interpolation for $(latitude) latitude and longitude, $(z) z on $(typeof(loc))s..."

                    # Test random positions,
                    # set seed for reproducibility
                    Random.seed!(1234)
                    Xs = [(2rand()-1, 2rand()-1, -100rand()) for p in 1:20]

                    for X in Xs
                        (x, y, z)  = X
                        fi = @allowscalar FractionalIndices(X, grid, loc, loc, loc)

                        i⁻, i⁺, _ = interpolator(fi.i)
                        j⁻, j⁺, _ = interpolator(fi.j)
                        k⁻, k⁺, _ = interpolator(fi.k)

                        x⁻ = @allowscalar ξnode(i⁻, j⁻, k⁻, grid, loc, loc, loc)
                        y⁻ = @allowscalar ηnode(i⁻, j⁻, k⁻, grid, loc, loc, loc)
                        z⁻ = @allowscalar rnode(i⁻, j⁻, k⁻, grid, loc, loc, loc)

                        x⁺ = @allowscalar ξnode(i⁺, j⁺, k⁺, grid, loc, loc, loc)
                        y⁺ = @allowscalar ηnode(i⁺, j⁺, k⁺, grid, loc, loc, loc)
                        z⁺ = @allowscalar rnode(i⁺, j⁺, k⁺, grid, loc, loc, loc)

                        @test x⁻ ≤ x ≤ x⁺
                        @test y⁻ ≤ y ≤ y⁺
                        @test z⁻ ≤ z ≤ z⁺
                    end
                end
            end
        end
    end

    @testset "Field interpolation" begin
        for arch in archs
            run_longitude_interpolation_tests(arch)
        end

        for arch in archs, FT in float_types
            @info "  Testing field interpolation [$(typeof(arch)), $FT]..."
            reg_grid = RectilinearGrid(arch, FT, size=(4, 5, 7), x=(0, 1), y=(-π, π), z=(-5.3, 2.7), halo=(1, 1, 1))

            # Choose points z points to be rounded values of `reg_grid` z nodes so that interpolation matches tolerance
            stretched_grid = RectilinearGrid(arch,
                                             size = (4, 5, 7),
                                             halo = (1, 1, 1),
                                             x = [0.0, 0.26, 0.49, 0.78, 1.0],
                                             y = [-3.1, -1.9, -0.6, 0.6, 1.9, 3.1],
                                             z = [-5.3, -4.2, -3.0, -1.9, -0.7, 0.4, 1.6, 2.7])

            grids = [reg_grid, stretched_grid]

            for grid in grids
                run_field_interpolation_tests(grid)
            end

            x = y = z = (0, 1)
            grid = RectilinearGrid(arch, FT; size=(2, 2, 2), x, y, z)

            # Test 2D interpolation on xy-field
            # Note: Cell centers are at 0.25 and 0.75, so test points must be
            # within the interpolation domain [0.25, 0.75] in each direction
            xy_field = Field{Center, Center, Nothing}(grid)
            set!(xy_field, (x, y) -> x + y)

            node = convert.(FT, (0.4, 0.5))
            @test @allowscalar interpolate(node, xy_field) ≈ node[1] + node[2]
            node = convert.(FT, (0.5, 0.4))
            @test @allowscalar interpolate(node, xy_field) ≈ node[1] + node[2]

            # The data of a field, without its location and grid, at fractional indices (x, y) = (0.5, 0.25)
            @test @allowscalar interpolate(FractionalIndices(FT(1.5), FT(1), nothing), xy_field.data) ≈ FT(0.75)

            # Test 2D interpolation on xz-field
            xz_field = Field{Center, Nothing, Center}(grid)
            set!(xz_field, (x, z) -> x + z)
            node = convert.(FT, (0.4, 0.5))
            @test @allowscalar interpolate(node, xz_field) ≈ node[1] + node[2]
            node = convert.(FT, (0.5, 0.4))
            @test @allowscalar interpolate(node, xz_field) ≈ node[1] + node[2]

            # Test 2D interpolation on yz-field
            yz_field = Field{Nothing, Center, Center}(grid)
            set!(yz_field, (y, z) -> y + z)
            node = convert.(FT, (0.5, 0.4))
            @test @allowscalar interpolate(node, yz_field) ≈ node[1] + node[2]
            node = convert.(FT, (0.4, 0.5))
            @test @allowscalar interpolate(node, yz_field) ≈ node[1] + node[2]

            # Test 1D interpolation on z-field
            z_field = Field{Nothing, Nothing, Center}(grid)
            set!(z_field, z -> z)
            @test @allowscalar interpolate(FT(0.4), z_field) ≈ FT(0.4)

            flat_test_cases = (
                (topology = (Flat, Periodic, Bounded),
                 size = (2, 4),
                 source = (; y = (0, 1), z = (-1, 0)),
                 target = (; x = FT(3), y = (0, 1), z = (-1, 0)),
                 values = (y, z) -> y + z),
                (topology = (Flat, Flat, Bounded),
                 size = 4,
                 source = (; z = (-1, 0)),
                 target = (; x = FT(-144.9), y = FT(50.1), z = (-1, 0)),
                 values = z -> z)
            )

            for case in flat_test_cases
                source_grid = RectilinearGrid(arch, FT; size=case.size, topology=case.topology, case.source...)
                target_grid = RectilinearGrid(arch, FT; size=case.size, topology=case.topology, case.target...)

                source_field = CenterField(source_grid)
                set!(source_field, case.values)

                interpolated_field = CenterField(target_grid)
                reference_field = CenterField(target_grid)

                interpolate!(interpolated_field, source_field)

                @allowscalar for k in axes(reference_field, 3), j in axes(reference_field, 2), i in axes(reference_field, 1)
                    target_node = Oceananigans.node(i, j, k, reference_field)
                    flattened_node = Oceananigans.Fields.flatten_node(target_node...)
                    reference_field[i, j, k] = interpolate(flattened_node, source_field)
                end

                @test all(interior(interpolated_field) .≈ interior(reference_field))
            end

            # 3D source → 1D column target: the column's specified (x, y) drive the
            # horizontal sampling of the source; a column without them cannot sample it.
            source_3d_grid = RectilinearGrid(arch, FT; size=(4, 4, 4), x=(0,1), y=(0,1), z=(0,1))
            source_3d = CenterField(source_3d_grid)
            set!(source_3d, (x, y, z) -> x + 2y + 3z)

            x_col, y_col = FT(0.3), FT(0.7)
            column_grid = RectilinearGrid(arch, FT; size=4,
                                          topology=(Flat, Flat, Bounded),
                                          x=x_col, y=y_col, z=(0,1))
            column = CenterField(column_grid)
            interpolate!(column, source_3d)
            expected = [x_col + 2y_col + 3z for z in znodes(column)]
            @test all(Array(interior(column))[1, 1, :] .≈ expected)

            unlocated_column_grid = RectilinearGrid(arch, FT; size=4, topology=(Flat, Flat, Bounded), z=(0,1))
            @test_throws ArgumentError interpolate!(CenterField(unlocated_column_grid), source_3d)

            source_sphere = LatitudeLongitudeGrid(arch, FT; size=(4, 4, 4), longitude=(0, 40), latitude=(0, 40), z=(0, 1))
            source_spherical = CenterField(source_sphere)
            set!(source_spherical, (λ, φ, z) -> λ + 2φ + 3z)

            spherical_column_grid = LatitudeLongitudeGrid(arch, FT; size=4, topology=(Flat, Flat, Bounded),
                                                          longitude=FT(13), latitude=FT(27), z=(0, 1))
            spherical_column = CenterField(spherical_column_grid)
            interpolate!(spherical_column, source_spherical)
            expected = [13 + 2 * 27 + 3z for z in znodes(spherical_column)]
            @test all(Array(interior(spherical_column))[1, 1, :] .≈ expected)

            grid = RectilinearGrid(arch, FT; size=(), topology=(Flat, Flat, Flat))
            for ℓ in (nothing, Center(), Face())
                fi = FractionalIndices((), grid, ℓ, ℓ, ℓ)
                @test fi.i === nothing
                @test fi.j === nothing
                @test fi.k === nothing
            end
        end
    end

    @testset "Fractional longitude index on regional grids" begin
        @info "  Testing fractional longitude indices on regional grids..."

        # A `Bounded` grid covers only part of the globe, so a longitude just west of its
        # western edge must index just west of the grid rather than folding to λ ≈ 360.
        regional = LatitudeLongitudeGrid(size = (2, 1, 1), longitude = (0, 20),
                                         latitude = (0, 10), z = (-1, 0),
                                         topology = (Bounded, Bounded, Bounded))

        for (λ, expected) in ((-15.0, -1), (-5.0, 0), (5.0, 1), (15.0, 2), (25.0, 3))
            fi = FractionalIndices((λ, 5.0, 0.0), regional, Center(), Center(), Center())
            @test fi.i ≈ expected
        end

        # A grid spanning the full globe is unaffected, whether `Bounded` or `Periodic`.
        for TX in (Bounded, Periodic)
            global_grid = LatitudeLongitudeGrid(size = (36, 18, 1), longitude = (0, 360),
                                                latitude = (-80, 80), z = (-1, 0),
                                                topology = (TX, Bounded, Bounded))

            for (λ, expected) in ((5.0, 1), (180.0, 18.5), (350.0, 35.5), (357.0, 36.2))
                fi = FractionalIndices((λ, 0.0, 0.0), global_grid, Center(), Center(), Center())
                @test fi.i ≈ expected
            end
        end
    end

    @testset "Field utils" begin
        @info "  Testing field utils..."

        @test has_velocities(()) == false
        @test has_velocities((:u,)) == false
        @test has_velocities((:u, :v)) == false
        @test has_velocities((:u, :v, :w)) == true

        @info "    Testing similar(f) for f::Union(Field, ReducedField)..."

        grid = RectilinearGrid(CPU(), size=(1, 1, 1), extent=(1, 1, 1))

        for X in (Center, Face), Y in (Center, Face), Z in (Center, Face)
            f = Field{X, Y, Z}(grid)
            run_similar_field_tests(f)

            for dims in (3, (1, 2), (1, 2, 3))
                loc = reduced_location((X(), Y(), Z()); dims)
                f = Field(loc, grid)
                run_similar_field_tests(f)
            end
        end
    end

    @testset "horizontal_view shares the memory of a level [$(summary(arch))]" for arch in archs
        grid = RectilinearGrid(arch, size=(2, 3, 4), extent=(1, 1, 1))
        c = CenterField(grid)
        set!(horizontal_view(c, 2), 7)
        @test Array(interior(c, :, :, 2)) == fill(7, 2, 3)
        @test all(Array(interior(c, :, :, 3)) .== 0)
    end

    @testset "Views of field views" begin
        @info "  Testing views of field views..."

        Nx, Ny, Nz = 1, 1, 7

        FieldTypes = (CenterField, XFaceField, YFaceField, ZFaceField)
        ZTopologies = (Periodic, Bounded)

        for arch in archs, FT in float_types, FieldType in FieldTypes, ZTopology in ZTopologies
            grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), x=(0, 1), y=(0, 1), z=(0, 1), topology = (Periodic, Periodic, ZTopology))
            Hx, Hy, Hz = halo_size(grid)

            c = FieldType(grid)
            set!(c, (x, y, z) -> rand())

            k_top = total_length(location(c, 3)(), topology(c, 3)(), size(grid, 3))

            # First test that the regular view is correct
            cv = view(c, :, :, 1+1:k_top-1)
            @test size(cv) == (Nx, Ny, k_top-2)
            @test size(parent(cv)) == (Nx+2Hx, Ny+2Hy, k_top-2)
            @allowscalar @test all(cv[i, j, k] == c[i, j, k] for k in 1+1:k_top-1, j in 1:Ny, i in 1:Nx)

            # Now test the views of views
            cvv = view(cv, :, :, 1+2:k_top-2)
            @test size(cvv) == (Nx, Ny, k_top-4)
            @test size(parent(cvv)) == (Nx+2Hx, Ny+2Hy, k_top-4)
            @allowscalar @test all(cvv[i, j, k] == cv[i, j, k] for k in 1+2:k_top-2, j in 1:Ny, i in 1:Nx)

            cvvv = view(cvv, :, :, 1+3:k_top-3)
            @test size(cvvv) == (1, 1, k_top-6)
            @test size(parent(cvvv)) == (Nx+2Hx, Ny+2Hy, k_top-6)
            @allowscalar @test all(cvvv[i, j, k] == cvv[i, j, k] for k in 1+3:k_top-3, j in 1:Ny, i in 1:Nx)

            @test_throws ArgumentError view(cv, :, :, 1)
            @test_throws ArgumentError view(cv, :, :, k_top)
            @test_throws ArgumentError view(cvv, :, :, 1:1+1)
            @test_throws ArgumentError view(cvv, :, :, k_top-1:k_top)
            @test_throws ArgumentError view(cvvv, :, :, 1:1+2)
            @test_throws ArgumentError view(cvvv, :, :, k_top-2:k_top)

            @test_throws BoundsError cv[:, :, 1]
            @test_throws BoundsError cv[:, :, k_top]
            @test_throws BoundsError cvv[:, :, 1:1+1]
            @test_throws BoundsError cvv[:, :, k_top-1:k_top]
            @test_throws BoundsError cvvv[:, :, 1:1+2]
            @test_throws BoundsError cvvv[:, :, k_top-2:k_top]
        end
    end

    @testset "Field nodes and view consistency" begin
        @info "  Testing that nodes() returns indices consistent with view()..."

        for arch in archs, FT in float_types
            # Test RectilinearGrid
            rectilinear_grid = RectilinearGrid(arch, FT, size=(8, 6, 4), extent=(2, 3, 1))
            nodes_of_field_views_are_consistent(rectilinear_grid)

            # Test LatitudeLongitudeGrid
            latlon_grid = LatitudeLongitudeGrid(arch, FT, size=(8, 6, 4), longitude = (-180, 180), latitude = (-85, 85), z = (-100, 0))
            nodes_of_field_views_are_consistent(latlon_grid)

            # Test Flat topology behavior for RectilinearGrid
            flat_rlgrid = RectilinearGrid(arch, FT, size=(), extent=(), topology=(Flat, Flat, Flat))
            c_flat = CenterField(flat_rlgrid)
            @test nodes(c_flat) == (nothing, nothing, nothing)

            # Test Flat topology behavior for LatitudeLongitudeGrid
            flat_llgrid = LatitudeLongitudeGrid(arch, FT, size=(), topology=(Flat, Flat, Flat))
            c_flat = CenterField(flat_llgrid)
            @test nodes(c_flat) == (nothing, nothing, nothing)

            # Test that xnodes/ynodes/znodes respect windowed indices
            @info "    Testing xnodes/ynodes/znodes on windowed fields [$(typeof(arch)), $FT]..."
            Nx, Ny, Nz = 8, 6, 4
            wgrid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), extent=(2, 3, 1))

            # Single-index windows should return a single node
            f_zwindow = Field{Center, Center, Center}(wgrid, indices=(:, :, Nz))
            @test length(znodes(f_zwindow)) == 1
            @test znodes(f_zwindow)[1] == znodes(wgrid, Center())[Nz]

            f_face_top = Field{Center, Center, Face}(wgrid, indices=(:, :, Nz + 1))
            @test length(znodes(f_face_top)) == 1
            @test znodes(f_face_top)[1] == znodes(wgrid, Face())[Nz + 1]

            # Range windows should return the corresponding subset
            f_xwindow = Field{Center, Center, Center}(wgrid, indices=(2:5, :, :))
            @test length(xnodes(f_xwindow)) == 4
            @test xnodes(f_xwindow) == xnodes(wgrid, Center())[2:5]

            f_ywindow = Field{Center, Center, Center}(wgrid, indices=(:, 1:3, :))
            @test length(ynodes(f_ywindow)) == 3
            @test ynodes(f_ywindow) == ynodes(wgrid, Center())[1:3]

            f_zrange = Field{Center, Center, Center}(wgrid, indices=(:, :, 2:3))
            @test length(znodes(f_zrange)) == 2
            @test znodes(f_zrange) == znodes(wgrid, Center())[2:3]

            # Non-windowed field should still return all nodes
            f_full = CenterField(wgrid)
            @test length(xnodes(f_full)) == Nx
            @test length(ynodes(f_full)) == Ny
            @test length(znodes(f_full)) == Nz
        end


        # Test OrthogonalSphericalShellGrid (TripolarGrid)
        fold_topologies = (CenterFolded, FaceFolded)
        for arch in archs, FT in float_types
            @testset "$fold_topology TripolarGrid" for fold_topology in fold_topologies
                grid = TripolarGrid(arch, FT, size = (8, 10, 4), fold_topology = fold_topology)
                nodes_of_field_views_are_consistent(grid)
            end
        end
    end

    @testset "mask_immersed_field! on windowed fields" begin
        for arch in archs
            @info "  Testing mask_immersed_field! on windowed fields [$(typeof(arch))]..."

            Nx, Ny, Nz = 4, 4, 8
            underlying_grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(1, 1, 2))
            bottom(x, y) = -1.0  # bottom half (k=1:4) is immersed
            grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom))

            # Windowed field at top layer (active, should not be masked)
            f_top = CenterField(grid, indices=(:, :, Nz))
            set!(f_top, 1.0)
            mask_immersed_field!(f_top, 0.0)
            @test all(interior(f_top) .== 1.0)

            # Windowed field at bottom layer (immersed, should all be masked)
            f_bot = CenterField(grid, indices=(:, :, 1))
            set!(f_bot, 1.0)
            mask_immersed_field!(f_bot, 0.0)
            @test all(interior(f_bot) .== 0.0)

            # Surface face field at Nz+1 (active, should not be masked)
            f_face = Field{Center, Center, Face}(grid, indices=(:, :, Nz + 1))
            set!(f_face, 1.0)
            mask_immersed_field!(f_face, 0.0)
            @test all(interior(f_face) .== 1.0)

            # Full (non-windowed) field regression test
            f_full = CenterField(grid)
            set!(f_full, 1.0)
            mask_immersed_field!(f_full, 0.0)
            @test all(interior(f_full, :, :, 1:4) .== 0.0)  # immersed
            @test all(interior(f_full, :, :, 5:8) .== 1.0)  # active
        end
    end

    @testset "mask_immersed_field_xy! with an active cells map" begin
        for arch in archs
            @info "  Testing mask_immersed_field_xy! with an active cells map [$(typeof(arch))]..."

            Nx, Ny, Nz = 4, 4, 4
            underlying_grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), extent=(1, 1, 1))

            # The western half of the domain is dry from top to bottom, so those columns hold no active cell
            grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom((x, y) -> ifelse(x < 0.5, 0, -1));
                                        active_cells_map = true)

            f = CenterField(grid)
            set!(f, 1)
            mask_immersed_field_xy!(f, 0; k=Nz)

            @test all(interior(f, 1:2, :, Nz) .== 0)
            @test all(interior(f, 3:4, :, Nz) .== 1)
        end
    end

    @testset "Constant field prognostic state" begin
        @info "  Testing prognostic_state for constant fields..."
        zf = ZeroField()
        of = OneField()
        cf = ConstantField(42)

        @test prognostic_state(zf) === nothing
        @test prognostic_state(of) === nothing
        @test prognostic_state(cf) === nothing

        @test restore_prognostic_state!(zf, nothing) === zf
        @test restore_prognostic_state!(of, :some_state) === of
        @test restore_prognostic_state!(cf, nothing) === cf
    end

    @testset "NamedFieldTuple operations" begin
        @info "  Testing similar/set!/norm/dot on NamedFieldTuples..."

        for arch in archs, FT in float_types
            grid = RectilinearGrid(arch, FT, size=(4, 4, 4), extent=(1, 1, 1))
            Φ = (u=CenterField(grid), v=CenterField(grid))

            Ψ = similar(Φ)
            @test Ψ isa NamedTuple{(:u, :v)}
            @test Ψ.u isa Field && Ψ.v isa Field
            @test Ψ.u.grid === grid
            @test !(Ψ.u.data === Φ.u.data)

            set!(Φ, 3)
            @test all(@allowscalar(interior(Φ.u)) .== 3)
            @test all(@allowscalar(interior(Φ.v)) .== 3)

            set!(Ψ, 0)
            set!(Ψ, Φ)
            @test all(@allowscalar(interior(Ψ.u)) .== 3)
            @test all(@allowscalar(interior(Ψ.v)) .== 3)

            # block 2-norm: sqrt(2 · 3² · 4³) = sqrt(1152)
            @test norm(Φ) ≈ sqrt(2 * 9 * 64)
            # dot: 2 · 3 · 3 · 4³ = 1152
            @test dot(Φ, Ψ) ≈ 2 * 3 * 3 * 64
        end
    end

    @testset "In-place dot product" begin
        for arch in archs, FT in float_types
            grid = RectilinearGrid(arch, FT, size=(4, 4, 4), extent=(1, 1, 1))
            a = CenterField(grid)
            b = CenterField(grid)
            set!(a, 2)
            set!(b, 3)

            # `dot!` overwrites `r` rather than accumulating into it
            r = zeros(grid, 1)
            fill!(r, 7)
            @test dot!(r, a, b) === r
            @test Array(r)[1] == 2 * 3 * 64
            @test dot(a, b) == 2 * 3 * 64

            # Immersed cells, here the bottom half of the domain, are excluded
            immersed_grid = ImmersedBoundaryGrid(grid, GridFittedBottom(-1/2))
            c = CenterField(immersed_grid)
            d = CenterField(immersed_grid)
            set!(c, 2)
            set!(d, 3)
            @test Array(dot!(r, c, d))[1] == 2 * 3 * 32
            @test dot(c, d) == 2 * 3 * 32

            # A windowed field, like the free surface displacement at the top face
            η = ZFaceField(grid, indices=(:, :, grid.Nz+1))
            set!(η, 5)
            @test Array(dot!(r, η, η))[1] == 5 * 5 * 16
            @test dot(η, η) == 5 * 5 * 16
        end
    end

    @testset "Dot products and norms on (immersed, windowed) fields" begin
        @info "  Testing dot!, dot and norm against explicit sums..."
        for arch in archs, FT in float_types
            underlying_grid = LatitudeLongitudeGrid(arch, FT, size=(12, 8, 4), longitude=(0, 360), latitude=(-60, 60), z=(-1, 0))

            # Land (bottom at the surface), shallow and deep columns
            bottom(λ, φ) = λ < 90 ? 0 : (φ > 0 ? -0.6 : -0.3)
            immersed_grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom))

            for grid in (underlying_grid, immersed_grid)
                Nz = size(grid, 3)
                for (a, b) in ((ZFaceField(grid, indices=(:, :, Nz+1)), ZFaceField(grid, indices=(:, :, Nz+1))),
                               (CenterField(grid), CenterField(grid)),
                               (ZFaceField(grid), ZFaceField(grid)))

                    # Random values, also in immersed and halo regions, which must not contribute
                    Random.seed!(1234)
                    parent(a) .= on_architecture(arch, randn(FT, size(parent(a))))
                    parent(b) .= on_architecture(arch, randn(FT, size(parent(b))))

                    r = on_architecture(arch, zeros(FT, 1))
                    tol = sqrt(eps(FT))

                    # No condition
                    expected = reference_dot(a, b)
                    @test dot!(r, a, b) === r
                    @test isapprox(Array(r)[1], expected; rtol=tol, atol=tol)
                    @test isapprox(dot(a, b), expected; rtol=tol, atol=tol)
                    @test isapprox(norm(a), sqrt(reference_dot(a, a)); rtol=tol, atol=tol)

                    # A condition on the indices
                    west(i, j, k, grid, co) = i > 4
                    expected = reference_dot(a, b, (i, j, k, A, B) -> i > 4)
                    @test isapprox(Array(dot!(r, a, b; condition=west))[1], expected; rtol=tol, atol=tol)
                    @test isapprox(dot(a, b; condition=west), expected; rtol=tol, atol=tol)
                    @test isapprox(norm(a; condition=west), sqrt(reference_dot(a, a, (i, j, k, A, B) -> i > 4)); rtol=tol, atol=tol)

                    # A condition on the operand: each of `a` and `b` is conditioned on its own values
                    positive(i, j, k, grid, co) = @inbounds co.operand[i, j, k] > 0
                    expected = reference_dot(a, b, (i, j, k, A, B) -> A[i, j, k] > 0 && B[i, j, k] > 0)
                    @test isapprox(Array(dot!(r, a, b; condition=positive))[1], expected; rtol=tol, atol=tol)
                    @test isapprox(norm(a; condition=positive), sqrt(reference_dot(a, a, (i, j, k, A, B) -> A[i, j, k] > 0)); rtol=tol, atol=tol)

                    # A Boolean array condition (array conditions index the field's own indices, so not windowed fields)
                    if indices(a) == (:, :, :)
                        mask = rand(Bool, size(a))
                        in_mask(i, j, k, A, B) = mask[i, j, k]
                        expected = reference_dot(a, b, in_mask)
                        @test isapprox(Array(dot!(r, a, b; condition=mask))[1], expected; rtol=tol, atol=tol)
                        @test isapprox(norm(a; condition=mask), sqrt(reference_dot(a, a, in_mask)); rtol=tol, atol=tol)
                    end
                end
            end
        end
    end

end

# Stands in for the array type of a GPU: arrays are adapted to plain data, as the arguments of a GPU kernel must be
struct PlainDataArray{T, N} <: AbstractArray{T, N}
    pointer :: Ptr{T}
    size :: NTuple{N, Int}
end

Base.size(a::PlainDataArray) = a.size
Base.IndexStyle(::Type{<:PlainDataArray}) = IndexLinear()
Base.getindex(a::PlainDataArray, i::Int) = unsafe_load(a.pointer, i)
Base.setindex!(a::PlainDataArray, v, i::Int) = unsafe_store!(a.pointer, v, i)

struct PlainDataAdaptor end
Adapt.adapt_storage(::PlainDataAdaptor, a::Array) = PlainDataArray(pointer(a), size(a))

@testset "Fields are adapted to plain data for kernels" begin
    grid = RectilinearGrid(CPU(), size=(4, 5, 6), extent=(1, 1, 1))

    for LX in (Center, Nothing), LY in (Center, Nothing), LZ in (Center, Nothing)
        field = Field{LX, LY, LZ}(grid)
        interior(field) .= reshape(1:length(field), size(field))
        adapted = Adapt.adapt(PlainDataAdaptor(), field)
        @test isbits(adapted)

        GC.@preserve field begin
            @test all(adapted[i, j, k] == field[i, j, k] for i in 1:4, j in 1:5, k in 1:6)
            @test checkbounds(adapted, 1, 1, 1) === nothing
            @test lastindex(adapted, 1) == lastindex(field.data, 1)
            adapted[2, 3, 4] = -1
            @test field[2, 3, 4] == -1
        end
    end

    # Boundary conditions windowed to a plane keep their window
    c = CenterField(grid)
    set!(c, (x, y, z) -> z)
    bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center()); top=ValueBoundaryCondition(c))
    adapted = Adapt.adapt(PlainDataAdaptor(), bcs.top)
    @test isbits(adapted)
    @test GC.@preserve c getbc(adapted, 1, 1, grid) == c[1, 1, 6]
end
