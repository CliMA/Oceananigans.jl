include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.AbstractOperations: ConditionalOperation, BinaryOperation, MultiaryOperation, Δz
using Oceananigans.Grids: node

function simple_binary_operation(op, a, b, num1, num2)
    a_b = op(a, b)
    interior(a) .= num1
    interior(b) .= num2
    return @allowscalar a_b[2, 2, 2] == op(num1, num2)
end

function three_field_addition(a, b, c, num1, num2)
    a_b_c = a + b + c
    interior(a) .= num1
    interior(b) .= num2
    interior(c) .= num2
    return @allowscalar a_b_c[2, 2, 2] == num1 + num2 + num2
end

function x_derivative(a)
    dx_a = ∂x(a)

    arch = architecture(a)
    one_two_three = on_architecture(arch, [1, 2, 3])

    for k in 1:3
        interior(a)[:, 1, k] .= one_two_three
        interior(a)[:, 2, k] .= one_two_three
        interior(a)[:, 3, k] .= one_two_three
    end

    return @allowscalar dx_a[2, 2, 2] == 1
end

function y_derivative(a)
    dy_a = ∂y(a)

    arch = architecture(a)
    one_three_five = on_architecture(arch, [1, 3, 5])

    for k in 1:3
        interior(a)[1, :, k] .= one_three_five
        interior(a)[2, :, k] .= one_three_five
        interior(a)[3, :, k] .= one_three_five
    end

    return @allowscalar dy_a[2, 2, 2] == 2
end

function z_derivative(a)
    dz_a = ∂z(a)

    arch = architecture(a)
    one_four_seven = on_architecture(arch, [1, 4, 7])

    for k in 1:3
        interior(a)[1, k, :] .= one_four_seven
        interior(a)[2, k, :] .= one_four_seven
        interior(a)[3, k, :] .= one_four_seven
    end

    return @allowscalar dz_a[2, 2, 2] == 3
end

function x_derivative_cell(arch)
    grid = RectilinearGrid(arch, size=(3, 3, 3), extent=(3, 3, 3))
    a = Field{Center, Center, Center}(grid)
    dx_a = ∂x(a)

    one_four_four = on_architecture(arch, [1, 4, 4])

    for k in 1:3
        interior(a)[:, 1, k] .= one_four_four
        interior(a)[:, 2, k] .= one_four_four
        interior(a)[:, 3, k] .= one_four_four
    end

    return @allowscalar dx_a[2, 2, 2] == 3
end

function times_x_derivative(a, b, location, i, j, k, answer)
    b∇a = @at location b * ∂x(a)
    return @allowscalar b∇a[i, j, k] == answer
end

# Operators with a location tuple must not capture calls without Oceananigans operands
# (https://github.com/CliMA/Oceananigans.jl/issues/5601).
@testset "No dispatch on Base Tuple operators" begin
    @test_throws MethodError Base.:*((Nothing, Nothing, Nothing), nothing, nothing)
    @test_throws MethodError Base.:+((Nothing, Nothing, Nothing), nothing, nothing)
    @test Base.:+((Center(), Center(), Center()), 1, 2) == 3
    @test Base.:*((Center(), Center(), Center()), 2, 2, 3) == 12
end

for arch in archs
    A = typeof(arch)
    @testset "Abstract operations [$A]" begin
        @info "Testing abstract operations [$A]..."

        grid = RectilinearGrid(arch, size=(3, 3, 3), extent=(3, 3, 3))
        u, v, w = VelocityFields(grid)
        c = Field{Center, Center, Center}(grid)

        @testset "Unary operations and derivatives [$A]" begin
            for ψ in (u, v, w, c)
                for op in (sqrt, sin, cos, exp, tanh)
                    @test @allowscalar typeof(op(ψ)[2, 2, 2]) <: Number
                end

                for d_symbol in Oceananigans.AbstractOperations.derivative_operators
                    d = eval(d_symbol)
                    @test @allowscalar typeof(d(ψ)[2, 2, 2]) <: Number
                end
            end
        end

        @testset "Numerical sub-expressions in @at [$A]" begin
            g = 2.0
            ρ₀ = 4.0
            set!(c, 1)

            # Binary operations between numbers
            op = @at (Center, Center, Center) (g / ρ₀) * c
            @test op isa BinaryOperation
            @test @allowscalar op[2, 2, 2] == 0.5

            op = @at (Center, Center, Center) g / ρ₀ * c
            @test op isa BinaryOperation
            @test @allowscalar op[2, 2, 2] == 0.5

            # Multiary operations with a leading number
            op = @at (Center, Center, Center) 2 * 3 * c
            @test op isa MultiaryOperation
            @test @allowscalar op[2, 2, 2] == 6

            op = @at (Center, Center, Center) 1 + 2 + c
            @test op isa MultiaryOperation
            @test @allowscalar op[2, 2, 2] == 4

            # Fields without a location have the same value at every location
            @test (@at (Face, Center, Center) ConstantField(2)) == ConstantField(2)

            # Multiary operations between numbers
            op = @at (Center, Center, Center) (1 + 2 + 3) * c
            @test op isa BinaryOperation
            @test @allowscalar op[2, 2, 2] == 6
        end

        @testset "Binary operations [$A]" begin
            generic_function(x, y, z) = x + y + z
            for (ψ, ϕ) in ((u, v), (u, w), (v, w), (u, c), (generic_function, c), (u, generic_function))
                for op_symbol in Oceananigans.AbstractOperations.binary_operators
                    op = eval(op_symbol)
                    @test @allowscalar typeof(op(ψ, ϕ)[2, 2, 2]) <: Number
                end
            end

            @test Field(ZeroField() + u) == u
            @test Field(u + ZeroField()) == u
            @test Field(-ZeroField() + u) == u
            @test Field(u - ZeroField()) == u
            @test Field(ZeroField() * u) == ZeroField()
            @test Field(u * ZeroField()) == ZeroField()
            @test Field(ZeroField() / u) == ZeroField()
            @test u / ZeroField() == ConstantField(Inf)

            @test ZeroField() + 1 == ConstantField(1)
            @test 1 + ZeroField() == ConstantField(1)
            @test ZeroField() - 1 == ConstantField(-1)
            @test 1 - ZeroField() == ConstantField(1)
            @test ZeroField() * 1 == ZeroField()
            @test 1 * ZeroField() == ZeroField()
            @test ZeroField() / 1 == ZeroField()
            @test 1 / ZeroField() == ConstantField(Inf)

            @test ZeroField() + ZeroField() == ZeroField()
            @test ZeroField() - ZeroField() == ZeroField()
            @test ZeroField() * ZeroField() == ZeroField()

            @test Field(ConstantField(1) + u) == Field(1 + u)
            @test Field(ConstantField(1) - u) == Field(1 - u)
            @test Field(ConstantField(1) * u) == Field(1 * u)
            @test Field(u / ConstantField(1)) == Field(u / 1)

            @test ConstantField(1) + 1 == ConstantField(2)
            @test ConstantField(1) - 1 == ConstantField(0)
            @test ConstantField(1) * 2 == ConstantField(2)
            @test ConstantField(1) / 2 == ConstantField(1/2)

            # Numbers, functions, grid metrics and fields are lazy operands; raw arrays are not
            set!(c, 2)
            for (ψ, ϕ) in ((c, 3), (3, c), (c, generic_function), (generic_function, c), (c, Δz), (Δz, c), (c, c)),
                op in (+, -, *, /)
                @test op(ψ, ϕ) isa BinaryOperation
            end
            @test @allowscalar Field(c * 3)[2, 2, 2] == 6
            @test @allowscalar Field(min(c, 1))[2, 2, 2] == 1
            @test @allowscalar Field(max(c, 3))[2, 2, 2] == 3
            @test @allowscalar Field(c * Δz)[2, 2, 2] == 2
            @test @allowscalar Field(c * generic_function)[2, 2, 2] == 2 * sum(node(2, 2, 2, c))
            @test_throws MethodError c * on_architecture(arch, ones(size(c)))
            @test_throws MethodError on_architecture(arch, ones(size(c))) / c

            # Powers with the exponent types Base reserves for matrix powers
            for p in (2, 2.5, 1//2)
                @test c^p isa BinaryOperation
                @test @allowscalar Field(c^p)[2, 2, 2] ≈ 2^p
            end
            @test ℯ^c isa BinaryOperation
            @test @allowscalar Field(ℯ^c)[2, 2, 2] ≈ ℯ^2
            @test ConstantField(2)^3 == ConstantField(8)
            @test ConstantField(4)^0.5 == ConstantField(2.0)
            @test ℯ^ConstantField(0) == ConstantField(1.0)

            @test ZeroField() + ConstantField(2) == ConstantField(2)
            @test ConstantField(2) + ZeroField() == ConstantField(2)
            @test ZeroField() - ConstantField(2) == ConstantField(-2)
            @test ConstantField(2) - ZeroField() == ConstantField(2)
            @test ZeroField() * ConstantField(2) == ZeroField()
            @test ConstantField(2) * ZeroField() == ZeroField()
            @test ZeroField() / ConstantField(2) == ZeroField()
            @test ConstantField(2.0) / ZeroField() == ConstantField(Inf)
            @test ConstantField(-2.0) / ZeroField() == ConstantField(-Inf)
            @test isnan((ZeroField() / ZeroField()).constant)
        end

        @testset "Comparison operations [$A]" begin
            for (ψ, ϕ) in ((u, v), (u, c))
                for op in (>, <, >=, <=)
                    @test op(ψ, ϕ) isa BinaryOperation
                    @test eltype(op(ψ, ϕ)) == Bool
                    @test @allowscalar typeof(op(ψ, ϕ)[2, 2, 2]) <: Bool
                end
            end

            # Test comparisons with numbers
            for op in (>, <, >=, <=)
                @test op(u, 0) isa BinaryOperation
                @test op(0, u) isa BinaryOperation
                @test eltype(op(u, 0)) == Bool
            end
        end

        @testset "Multiary operations [$A]" begin
            generic_function(x, y, z) = x + y + z
            for (ψ, ϕ, σ) in ((u, v, w), (u, v, c), (u, v, generic_function))
                for op_symbol in Oceananigans.AbstractOperations.multiary_operators
                    op = eval(op_symbol)
                    @test @allowscalar typeof(op((Center, Center, Center), ψ, ϕ, σ)[2, 2, 2]) <: Number
                end
            end
        end

        @testset "KernelFunctionOperations [$A]" begin
            trivial_kernel_function(i, j, k, grid) = 1
            op = KernelFunctionOperation{Center, Center, Center}(trivial_kernel_function, grid)
            @test op isa KernelFunctionOperation

            less_trivial_kernel_function(i, j, k, grid, u, v) = @inbounds u[i, j, k] * ℑxyᶠᶜᵃ(i, j, k, grid, v)
            op = KernelFunctionOperation{Face, Center, Center}(less_trivial_kernel_function, grid, u, v)
            @test op isa KernelFunctionOperation

            two_index_kernel_function(i, j, grid) = i + j
            op = KernelFunctionOperation{Center, Center, Nothing}(two_index_kernel_function, grid)
            @test op isa KernelFunctionOperation
            @test Array(interior(Field(op), :, :, 1)) == [i + j for i in 1:size(grid, 1), j in 1:size(grid, 2)]

            one_index_kernel_function(k, grid) = 2k
            op = KernelFunctionOperation{Nothing, Nothing, Center}(one_index_kernel_function, grid)
            @test Array(interior(Field(op), 1, 1, :)) == [2k for k in 1:size(grid, 3)]

            q = CenterField(grid)
            set!(q, 2)
            interior_pattern_kernel_function(i, k, grid, q) = @inbounds q[i, 1, k] * i * k
            op = KernelFunctionOperation{Center, Nothing, Center}(interior_pattern_kernel_function, grid, q)
            @test  Array(interior(Field(op), :, 1, :)) == [2 * i * k for i in 1:size(grid, 1), k in 1:size(grid, 3)]

            # Varargs kernel functions keep the full three-index convention...
            varargs_kernel_function(arguments...) = arguments[1] + arguments[2] + arguments[3]
            op = KernelFunctionOperation{Center, Center, Nothing}(varargs_kernel_function, grid)
            @test  Array(interior(Field(op), :, :, 1)) == [i + j + 1 for i in 1:size(grid, 1), j in 1:size(grid, 2)]

            # ... unless only the reduced call is applicable (here the typed grid argument rejects `grid ← k`)
            reduced_varargs_kernel_function(i, j, grid::Oceananigans.Grids.AbstractGrid, arguments...) = i * j + length(arguments)
            op = KernelFunctionOperation{Center, Center, Nothing}(reduced_varargs_kernel_function, grid)
            @test  Array(interior(Field(op), :, :, 1)) == [i * j for i in 1:size(grid, 1), j in 1:size(grid, 2)]

            # When the full three-index call is applicable it is preferred, even if a
            # reduced-arity method also exists (heavily overloaded operators rely on this)
            dual_kernel_function(i, j, grid) = i + j
            dual_kernel_function(i, j, k, grid) = -7
            op = KernelFunctionOperation{Center, Center, Nothing}(dual_kernel_function, grid)
            @test  Array(interior(Field(op), :, :, 1)) == fill(-7, size(grid, 1), size(grid, 2))

            # Spacing operators (e.g. Δx) have reduced-arity helper methods that must not be
            # mistaken for the reduced form at reduced locations
            @test Array(interior(Field(xspacings(grid, Center(), Center(), Center())), :, 1, 1)) ==
                  [Oceananigans.Operators.Δx(i, 1, 1, grid, Center(), Center(), Center()) for i in 1:size(grid, 1)]

            # Spacings of a field are the spacings at its location
            stretched_grid = RectilinearGrid(arch, size=(2, 3, 4), x=[0, 1, 3], y=[0, 1, 3, 6], z=[0, 1, 3, 6, 10],
                                             topology=(Bounded, Bounded, Bounded))

            for loc in ((Center(), Center(), Center()), (Face(), Face(), Face())), spacings in (xspacings, yspacings, zspacings, rspacings)
                @test Field(spacings(Field(loc, stretched_grid))) == Field(spacings(stretched_grid, loc...))
            end

            spherical_grid = LatitudeLongitudeGrid(arch, size=(2, 2, 2), longitude=(0, 10), latitude=(0, 20), z=(0, 1))

            for spacings in (λspacings, φspacings)
                @test Field(spacings(CenterField(spherical_grid))) == Field(spacings(spherical_grid, Center(), Center(), Center()))
            end

            # Three-index kernel functions at reduced locations still work
            three_index_kernel_function(i, j, k, grid) = i + j
            op = KernelFunctionOperation{Center, Center, Nothing}(three_index_kernel_function, grid)
            @test Array(interior(compute!(Field(op))))[:, :, 1] == [i + j for i in 1:size(grid, 1), j in 1:size(grid, 2)]

            # GPU reductions adapt their operand inside the kernel, which needs an inferable adapt rule
            field_kernel_function(i, j, k, grid, q) = @inbounds q[i, j, k]
            op = KernelFunctionOperation{Center, Center, Center}(field_kernel_function, grid, q)
            @test minimum(op) == 2
        end

        @testset "InterpolatedOperations [$A]" begin
            xc = xnodes(grid, Center()); yc = ynodes(grid, Center()); zc = znodes(grid, Center())

            ϕ = CenterField(grid)
            set!(ϕ, (x, y, z) -> 2x + 3y + 4z) # linear ⇒ trilinear interpolation is exact

            # At least one coordinate is required
            @test_throws ArgumentError InterpolatedOperation(ϕ)

            # z-interpolation reduces the vertical: (Center, Center, Nothing)
            z★ = zc[2]
            ϕz = InterpolatedOperation(ϕ; z=z★)
            @test ϕz isa InterpolatedOperation
            @test location(ϕz) == (Center, Center, Nothing)
            Φz = Field{Center, Center, Nothing}(grid)
            set!(Φz, (x, y) -> 2x + 3y + 4z★)
            @test Field(ϕz) ≈ Φz

            # x, y interpolation reduces to a vertical column: (Nothing, Nothing, Center)
            x★, y★ = xc[2], yc[2]
            ϕxy = InterpolatedOperation(ϕ; x=x★, y=y★)
            @test location(ϕxy) == (Nothing, Nothing, Center)
            Φxy = Field{Nothing, Nothing, Center}(grid)
            set!(Φxy, z -> 2x★ + 3y★ + 4z)
            @test Field(ϕxy) ≈ Φxy

            # all three coordinates reduce to a single point: (Nothing, Nothing, Nothing)
            ϕp = InterpolatedOperation(ϕ; x=x★, y=y★, z=z★)
            @test location(ϕp) == (Nothing, Nothing, Nothing)
            Φp = Field{Nothing, Nothing, Nothing}(grid)
            set!(Φp, 2x★ + 3y★ + 4z★)
            @test Field(ϕp) ≈ Φp

            # a staggered operand keeps its own horizontal location
            ψ = XFaceField(grid)
            set!(ψ, (x, y, z) -> x + z)
            ψz = InterpolatedOperation(ψ; z=z★)
            @test location(ψz) == (Face, Center, Nothing)
            Ψz = Field{Face, Center, Nothing}(grid)
            set!(Ψz, (x, y) -> x + z★)
            @test Field(ψz) ≈ Ψz

            # the operand may itself be an AbstractOperation (linear ⇒ interpolation is exact)
            ϕopz = InterpolatedOperation(ϕ + 1; z=z★)
            @test location(ϕopz) == (Center, Center, Nothing)
            @test Field(ϕopz) ≈ Field(Φz + 1)

            # On curvilinear grids the interpolation coordinates are native (λ, φ), not the Cartesian
            # arc length returned by xnode/ynode — an xnode-based kernel would index out of bounds here.
            llg = LatitudeLongitudeGrid(arch, size=(4, 4, 4), longitude=(100, 110), latitude=(20, 30),
                                        z=(0, 1), topology=(Bounded, Bounded, Bounded))
            θ = CenterField(llg)
            set!(θ, (λ, φ, z) -> 2λ + 3φ + 4z)
            ζ★ = znodes(llg, Center())[2]
            θz = InterpolatedOperation(θ; z=ζ★)
            @test location(θz) == (Center, Center, Nothing)
            Θz = Field{Center, Center, Nothing}(llg)
            set!(Θz, (λ, φ) -> 2λ + 3φ + 4ζ★)
            @test Field(θz) ≈ Θz
        end

        @testset "Fidelity of simple binary operations" begin
            @info "  Testing simple binary operations..."
            num1 = Float64(π)
            num2 = Float64(42)
            grid = RectilinearGrid(arch, size=(3, 3, 3), extent=(3, 3, 3))

            u, v, w = VelocityFields(grid)
            T, S = TracerFields((:T, :S), grid)

            for op in (+, *, -, /, atand, atan, mod)
                @test simple_binary_operation(op, u, v, num1, num2)
                @test simple_binary_operation(op, u, w, num1, num2)
                @test simple_binary_operation(op, u, T, num1, num2)
                @test simple_binary_operation(op, T, S, num1, num2)
            end
            @test three_field_addition(u, v, w, num1, num2)

            # Comparison operations
            for op in (>, <, >=, <=)
                @test simple_binary_operation(op, u, v, num1, num2)
                @test simple_binary_operation(op, u, v, num2, num1)
                @test simple_binary_operation(op, T, S, num1, num1) # equal values
            end
        end

        @testset "Derivatives" begin
            @info "  Testing derivatives..."
            grid = RectilinearGrid(arch, size=(3, 3, 3), extent=(3, 3, 3),
                                   topology=(Periodic, Periodic, Periodic))

            u, v, w = VelocityFields(grid)
            T, S = TracerFields((:T, :S), grid)
            for a in (u, v, w, T)
                @test x_derivative(a)
                @test y_derivative(a)
                @test z_derivative(a)
            end

            @test x_derivative_cell(arch)
        end

        @testset "Combined binary operations and derivatives" begin
            @info "  Testing combined binary operations and derivatives..."
            Nx = 3 # Δx=1, xC = 0.5, 1.5, 2.5
            grid = RectilinearGrid(arch, size=(Nx, Nx, Nx), extent=(Nx, Nx, Nx))
            a, b = (Field{Center, Center, Center}(grid) for i in 1:2)

            set!(b, 2)
            set!(a, (x, y, z) -> x < 2 ? 3x : 6)

            #                            0   0.5   1   1.5   2   2.5   3
            # x -▶                  ∘ ~~~|--- * ---|--- * ---|--- * ---|~~~ ∘
            #        i Face:    0        1         2        3          4
            #        i Center:        0         1         2         3         4

            #              a = [    0,       1.5,      4.5,       6,        0    ]
            #              b = [    0,        2,        2,        2,        0    ]
            #          ∂x(a) = [        1.5,       3,       1.5,      -6         ]

            # x -▶                  ∘ ~~~|--- * ---|--- * ---|--- * ---|~~~ ∘
            #        i Face:    0        1         2         3         4
            #        i Center:        0         1         2         3         4

            # ccc: b * ∂x(a) = [             4.5,      4.5      -4.5,            ]
            # fcc: b * ∂x(a) = [        1.5,       6,        3,       -6         ]

            C = Center
            F = Face

            @test times_x_derivative(a, b, (C, C, C), 1, 2, 2, 4.5)
            @test times_x_derivative(a, b, (C, C, C), 2, 2, 2, 4.5)
            @test times_x_derivative(a, b, (C, C, C), 3, 2, 2, -4.5)

            @test times_x_derivative(a, b, (F, C, C), 1, 2, 2, 1.5)
            @test times_x_derivative(a, b, (F, C, C), 2, 2, 2, 6)
            @test times_x_derivative(a, b, (F, C, C), 3, 2, 2, 3)
            @test times_x_derivative(a, b, (F, C, C), 4, 2, 2, -6)
        end

        grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1),
                               topology=(Periodic, Periodic, Bounded))

        buoyancy = SeawaterBuoyancy(gravitational_acceleration = 1,
                                    equation_of_state = LinearEquationOfState(thermal_expansion=1, haline_contraction=1))

        model = NonhydrostaticModel(grid; buoyancy, tracers = (:T, :S))

        @testset "Construction of abstract operations [$A]" begin
            @info "    Testing construction of abstract operations [$A]..."

            u, v, w, T, S = fields(model)

            for ϕ in (u, v, w, T)
                for op in (sin, cos, sqrt, exp, tanh)
                    @test op(ϕ) isa UnaryOperation
                end

                for ∂ in (∂x, ∂y, ∂z)
                    @test ∂(ϕ) isa Derivative
                end

                for ψ in (u, v, w, T, S)
                    @test ψ ^ ϕ isa BinaryOperation
                    @test ψ * ϕ isa BinaryOperation
                    @test ψ + ϕ isa BinaryOperation
                    @test ψ - ϕ isa BinaryOperation
                    @test ψ / ϕ isa BinaryOperation

                    for χ in (u, v, w, T, S)
                        @test ψ * ϕ * χ isa MultiaryOperation
                        @test ψ + ϕ + χ isa MultiaryOperation
                    end
                end

                for metric in (AbstractOperations.Δx,
                               AbstractOperations.Δy,
                               AbstractOperations.Δz,
                               AbstractOperations.Ax,
                               AbstractOperations.Ay,
                               AbstractOperations.Az,
                               AbstractOperations.volume)

                    @test location(metric * ϕ) == location(ϕ)
                end
            end

            @test u ^ 2 isa BinaryOperation
            @test u * 2 isa BinaryOperation
            @test u + 2 isa BinaryOperation
            @test u - 2 isa BinaryOperation
            @test u / 2 isa BinaryOperation

            # Comparison operators produce BinaryOperations
            @test (u > v) isa BinaryOperation
            @test (u < v) isa BinaryOperation
            @test (u >= v) isa BinaryOperation
            @test (u <= v) isa BinaryOperation
            @test (u > 0) isa BinaryOperation
            @test (0 < u) isa BinaryOperation

            # Eltype inference: arithmetic ops return Float64, comparisons return Bool
            @test eltype(u + v) == Float64
            @test eltype(u * v) == Float64
            @test eltype(sin(u)) == Float64
            @test eltype(u + v + w) == Float64
            @test eltype(u > v) == Bool
            @test eltype(u >= 0) == Bool
            @test eltype(0 < u) == Bool
        end

        @testset "BinaryOperations with grid metric operations [$A]" begin
            @info "  Testing BinaryOperations with grid metric operations [$A]"
            lat_lon_grid = LatitudeLongitudeGrid(arch, size=(1, 1, 1), longitude=(0, 1), latitude=(0, 1), z=(0, 1))
            rectilinear_grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(2, 3, 4))

            for LX in (Center, Face)
                for LY in (Center, Face)
                    for LZ in (Center, Face)
                        loc = (LX(), LY(), LZ())
                        f = Field(loc, rectilinear_grid)
                        f .= 1

                        @allowscalar begin
                            # Δx, Δy, Δz = 2, 3, 4
                            # Ax, Ay, Az = 12, 8, 6
                            # volume = 24
                            op = f * AbstractOperations.Δx;     @test op[1, 1, 1] == 2
                            op = f * AbstractOperations.Δy;     @test op[1, 1, 1] == 3
                            op = f * AbstractOperations.Δz;     @test op[1, 1, 1] == 4
                            op = f * AbstractOperations.Ax;     @test op[1, 1, 1] == 12
                            op = f * AbstractOperations.Ay;     @test op[1, 1, 1] == 8
                            op = f * AbstractOperations.Az;     @test op[1, 1, 1] == 6
                            op = f * AbstractOperations.volume; @test op[1, 1, 1] == 24

                            # Here we are really testing that `op` can be called
                            f = Field(loc, lat_lon_grid)
                            op = f * AbstractOperations.Δx;     @test op[1, 1, 1] == 0
                            op = f * AbstractOperations.Δy;     @test op[1, 1, 1] == 0
                            op = f * AbstractOperations.Δz;     @test op[1, 1, 1] == 0
                            op = f * AbstractOperations.Ax;     @test op[1, 1, 1] == 0
                            op = f * AbstractOperations.Ay;     @test op[1, 1, 1] == 0
                            op = f * AbstractOperations.Az;     @test op[1, 1, 1] == 0
                            op = f * AbstractOperations.volume; @test op[1, 1, 1] == 0
                        end
                    end
                end
            end

            grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(4, 4, 4))
            c = CenterField(grid)
            w = ZFaceField(grid)
            set!(c, 1)
            set!(w, 1)

            c_z = Field(c * Operators.z)
            @test c_z.operand isa BinaryOperation
            @test c_z.operand.a isa Field
            @test c_z.operand.b isa KernelFunctionOperation

            w_z = Field(w * Operators.z)
            @test w_z.operand isa BinaryOperation
            @test w_z.operand.a isa Field
            @test w_z.operand.b isa KernelFunctionOperation

            @allowscalar begin
                @test c_z[2, 2, 2] == znode(2, 2, 2, grid, Center(), Center(), Center())
                @test w_z[2, 2, 2] == znode(2, 2, 2, grid, Center(), Center(), Face())
            end

            # Test binary operations with GridMetric and location type tuples (not instances)
            op = *((Center, Center, Center), AbstractOperations.Δx, c)
            @test op isa BinaryOperation
            op = *((Center, Center, Center), c, AbstractOperations.Δx)
            @test op isa BinaryOperation
        end

        @testset "ConditionalOperation from ConditionalOperation [$A]" begin
            @info "  Testing ConditionalOperation constructed from ConditionalOperation [$A]"
            grid = RectilinearGrid(arch, size=(2, 2, 2), extent=(1, 1, 1))
            c = CenterField(grid)
            set!(c, 1)
            cond(i, j, k, grid, c) = @inbounds c[i, j, k] > 0
            co = ConditionalOperation(c; condition=cond, mask=0)
            # Test constructing a new ConditionalOperation from an existing one
            co2 = ConditionalOperation(co; func=abs)
            @test co2 isa ConditionalOperation
            @test co2.operand === c

            # Reducing functions compose with the operation's own function, which is applied once
            set!(c, 3)
            left_half(i, j, k, grid, c) = i == 1
            co = ConditionalOperation(c; condition=left_half, mask=0)
            co2 = ConditionalOperation(c; func=x -> x + 1, condition=left_half, mask=0)

            @test sum(abs2, co) == sum(abs2, c; condition=left_half) == 4 * 9
            @test sum(abs2, co2) == 4 * 16
            @test sum(ConditionalOperation(co2)) == sum(co2) == 4 * 4
        end

        @testset "Indexing of AbstractOperations [$A]" begin

            grid = RectilinearGrid(arch, size=(3, 3, 3), extent=(1, 1, 1))

            test_indices   = [(2:3, :, :), (:, 2:3, :), (:, :, 2:3)]
            face_indices   = [(2:2, :, :), (:, 2:2, :), (:, :, 2:2)]
            center_indices = [(3:3, :, :), (:, 3:3, :), (:, :, 3:3)]

            FaceFields = (XFaceField, YFaceField, ZFaceField)

            for (ti, fi, ci, FaceField) in zip(test_indices, face_indices, center_indices, FaceFields)
                a = CenterField(grid)
                b = CenterField(grid, indices = ti)
                @test indices(a * b)  == ti
                @test indices(sin(b)) == ti

                c = CenterField(grid, indices=ti)
                d = FaceField(grid, indices=ti)
                @test indices(c * d) == fi
                @test indices(d * c) == ci
            end

            a = CenterField(grid, indices = test_indices[1])
            b = XFaceField(grid,  indices = test_indices[2])
            c = YFaceField(grid,  indices = test_indices[3])

            d = Field{Face, Face, Center}(grid, indices = (:, 2:3, 1:2))

            @test indices(a * b * c) == (2:3, 2:3, 2:3)
            @test indices(b * a * c) == (3:3, 2:3, 2:3)
            @test indices(c * a * b) == (2:3, 3:3, 2:3)
            @test indices(a * b * c * d) == (2:3, 2:2, 2:2)
            @test indices(b * c * d * a) == (3:3, 2:2, 2:2)
            @test indices(c * d * a * b) == (2:3, 3:3, 2:2)
            @test indices(d * a * b * c) == (3:3, 3:3, 2:2)
        end

        @testset "Rebuilding an operation gives the same type [$A]" begin
            grid = RectilinearGrid(arch, size=(3, 3, 3), extent=(1, 1, 1))
            u, v, w = VelocityFields(grid)
            c = CenterField(grid)

            # Operations that are compiled for their type are compiled only once
            builders = (() -> sin(c), () -> c * c, () -> 2 * c, () -> c * 2, () -> c + c + c,
                        () -> ∂x(c), () -> ∂x(u), () -> u * v, () -> Integral(c), () -> Average(c * c; dims=3))

            for build in builders
                @test typeof(build()) == typeof(build())
            end
        end

        @testset "Deeply nested operations at a single location [$A]" begin
            grid = RectilinearGrid(arch, size=(3, 3, 3), extent=(1, 1, 1))
            c = CenterField(grid)
            set!(c, 2)

            ν = 3
            ε = Field(ν * ((c^2 + c * c + c) * (c + c) + c / c) - sin(c - c))
            @test all(Array(interior(ε)) .== 123)
        end
    end
end
