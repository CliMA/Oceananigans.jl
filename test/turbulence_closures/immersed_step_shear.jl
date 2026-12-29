using Oceananigans
using Test

using Oceananigans.BuoyancyFormulations: BuoyancyTracer
using Oceananigans.Fields: XFaceField, YFaceField, CenterField
using Oceananigans.Grids: Center, Face, peripheral_node, inactive_node
using Oceananigans.ImmersedBoundaries: PartialCellBottom, mask_immersed_field!
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: shearᶜᶜᶠ, shearᶜᶜᶜ, Riᶜᶜᶠ

@testset "Shear next to immersed steps" begin
    N² = 1e-4
    ∂z_U = 0.02
    c, f = Center(), Face()
    underlying_grid = RectilinearGrid(CPU(), Float64; size=(6, 6, 7),
                                     x=(0, 6), y=(0, 6), z=(-35, 0),
                                     topology=(Bounded, Bounded, Bounded), halo=(3, 3, 3))

    @testset "Flat bottom" begin
        for grid in (underlying_grid, ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(-35.0)))
            u, v, b = XFaceField(grid), YFaceField(grid), CenterField(grid)
            set!(u, 0.5)
            set!(v, 0.5)
            set!(b, (x, y, z) -> N² * z)
            @test shearᶜᶜᶠ(4, 4, 4, grid, u, v) == 0
            @test shearᶜᶜᶜ(4, 4, 4, grid, u, v) == 0
            @test Riᶜᶜᶠ(4, 4, 4, grid, (; u, v), (; b), BuoyancyTracer()) == Inf

            set!(u, (x, y, z) -> ∂z_U * z)
            set!(v, (x, y, z) -> ∂z_U * z)
            @test shearᶜᶜᶠ(4, 4, 4, grid, u, v) ≈ 2 * ∂z_U^2
            @test shearᶜᶜᶜ(4, 4, 4, grid, u, v) ≈ 2 * ∂z_U^2
            @test Riᶜᶜᶠ(4, 4, 4, grid, (; u, v), (; b), BuoyancyTracer()) ≈ N² / (2 * ∂z_U^2)
        end
    end

    for direction in (:x, :y), shallow_first in (true, false)
        @testset "$direction step, shallow_first=$shallow_first" begin
            bottom = [((direction == :x ? i : j) <= 3) == shallow_first ? -20.0 : -35.0
                      for i in 1:6, j in 1:6]
            grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(bottom))
            u, v, b = XFaceField(grid), YFaceField(grid), CenterField(grid)
            normal_velocity = direction == :x ? u : v
            ℓx, ℓy = direction == :x ? (f, c) : (c, f)
            deep_index = shallow_first ? 4 : 3
            i, j = direction == :x ? (deep_index, 4) : (4, deep_index)
            k = 4

            set!(normal_velocity, 0.5)
            set!(b, (x, y, z) -> N² * z)
            mask_immersed_field!(normal_velocity)

            # The lower normal-velocity node is a wall value, not an inactive node.
            @test peripheral_node(4, 4, k-1, grid, ℓx, ℓy, c)
            @test !inactive_node(4, 4, k-1, grid, ℓx, ℓy, c)
            @test !peripheral_node(4, 4, k, grid, ℓx, ℓy, c)
            @test !peripheral_node(i, j, k, grid, c, c, f)
            @test normal_velocity[4, 4, k-1] == 0
            @test normal_velocity[4, 4, k] == 0.5
            @test shearᶜᶜᶠ(i, j, k, grid, u, v) == 0
            @test shearᶜᶜᶜ(i, j, k, grid, u, v) == 0
            @test Riᶜᶜᶠ(i, j, k, grid, (; u, v), (; b), BuoyancyTracer()) == Inf

            # Genuine interior shear survives: at the step only one of the two
            # normal-velocity differences contributes; above the step both do.
            set!(normal_velocity, (x, y, z) -> ∂z_U * z)
            mask_immersed_field!(normal_velocity)
            @test shearᶜᶜᶠ(i, j, k, grid, u, v) ≈ ∂z_U^2 / 2
            # The existing center reconstruction also ignores peripheral tracer faces.
            # Its lower sample lies on the shallow tracer column in the mirrored case.
            expected_center_shear = shallow_first ? 3 * ∂z_U^2 / 4 : ∂z_U^2
            @test shearᶜᶜᶜ(i, j, k, grid, u, v) ≈ expected_center_shear
            @test Riᶜᶜᶠ(i, j, k, grid, (; u, v), (; b), BuoyancyTracer()) ≈ 2 * N² / ∂z_U^2
            @test shearᶜᶜᶠ(i, j, k+1, grid, u, v) ≈ ∂z_U^2
            @test shearᶜᶜᶜ(i, j, k+1, grid, u, v) ≈ ∂z_U^2
        end
    end
end
