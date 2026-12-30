@testset "Adjoint-optimized cubed-sphere spacing" begin
    shell = Oceananigans.OrthogonalSphericalShellGrids
    basis = shell.elliptic_basis(16)
    z = zeros(16, 16)
    z[2, 4] = 0.003
    objective = shell.elliptic_objective(basis, z, 0.014)
    δ = copy(z)
    δ[2, 4] = 1e-6
    value(x) = shell.elliptic_objective(basis, x, 0.014; compute_gradient=false).value
    @test objective.gradient[2, 4] ≈ (value(z + δ) - value(z - δ)) / 2e-6 rtol=1e-4
    spacing = OptimizedEllipticSpacing()
    @test_throws ArgumentError shell.non_uniform_conformal_mapping_coordinates(Float64, 9, 9, spacing)
    @test_throws ArgumentError shell.non_uniform_conformal_mapping_coordinates(Float64, 16, 8, spacing)
    for FT in (Float32, Float64)
        grid = ConformalCubedSphereGrid(CPU(), FT; panel_size=(16, 16, 4), z=(-1, 0), radius=1, spacing)
        panel = getregion(grid, 1)
        mapping = panel.conformal_mapping
        @test size(mapping.ξᶠᵃᵃ) == (17, 33)
        @test mapping.ξᶜᵃᵃ == transpose(mapping.ηᵃᶜᵃ)
        @test eltype(mapping.ξᶠᵃᵃ) == FT
        @test all(diff(mapping.ξᶠᵃᵃ; dims=1) .> 0)
        @test minimum(panel.Δxᶜᶜᵃ[1:16, 1:16]) > 0.06
        area = sum(sum(getregion(grid, r).Azᶜᶜᵃ[1:16, 1:16]) for r in 1:6)
        @test area ≈ 4π rtol=1e-4
    end
end
