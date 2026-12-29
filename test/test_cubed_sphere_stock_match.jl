using Test, Random
using KernelAbstractions: @kernel, @index
using Oceananigans
using Oceananigans.Advection: materialize_advection, update_momentum_advection!, U_dot_∇u, U_dot_∇v, EnergyConserving
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: CubedSphereVectorInvariant, StockPairing, CornerLocal, CellPairing
using Oceananigans.Utils: getregion, launch!

@kernel function _momentum_advection!(Gu, Gv, grid, scheme, U)
    i, j, k = @index(Global, NTuple)
    @inbounds Gu[i, j, k] = U_dot_∇u(i, j, k, grid, scheme, U)
    @inbounds Gv[i, j, k] = U_dot_∇v(i, j, k, grid, scheme, U)
end

# the momentum advection tendency of the six panels, `(Gu, Gv)` as one array each
function tendencies(grid, momentum_advection, velocities)
    scheme = materialize_advection(momentum_advection, grid)
    update_momentum_advection!(scheme, velocities)
    Gu, Gv = XFaceField(grid), YFaceField(grid)
    for r in 1:6
        U = map(c -> getregion(c, r), velocities)
        g = getregion(grid, r)
        launch!(CPU(), g, :xyz, _momentum_advection!, getregion(Gu, r), getregion(Gv, r), g, getregion(scheme, r), U)
    end
    values(G) = cat((Array(interior(getregion(G, r))) for r in 1:6)...; dims = 4)
    N = size(getregion(grid, 1), 1)
    return values(Gu)[1:N, 1:N, :, :], values(Gv)[1:N, 1:N, :, :]
end

relative(a, b) = maximum(abs, a .- b) / maximum(abs, b)

@testset "CubedSphereVectorInvariant against the stock schemes" begin
    Random.seed!(7)
    N = 16
    grid = ConformalCubedSphereGrid(CPU(), Float64; panel_size = (N, N, 3), z = (-1, 0), radius = 1,
                                    horizontal_direction_halo = 6)
    u, v, w = XFaceField(grid), YFaceField(grid), ZFaceField(grid)
    for r in 1:6, f in (u, v, w)
        data = interior(getregion(f, r))
        data .= randn(size(data))
    end
    fill_halo_regions!((u, v))
    fill_halo_regions!(w)
    velocities = (; u, v, w)

    energy_conserving = VectorInvariant(vorticity_scheme = EnergyConserving())

    @testset "Defaults: $(summary(base))" for base in (VectorInvariant(), energy_conserving, WENOVectorInvariant())
        stock = tendencies(grid, base, velocities)
        wrapped = tendencies(grid, CubedSphereVectorInvariant(base), velocities)
        differences = map(relative, wrapped, stock)
        @info "default wrapper - stock, relative" summary(base) differences
        @test maximum(differences) < 1e-14
    end

    stock = tendencies(grid, energy_conserving, velocities)

    @testset "Shared-vertex operator, stock weights" begin
        # The kinetic energy is left stock: on the cube, the stock one accounts for the angle between the faces
        operator = CubedSphereVectorInvariant(energy_conserving; vortex_weights = StockPairing())
        for (G, S) in zip(tendencies(grid, operator, velocities), stock)
            error = abs.(G .- S) ./ maximum(abs, S)
            inner = 4:N-3
            @test maximum(error[inner, :, :, :]) < 1e-12
            @test maximum(error[:, inner, :, :]) < 1e-12
            @test_broken maximum(error) < 1e-12 # StockPairing does not match stock near the cube vertices
        end
    end

    @testset "Corner-local weights change only the corners" begin
        operator = CubedSphereVectorInvariant(energy_conserving; vortex_weights = CornerLocal(CellPairing(); rings = 1))
        for (G, S) in zip(tendencies(grid, operator, velocities), stock)
            error = abs.(G .- S) ./ maximum(abs, S)
            inner = 4:N-3
            @test maximum(error[inner, :, :, :]) < 1e-12
            @test maximum(error[:, inner, :, :]) < 1e-12
            @test maximum(error) > 1e-6
        end
    end
end
