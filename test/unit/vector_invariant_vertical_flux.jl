include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: vertical_advection_U, vertical_advection_V, bernoulli_head_U, bernoulli_head_V
using Oceananigans.Operators: Axᶠᶜᶜ, Ayᶜᶠᶜ, Vᶠᶜᶜ, Vᶜᶠᶜ
using Oceananigans.Models.HydrostaticFreeSurfaceModels: compute_w_from_continuity!

# For a uniform u, continuity reduces the vertical advection of u to the cross term of the divergence flux
# minus the same term from the vertical flux. These cancel exactly when both are interpolated with the
# same scheme, so that an inconsistent interpolation appears here as a nonzero tendency.
@testset "WENOVectorInvariant vertical flux cancels the divergence cross term" begin
    grid = RectilinearGrid(CPU(), size=(16, 16, 8), x=(0, 1e6), y=(0, 1e6), z=(-1e4, 0),
                           halo=(6, 6, 6), topology=(Periodic, Periodic, Bounded))

    prng = Random.Xoshiro(44)

    for momentum_advection in (WENOVectorInvariant(), WENOVectorInvariant(order=5))
        model = HydrostaticFreeSurfaceModel(grid; momentum_advection, buoyancy=nothing, tracers=())

        ũ = 10
        ṽ = rand(prng, size(grid)...)
        set!(model, u=ũ, v=ṽ)

        scheme = model.advection.momentum
        U = model.velocities
        Gu = [vertical_advection_U(i, j, k, grid, scheme, U) for i in 1:16, j in 1:16, k in 2:7]

        # The horizontal divergence of the random v is of order 1 / Δy
        @test maximum(abs, Gu) < 1e-10 * ũ * 16 / 1e6

        ṽ = 10
        ũ = rand(prng, size(grid)...)
        set!(model, u=ũ, v=ṽ)
        Gv = [vertical_advection_V(i, j, k, grid, scheme, U) for i in 1:16, j in 1:16, k in 2:7]
        @test maximum(abs, Gv) < 1e-10 * ṽ * 16 / 1e6
    end
end

# For a uniform velocity, the transport divergence reduces to the change of the face areas. The divergence flux
# interpolates that change symmetrically, as the vertical flux interpolates the transport, so the two cancel wherever
# the area changes: here with partial bottom cells whose depth varies within the bottom level, and on the sphere,
# where Ay changes with latitude. The top level is excluded, where the vertical flux vanishes at the free surface.
@testset "WENOVectorInvariant vertical advection of a uniform velocity vanishes where face areas change" begin
    underlying_grid = RectilinearGrid(CPU(), size=(16, 16, 8), x=(0, 1e6), y=(0, 1e6), z=(-1e4, 0),
                                      halo=(7, 7, 7), topology=(Periodic, Periodic, Bounded))

    prng = Random.Xoshiro(45)
    bottom_height = -9000 .- 750 * rand(prng, 16, 16)
    partial_cell_grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(bottom_height))

    sphere = LatitudeLongitudeGrid(CPU(), size=(16, 16, 8), longitude=(0, 360), latitude=(-60, 60), z=(-1e4, 0),
                                   halo=(6, 6, 6))

    for momentum_advection in (WENOVectorInvariant(), WENOVectorInvariant(order=5))
        model = HydrostaticFreeSurfaceModel(partial_cell_grid; momentum_advection, buoyancy=nothing, tracers=())
        scheme = model.advection.momentum
        U = model.velocities

        set!(model, u=10, v=0)
        Gu = [vertical_advection_U(i, j, k, partial_cell_grid, scheme, U) for i in 1:16, j in 1:16, k in 1:7]
        @test maximum(abs, Gu) < 1e-10 * 10 * 16 / 1e6

        set!(model, u=0, v=10)
        Gv = [vertical_advection_V(i, j, k, partial_cell_grid, scheme, U) for i in 1:16, j in 1:16, k in 1:7]
        @test maximum(abs, Gv) < 1e-10 * 10 * 16 / 1e6

        model = HydrostaticFreeSurfaceModel(sphere; momentum_advection, buoyancy=nothing, tracers=())
        scheme = model.advection.momentum
        U = model.velocities

        set!(model, u=0, v=10)
        Gv = [vertical_advection_V(i, j, k, sphere, scheme, U) for i in 1:16, j in 5:12, k in 1:7]
        @test maximum(abs, Gv) < 1e-10 * 10 * 16 / 1e6
    end
end

# Transports from a streamfunction ψ plus a divergent part ∇φ whose vertical sum vanishes, so that w from
# continuity is nonzero in the interior but vanishes at the top and bottom
function three_dimensionally_nondivergent_velocities(grid; seed=5)
    Nx, Ny, Nz = size(grid)
    prng = Random.Xoshiro(seed)
    interior_point(i, j) = 3 ≤ i ≤ Nx - 2 && 3 ≤ j ≤ Ny - 2
    b = randn(prng, Nz)
    b .-= sum(b) / Nz
    ψ = [interior_point(i, j) ? 1e5 * randn(prng) : 0.0 for i in 1:Nx+1, j in 1:Ny+1, k in 1:Nz]
    a = [interior_point(i, j) ? 1e5 * randn(prng) : 0.0 for i in 0:Nx+1, j in 0:Ny+1]
    φ = [a[i, j] * b[k] for i in 1:Nx+2, j in 1:Ny+2, k in 1:Nz]

    u, v, w = XFaceField(grid), YFaceField(grid), ZFaceField(grid)
    set!(u, [(ψ[i, j, k] - ψ[i, j+1, k] + φ[i+1, j+1, k] - φ[i, j+1, k]) / Axᶠᶜᶜ(i, j, k, grid) for i in 1:Nx+1, j in 1:Ny, k in 1:Nz])
    set!(v, [(ψ[i+1, j, k] - ψ[i, j, k] + φ[i+1, j+1, k] - φ[i+1, j, k]) / Ayᶜᶠᶜ(i, j, k, grid) for i in 1:Nx, j in 1:Ny+1, k in 1:Nz])
    fill_halo_regions!((u, v))
    U = (; u, v, w)
    compute_w_from_continuity!(U, grid)
    fill_halo_regions!(w)
    return U
end

function relative_momentum_advection_work(grid, U, Fu, Fv)
    Nx, Ny, Nz = size(grid)
    Wu = [Vᶠᶜᶜ(i, j, k, grid) * U.u[i, j, k] * Fu(i, j, k) for i in 1:Nx+1, j in 1:Ny, k in 1:Nz]
    Wv = [Vᶜᶠᶜ(i, j, k, grid) * U.v[i, j, k] * Fv(i, j, k) for i in 1:Nx, j in 1:Ny+1, k in 1:Nz]
    return (sum(Wu) + sum(Wv)) / (sum(abs, Wu) + sum(abs, Wv))
end

# The energy-conserving vertical advection and kinetic energy gradient exchange energy exactly for any Δz:
# their work cancels for a three-dimensionally nondivergent flow with no flux through the top and bottom
@testset "VectorInvariant vertical advection and kinetic energy gradient conserve energy for any Δz" begin
    topology = (Bounded, Bounded, Bounded)
    uniform = RectilinearGrid(CPU(); size=(16, 16, 4), x=(0, 1e6), y=(0, 1e6), z=(-4000, 0), topology)
    stretched = RectilinearGrid(CPU(); size=(16, 16, 4), x=(0, 1e6), y=(0, 1e6), z=[-4000, -2500, -1200, -400, 0], topology)
    prng = Random.Xoshiro(46)
    bottom_height = -3050 .- 950 * rand(prng, 16, 16)
    partial_cells = ImmersedBoundaryGrid(uniform, PartialCellBottom(bottom_height))
    latitude_longitude = LatitudeLongitudeGrid(CPU(); size=(16, 16, 4), longitude=(0, 24), latitude=(20, 60), z=(-4000, 0), topology)
    latitude_longitude_partial_cells = ImmersedBoundaryGrid(latitude_longitude, PartialCellBottom(bottom_height))

    advection = VectorInvariant()

    for grid in (uniform, stretched, partial_cells, latitude_longitude, latitude_longitude_partial_cells)
        U = three_dimensionally_nondivergent_velocities(grid)
        @test maximum(abs, interior(U.w, :, :, 5)) < 1e-12 * maximum(abs, interior(U.w))

        vertical_and_kinetic_energy_U(i, j, k) = vertical_advection_U(i, j, k, grid, advection, U) + bernoulli_head_U(i, j, k, grid, advection, U.u, U.v)
        vertical_and_kinetic_energy_V(i, j, k) = vertical_advection_V(i, j, k, grid, advection, U) + bernoulli_head_V(i, j, k, grid, advection, U.u, U.v)
        @test abs(relative_momentum_advection_work(grid, U, vertical_and_kinetic_energy_U, vertical_and_kinetic_energy_V)) < 100 * eps(Float64)

        # Each term alone does work, so the cancellation is not trivial
        vertical_U(i, j, k) = vertical_advection_U(i, j, k, grid, advection, U)
        vertical_V(i, j, k) = vertical_advection_V(i, j, k, grid, advection, U)
        @test abs(relative_momentum_advection_work(grid, U, vertical_U, vertical_V)) > 1e-4
    end
end
