include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: EnergyConserving, EnstrophyConserving, horizontal_advection_U, horizontal_advection_V
using Oceananigans.Coriolis: fᶜᶜᵃ, fᶠᶠᵃ, HydrostaticFormulation, TriadScheme, ActiveWeightedEnergyConserving, ActiveWeightedEnstrophyConserving, DualGridScheme
using Oceananigans.Coriolis: OrientedPotential, compute_weights!, compute_coriolis_auxiliary_fields!,
                             energy_conserving_f_flux_xᶠᶜᶜ, energy_conserving_f_flux_yᶜᶠᶜ
using Oceananigans.Coriolis: 𝒯⁺⁺, 𝒯⁻⁺, 𝒯⁺⁻, 𝒯⁻⁻
using Oceananigans.Operators: Ayᶜᶠᶜ, Ayᶠᶜᶜ, Axᶠᶜᶜ, Δxᶠᶜᶜ, Δyᶜᶠᶜ, Vᶠᶜᶜ, Vᶜᶠᶜ, Azᶜᶜᶜ
using Oceananigans.Grids: peripheral_node, inactive_node
using Oceananigans.BoundaryConditions: UPivot, TPivot, FPivot
using Oceananigans.ImmersedBoundaries: PartialCellBottom
using Oceananigans.Models.HydrostaticFreeSurfaceModels: update_zstar_scaling!
using Dates: Second
using Random: Random

#####
##### Helpers
#####

function make_velocity_fields(grid; u_val=0, v_val=0)
    u = Field{Face, Center, Center}(grid)
    v = Field{Center, Face, Center}(grid)
    w = Field{Center, Center, Face}(grid)
    fill!(u, u_val)
    fill!(v, v_val)
    fill!(w, 0)
    fill_halo_regions!((u, v, w))
    return (u=u, v=v, w=w)
end

#####
##### 2. Stencil correctness: uniform velocity on LatLonGrid
#####
##### On a regular-in-longitude LatLonGrid, fᶠᶠᵃ depends only on j.
##### For uniform v, the EnstrophyConserving x-tendency uses
##### ℑyᵃᶜᵃ(fᶠᶠᵃ) = (fᶠᶠᵃ(j) + fᶠᶠᵃ(j+1))/2 as the f-factor.
##### Area-weighted interpolation of v is approximately v on a LatLonGrid.
#####

function test_enstrophy_conserving_uniform_v(FT)
    grid = LatitudeLongitudeGrid(CPU(), FT,
                                 size = (6, 6, 1),
                                 latitude = (44, 46),
                                 longitude = (0, 8),
                                 z = (0, 1))

    coriolis = HydrostaticSphericalCoriolis(FT, scheme=EnstrophyConserving())
    U = make_velocity_fields(grid; v_val=1)

    i, j, k = 3, 3, 1
    result = x_f_cross_U(i, j, k, grid, coriolis, U)
    # f-factor: ℑyᵃᶜᵃ(fᶠᶠᵃ) averages f at the two face latitudes bracketing center j
    f_interp = FT(0.5) * (fᶠᶠᵃ(i, j, k, grid, coriolis) + fᶠᶠᵃ(i, j+1, k, grid, coriolis))
    # area ratio: ℑxyᶠᶜᵃ(Ayᶜᶠ) / Ayᶠᶜ accounts for Ay varying with latitude
    area_ratio = FT(0.5) * (Ayᶜᶠᶜ(i, j, k, grid) + Ayᶜᶠᶜ(i, j+1, k, grid)) / Ayᶠᶜᶜ(i, j, k, grid)
    expected = -f_interp * area_ratio
    @test result ≈ expected
end

function test_enstrophy_conserving_uniform_u(FT)
    grid = LatitudeLongitudeGrid(CPU(), FT,
                                 size = (6, 6, 1),
                                 latitude = (44, 46),
                                 longitude = (0, 8),
                                 z = (0, 1))
    coriolis = HydrostaticSphericalCoriolis(FT, scheme=EnstrophyConserving())
    U = make_velocity_fields(grid; u_val=1)

    i, j, k = 3, 3, 1
    result = y_f_cross_U(i, j, k, grid, coriolis, U)
    # ℑxᶜᵃᵃ(fᶠᶠᵃ) is i-independent on a LatLonGrid, so equals fᶠᶠᵃ at face latitude j
    expected = fᶠᶠᵃ(i, j, k, grid, coriolis)
    @test result ≈ expected
end

#####
##### 3. Active-weighted = plain on flat bottom
#####
##### On a flat-bottom grid, all neighboring velocity nodes are active,
#####

function test_active_weighted_equals_plain_flat_bottom(FT)
    grid = LatitudeLongitudeGrid(CPU(), FT,
                                 size = (8, 8, 1),
                                 latitude = (44, 46),
                                 longitude = (0, 8),
                                 z = (0, 1))

    cor_ens    = HydrostaticSphericalCoriolis(FT, scheme=EnstrophyConserving())
    cor_aw_ens = HydrostaticSphericalCoriolis(FT, scheme=ActiveWeightedEnstrophyConserving())
    cor_ene    = HydrostaticSphericalCoriolis(FT, scheme=EnergyConserving())
    cor_aw_ene = HydrostaticSphericalCoriolis(FT, scheme=ActiveWeightedEnergyConserving())

    U = make_velocity_fields(grid; v_val=1, u_val=0.5)

    i, j, k = 4, 4, 1

    # Enstrophy: plain vs active-weighted
    @test x_f_cross_U(i, j, k, grid, cor_aw_ens, U) ≈ x_f_cross_U(i, j, k, grid, cor_ens, U)
    @test y_f_cross_U(i, j, k, grid, cor_aw_ens, U) ≈ y_f_cross_U(i, j, k, grid, cor_ens, U)

    # Energy: plain vs active-weighted
    @test x_f_cross_U(i, j, k, grid, cor_aw_ene, U) ≈ x_f_cross_U(i, j, k, grid, cor_ene, U)
    @test y_f_cross_U(i, j, k, grid, cor_aw_ene, U) ≈ y_f_cross_U(i, j, k, grid, cor_ene, U)
end

#####
##### 4. EEN triad structure verification
#####
##### Each triad at T-point (i,j) sums 3 of the 4 surrounding f-points,
##### omitting the corner indicated by the superscript sign pattern.
##### On a LatLonGrid, fᶠᶠᵃ depends on j only, so f(i,j) = f(i+1,j).
#####
##### Mapping: 𝒯⁺⁺ omits SW, 𝒯⁻⁺ omits SE, 𝒯⁺⁻ omits NW, 𝒯⁻⁻ omits NE
#####

function test_een_triad_structure(FT)
    grid = LatitudeLongitudeGrid(CPU(), FT,
                                 size = (4, 4, 1),
                                 latitude = (44, 48),
                                 longitude = (0, 4),
                                 z = (0, 1))

    coriolis = HydrostaticSphericalCoriolis(FT, scheme=TriadScheme())

    i, j, k = 2, 2, 1

    # The 4 f-points surrounding T(i,j)
    f_sw = fᶠᶠᵃ(i,   j,   k, grid, coriolis)
    f_se = fᶠᶠᵃ(i+1, j,   k, grid, coriolis)
    f_nw = fᶠᶠᵃ(i,   j+1, k, grid, coriolis)
    f_ne = fᶠᶠᵃ(i+1, j+1, k, grid, coriolis)

    # On LatLonGrid, f is i-independent
    @test f_sw ≈ f_se
    @test f_nw ≈ f_ne

    # Verify triad definitions: each omits one corner
    # 𝒯⁺⁺ omits SW → sums NW + NE + SE
    @test 𝒯⁺⁺(i, j, k, grid, fᶠᶠᵃ, coriolis) ≈ f_nw + f_ne + f_se
    # 𝒯⁻⁺ omits SE → sums SW + NW + NE
    @test 𝒯⁻⁺(i, j, k, grid, fᶠᶠᵃ, coriolis) ≈ f_sw + f_nw + f_ne
    # 𝒯⁺⁻ omits NW → sums NE + SE + SW
    @test 𝒯⁺⁻(i, j, k, grid, fᶠᶠᵃ, coriolis) ≈ f_ne + f_se + f_sw
    # 𝒯⁻⁻ omits NE → sums SE + SW + NW
    @test 𝒯⁻⁻(i, j, k, grid, fᶠᶠᵃ, coriolis) ≈ f_se + f_sw + f_nw

    # For constant f, each triad = 3f. Near the pole f is approximately constant.
    grid_pole = LatitudeLongitudeGrid(CPU(), FT,
                                      size = (4, 4, 1),
                                      latitude = (89, 90),
                                      longitude = (0, 4),
                                      z = (0, 1))

    f_mean = fᶠᶠᵃ(2, 2, 1, grid_pole, coriolis)
    for triad_fn in (𝒯⁺⁺, 𝒯⁻⁺, 𝒯⁺⁻, 𝒯⁻⁻)
        @test abs(triad_fn(2, 2, 1, grid_pole, fᶠᶠᵃ, coriolis) - 3 * f_mean) / abs(3 * f_mean) < 0.01
    end
end

#####
##### 5. Antisymmetry: x_f_cross_U ∝ -fv, y_f_cross_U ∝ +fu
#####

function test_coriolis_antisymmetry(FT, scheme)
    grid = LatitudeLongitudeGrid(CPU(), FT,
                                 size = (8, 8, 1),
                                 latitude = (44, 46),
                                 longitude = (0, 8),
                                 z = (0, 1))
    coriolis = HydrostaticSphericalCoriolis(FT, scheme=scheme)

    i, j, k = 4, 4, 1

    U_v = make_velocity_fields(grid; v_val=1)
    U_u = make_velocity_fields(grid; u_val=1)

    fx = x_f_cross_U(i, j, k, grid, coriolis, U_v)
    fy = y_f_cross_U(i, j, k, grid, coriolis, U_u)

    # Northern hemisphere: f > 0, so x-tendency = -fv < 0, y-tendency = +fu > 0
    @test fx < 0
    @test fy > 0
end

#####
##### 6. Immersed boundary: Jamart wet-point correction
#####
##### We test that:
##### (a) Active-weighted = plain in the ocean interior (far from boundaries)
##### (b) Active-weighted compensates for masked nodes near the coast
#####

using Oceananigans.ImmersedBoundaries: GridFittedBottom

function test_jamart_correction_near_topography(FT)
    grid = LatitudeLongitudeGrid(CPU(), FT,
                                 size = (8, 8, 1),
                                 latitude = (40, 48),
                                 longitude = (0, 8),
                                 z = (-1, 0))

    # Land for φ < 44°, ocean for φ ≥ 44° (j ≤ 4 is land)
    bottom(λ, φ) = φ < 44 ? 0.0 : -1.0
    ib_grid = ImmersedBoundaryGrid(grid, GridFittedBottom(bottom))

    cor_plain = HydrostaticSphericalCoriolis(FT, scheme=EnstrophyConserving())
    cor_aw    = HydrostaticSphericalCoriolis(FT, scheme=ActiveWeightedEnstrophyConserving())

    U = make_velocity_fields(ib_grid; v_val=1)

    # (a) Deep interior: all neighbors active → schemes agree
    i_ocean, j_ocean, k = 4, 7, 1
    @test x_f_cross_U(i_ocean, j_ocean, k, ib_grid, cor_aw, U) ≈
          x_f_cross_U(i_ocean, j_ocean, k, ib_grid, cor_plain, U)

    # (b) Near coast: some v-neighbors are masked → active-weighted compensates
    i_coast, j_coast = 4, 5
    result_aw    = x_f_cross_U(i_coast, j_coast, k, ib_grid, cor_aw, U)
    result_plain = x_f_cross_U(i_coast, j_coast, k, ib_grid, cor_plain, U)

    # Both should be negative (f > 0, v > 0)
    @test result_aw < 0
    @test result_plain < 0

    # Active-weighted has larger magnitude: it divides by active_nodes < 1
    # to compensate for the missing (masked) neighbors
    @test abs(result_aw) >= abs(result_plain) - eps(FT)
end

#####
##### 7. Geostrophic balance test (NEMO CANAL style)
#####
##### A zonal geostrophic jet u(y) with SSH η = -f * u * y/g should remain
##### steady under Coriolis forcing (pressure gradient balances Coriolis).
##### We test that the Coriolis tendency -fv ≈ 0 when v = 0 in geostrophic balance.
#####

function test_geostrophic_balance_steady(FT, arch, scheme)
    grid = LatitudeLongitudeGrid(arch, FT,
                                 size = (8, 8, 1),
                                 latitude = (44, 46),
                                 longitude = (0, 8),
                                 z = (-100, 0),
                                 topology = (Periodic, Bounded, Bounded))

    coriolis = HydrostaticSphericalCoriolis(FT, scheme=scheme)

    model = HydrostaticFreeSurfaceModel(grid; coriolis,
                                          momentum_advection = nothing,
                                          buoyancy = nothing,
                                          tracers = nothing,
                                          closure = nothing)

    # Zonal geostrophic jet: u = U₀, v = 0
    # The free surface adjusts to balance Coriolis
    U₀ = FT(0.1)
    set!(model, u=U₀)

    Ω = coriolis.rotation_rate
    T = 2π / (2Ω * sind(FT(45)))
    Δt = T / 200

    simulation = Simulation(model; Δt, stop_time=10Δt, verbose=false)
    run!(simulation)

    # v should remain small (not excited by Coriolis alone without pressure imbalance)
    vmax = maximum(abs, interior(model.velocities.v))
    @test vmax < U₀ # v should not grow to the scale of u
end

#####
##### 8. Energy conservation under Coriolis
#####
##### Initialize with a Gaussian anticyclonic eddy.
##### Coriolis is a rotation — it should not change total kinetic energy.
##### Run for a few time steps and check KE is within bounds.
#####

function test_coriolis_energy_conservation(FT, arch, scheme)
    grid = LatitudeLongitudeGrid(arch, FT,
                                 size = (16, 16, 1),
                                 latitude = (30, 60),
                                 longitude = (0, 30),
                                 z = (-100, 0),
                                 topology = (Periodic, Bounded, Bounded))

    coriolis = HydrostaticSphericalCoriolis(FT, scheme=scheme)

    model = HydrostaticFreeSurfaceModel(grid; coriolis,
                                              momentum_advection = nothing,
                                              buoyancy = nothing,
                                              tracers = nothing,
                                              closure = nothing)

    # Gaussian anticyclonic eddy initial condition (simplified NEMO VORTEX)
    λ₀, φ₀ = FT(15), FT(45)  # eddy center
    σ = FT(5)                  # eddy width in degrees
    u₀(λ, φ, z) = 0.1 * (φ - φ₀) / σ * exp(-((λ - λ₀)^2 + (φ - φ₀)^2) / (2σ^2))
    v₀(λ, φ, z) = -0.1 * (λ - λ₀) / σ * exp(-((λ - λ₀)^2 + (φ - φ₀)^2) / (2σ^2))
    set!(model, u=u₀, v=v₀)

    u, v, w = model.velocities
    KE_op = @at (Center, Center, Center) (u^2 + v^2) / 2
    KE = Field(KE_op)
    compute!(KE)
    KEᵢ = sum(KE)

    Ω = coriolis.rotation_rate
    T = 2π / (2Ω * sind(FT(45)))
    Δt = T / 100

    simulation = Simulation(model; Δt, stop_time=5Δt, verbose=false)
    run!(simulation)

    compute!(KE)
    KEₑ = sum(KE)

    # Coriolis should not inject or remove energy: geostrophic adjustment converts 0.32% of the
    # kinetic energy to potential energy, whatever the time step
    @test abs(KEₑ - KEᵢ) / abs(KEᵢ) < 0.004
end

#####
##### 9. Inertial oscillation on doubly-periodic f-plane
#####
##### Uniform initial u=u₀, v=0 on a doubly-periodic RectilinearGrid with FPlane.
##### After one inertial period T=2π/f, velocities should return to initial values.
##### Uses doubly-periodic to avoid boundary effects on v-points.
#####

function test_inertial_oscillation(FT, arch, scheme)
    grid = RectilinearGrid(arch, FT,
                           size = (4, 4, 1),
                           x = (0, 1e5),
                           y = (0, 1e5),
                           z = (-100, 0),
                           topology = (Periodic, Periodic, Bounded))

    f₀ = FT(1e-4)
    coriolis = FPlane(FT, f=f₀, scheme=scheme)

    model = HydrostaticFreeSurfaceModel(grid; coriolis,
                                        momentum_advection = nothing,
                                        buoyancy = nothing,
                                        tracers = nothing,
                                        closure = nothing)

    u₀ = FT(0.1)
    set!(model, u=u₀)

    T = 2π / f₀
    Δt = T / 400
    simulation = Simulation(model; Δt, stop_time=T, verbose=false)
    run!(simulation)

    CUDA.@allowscalar uₑ = model.velocities.u[2, 2, 1]
    CUDA.@allowscalar vₑ = model.velocities.v[2, 2, 1]

    @test abs(uₑ - u₀) / u₀ < 0.01
    @test abs(vₑ) / u₀ < 0.01
end

#####
##### C-D scheme: the 2Δx meridional velocity, invisible to the averaged C-grid Coriolis, oscillates inertially
#####

# SSPRungeKutta3 does not support ImplicitFreeSurface
dual_grid_free_surface(timestepper) = timestepper == :SSPRungeKutta3 ? ExplicitFreeSurface() : ImplicitFreeSurface()

function test_dual_grid_scheme_inertial_oscillations(FT, arch, timestepper)
    grid = RectilinearGrid(arch, FT, size=(8, 4, 1), x=(0, 8e4), y=(0, 4e4), z=(-100, 0), topology=(Periodic, Periodic, Bounded))

    f₀ = FT(1e-4)
    T = 2π / f₀
    Δt = T / 400

    model = HydrostaticFreeSurfaceModel(grid; coriolis=FPlane(FT, f=f₀, scheme=DualGridScheme(grid)), timestepper, free_surface=dual_grid_free_surface(timestepper),
                                        momentum_advection=nothing, buoyancy=nothing, tracers=nothing, closure=nothing)

    v₀ = FT(0.1)
    set!(model, v=[isodd(i) ? v₀ : -v₀ for i in 1:8, j in 1:4, k in 1:1])
    run!(Simulation(model; Δt, stop_time=T/4, verbose=false))
    @test maximum(abs, interior(model.velocities.v)) / v₀ < 0.01

    model = HydrostaticFreeSurfaceModel(grid; coriolis=FPlane(FT, f=f₀, scheme=DualGridScheme(grid)), timestepper, free_surface=dual_grid_free_surface(timestepper),
                                        momentum_advection=nothing, buoyancy=nothing, tracers=nothing, closure=nothing)

    u₀ = FT(0.1)
    set!(model, u=u₀)
    run!(Simulation(model; Δt, stop_time=T/4, verbose=false))
    @test maximum(abs, interior(model.velocities.u)) / u₀ < 0.01
    @test all(v -> abs(v + u₀) / u₀ < 0.01, Array(interior(model.velocities.v)))
end

function test_dual_grid_scheme_checkpoint_restart(FT, arch, timestepper)
    grid = RectilinearGrid(arch, FT, size=(8, 4, 1), x=(0, 8e4), y=(0, 4e4), z=(-100, 0), topology=(Periodic, Periodic, Bounded))
    dir = mktempdir()
    prefix = "dual_grid_scheme_$(timestepper)_$FT"
    checkpoint_iteration = 5
    stop_iteration = 2checkpoint_iteration

    function dual_grid_simulation()
        model = HydrostaticFreeSurfaceModel(grid; coriolis=FPlane(FT, f=1e-4, scheme=DualGridScheme(grid)), timestepper, free_surface=dual_grid_free_surface(timestepper),
                                            momentum_advection=nothing, buoyancy=nothing, tracers=nothing, closure=nothing)
        set!(model, u=(x, y, z) -> sin(2π * x / 8e4) / 10, v=(x, y, z) -> cos(2π * y / 4e4) / 10)
        simulation = Simulation(model; Δt=100, stop_iteration, verbose=false)
        simulation.output_writers[:checkpointer] = Checkpointer(model; schedule=IterationInterval(checkpoint_iteration), dir, prefix, cleanup=false)
        return simulation
    end

    uninterrupted = dual_grid_simulation()
    run!(uninterrupted)

    restarted = dual_grid_simulation()
    checkpoint_filepath = joinpath(dir, "$(prefix)_iteration$(checkpoint_iteration).jld2")
    pickup_log = (:info, Regex("^Picking up simulation from checkpoint file \\Q$(checkpoint_filepath)\\E; last modified \\(UTC\\): "))
    @test_logs pickup_log run!(restarted, pickup=checkpoint_iteration)

    @test Array(interior(restarted.model.velocities.u)) == Array(interior(uninterrupted.model.velocities.u))
    @test Array(interior(restarted.model.velocities.v)) == Array(interior(uninterrupted.model.velocities.v))

    rm(dir; recursive=true)
end

#####
##### 10. Coriolis work with horizontally varying Δz (PartialCellBottom)
#####
##### The discrete Coriolis work Σ Δx Aˣ u (f × u)ˣ + Σ Δy Aʸ v (f × u)ʸ should vanish for any u, v,
##### and so should the work of the VectorInvariant vorticity term (ζ × u).
##### With a single level over a PartialCellBottom, Δz varies by orders of magnitude between neighbors.
##### The stretched latitude grid has Az ≠ Δx Δy, so the weights Δx Aˣ and V differ there.
#####

function partial_cell_grid(underlying_grid; seed=1234)
    Nx, Ny, _ = size(underlying_grid)
    FT = eltype(underlying_grid)
    H = FT(4000)
    Random.seed!(seed)
    depths = H .* (FT(0.002) .+ FT(0.998) .* rand(FT, Nx, Ny))
    depths[1:2, 1:2] .= 0 # some land
    return ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(-depths; minimum_fractional_cell_height=FT(1e-3)))
end

function random_masked_velocities(grid; seed=42)
    Random.seed!(seed)
    FT = eltype(grid)
    U = make_velocity_fields(grid)
    for (velocity, location) in ((U.u, (Face(), Center(), Center())), (U.v, (Center(), Face(), Center())))
        Nx, Ny, Nz = size(velocity)
        data = [peripheral_node(i, j, k, grid, location...) ? zero(FT) : randn(FT) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
        set!(velocity, data)
    end
    fill_halo_regions!((U.u, U.v))
    return U
end

function relative_work(grid, U, Fu, Fv)
    Nx, Ny, _ = size(grid)
    work = zero(eltype(grid))
    scale = zero(eltype(grid))
    for j in 1:Ny, i in 1:Nx
        Wu = Δxᶠᶜᶜ(i, j, 1, grid) * Axᶠᶜᶜ(i, j, 1, grid) * U.u[i, j, 1] * Fu(i, j)
        Wv = Δyᶜᶠᶜ(i, j, 1, grid) * Ayᶜᶠᶜ(i, j, 1, grid) * U.v[i, j, 1] * Fv(i, j)
        work += Wu + Wv
        scale += abs(Wu) + abs(Wv)
    end
    return abs(work) / scale
end

relative_coriolis_work(grid, coriolis, U) = relative_work(grid, U, (i, j) -> x_f_cross_U(i, j, 1, grid, coriolis, U),
                                                                   (i, j) -> y_f_cross_U(i, j, 1, grid, coriolis, U))

relative_vorticity_work(grid, advection, U) = relative_work(grid, U, (i, j) -> horizontal_advection_U(i, j, 1, grid, advection, U.u, U.v),
                                                                     (i, j) -> horizontal_advection_V(i, j, 1, grid, advection, U.u, U.v))

function test_coriolis_work_with_partial_cells(FT)
    rectilinear = RectilinearGrid(CPU(), FT; size=(16, 12, 1), halo=(3, 3, 3), x=(0, 1e6), y=(0, 1e6), z=(-4000, 0),
                                  topology=(Periodic, Periodic, Bounded))

    latlon = LatitudeLongitudeGrid(CPU(), FT; size=(16, 12, 1), halo=(3, 3, 3), longitude=(0, 360), latitude=(-60, 60),
                                   z=(-4000, 0))

    stretched_latitude = [-60 + 120 * (j / 12)^(3/2) for j in 0:12]
    stretched_latlon = LatitudeLongitudeGrid(CPU(), FT; size=(16, 12, 1), halo=(3, 3, 3), longitude=(0, 360),
                                             latitude=stretched_latitude, z=(-4000, 0))

    for (underlying_grid, coriolis) in ((rectilinear, scheme -> FPlane(FT; f=1e-4, scheme)),
                                        (latlon, scheme -> HydrostaticSphericalCoriolis(FT; scheme)),
                                        (stretched_latlon, scheme -> HydrostaticSphericalCoriolis(FT; scheme)))
        grid = partial_cell_grid(underlying_grid)
        U = random_masked_velocities(grid)

        # Exact up to roundoff for EnergyConserving, which uses the thickness-weighted flux on partial cells
        @test relative_coriolis_work(grid, coriolis(EnergyConserving()), U) < 100 * eps(FT)

        # Exact for TriadScheme too, whose triads use q = f / h on partial cells
        @test relative_coriolis_work(grid, coriolis(TriadScheme()), U) < 100 * eps(FT)

        # Not for EnstrophyConserving, whose work vanishes only for uniform Δz
        @test relative_coriolis_work(grid, coriolis(EnstrophyConserving()), U) > 1e-3

        # The VectorInvariant vorticity term uses the same flux with q = ζ / h
        @test relative_vorticity_work(grid, VectorInvariant(vorticity_scheme=EnergyConserving()), U) < 100 * eps(FT)
    end
end

# With z-star, Δz = σ Δr varies horizontally with the free surface, even without partial cells
function zstar_grid(underlying_grid; seed=1234)
    Nx, Ny, Nz = size(underlying_grid)
    FT = eltype(underlying_grid)
    bottom_height = fill(FT(-4000), Nx, Ny)
    bottom_height[1:2, 1:2] .= 0 # some land
    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom_height))
    Random.seed!(seed)
    η = ZFaceField(grid; indices=(:, :, Nz+1))
    set!(η, FT(3000) .* (rand(FT, Nx, Ny) .- FT(0.5)))
    fill_halo_regions!(η)
    update_zstar_scaling!(grid, η)
    return grid
end

function test_coriolis_work_with_zstar(FT)
    z = MutableVerticalDiscretization((-4000, 0))
    rectilinear = RectilinearGrid(CPU(), FT; size=(16, 12, 1), halo=(3, 3, 3), x=(0, 1e6), y=(0, 1e6), z,
                                  topology=(Periodic, Periodic, Bounded))

    latlon = LatitudeLongitudeGrid(CPU(), FT; size=(16, 12, 1), halo=(3, 3, 3), longitude=(0, 360), latitude=(-60, 60), z)

    for (underlying_grid, coriolis) in ((rectilinear, scheme -> FPlane(FT; f=1e-4, scheme)),
                                        (latlon, scheme -> HydrostaticSphericalCoriolis(FT; scheme)))
        grid = zstar_grid(underlying_grid)
        U = random_masked_velocities(grid)

        @test relative_coriolis_work(grid, coriolis(EnergyConserving()), U) < 100 * eps(FT)
        @test relative_coriolis_work(grid, coriolis(TriadScheme()), U) < 100 * eps(FT)
        @test relative_coriolis_work(grid, coriolis(EnstrophyConserving()), U) > 1e-3
        @test relative_vorticity_work(grid, VectorInvariant(vorticity_scheme=EnergyConserving()), U) < 100 * eps(FT)
    end
end

#####
##### 11. With uniform Δz, EnergyConserving and TriadScheme on a PartialCellBottom grid match the GridFittedBottom grid
#####

function test_partial_cell_energy_conserving_uniform_Δz(FT)
    underlying_grid = LatitudeLongitudeGrid(CPU(), FT; size=(8, 8, 2), latitude=(30, 60), longitude=(0, 30), z=(-100, 0))
    Nx, Ny, _ = size(underlying_grid)
    bottom_height = fill(FT(-200), Nx, Ny)
    bottom_height[1:3, 1:2] .= 0 # some land

    grid_fitted_grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom_height))
    partial_cell_grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(bottom_height))

    U_grid_fitted = random_masked_velocities(grid_fitted_grid)
    U_partial_cell = random_masked_velocities(partial_cell_grid)

    for scheme in (EnergyConserving(), TriadScheme()), j in 1:Ny, i in 1:Nx
        coriolis = HydrostaticSphericalCoriolis(FT; scheme)
        # Wall-normal velocities are not stepped, and TriadScheme uses corners outside the domain there
        peripheral_node(i, j, 1, grid_fitted_grid, Face(), Center(), Center()) ||
            @test x_f_cross_U(i, j, 1, partial_cell_grid, coriolis, U_partial_cell) ≈ x_f_cross_U(i, j, 1, grid_fitted_grid, coriolis, U_grid_fitted)
        peripheral_node(i, j, 1, grid_fitted_grid, Center(), Face(), Center()) ||
            @test y_f_cross_U(i, j, 1, partial_cell_grid, coriolis, U_partial_cell) ≈ y_f_cross_U(i, j, 1, grid_fitted_grid, coriolis, U_grid_fitted)
    end
end

#####
##### 12. Spurious growing mode with a single-level PartialCellBottom (issue #6397)
#####
##### Unforced, inviscid, f-plane, explicit free surface, random initial velocities over random depths
##### from 8 m to 4000 m. With EnstrophyConserving the energy grows exponentially; with EnergyConserving,
##### which uses the thickness-weighted flux on partial cells, it does not grow. Nor does it with
##### VectorInvariant momentum advection, whose vorticity term uses the same flux.
#####

function total_energy(model)
    grid = model.grid
    g = model.free_surface.gravitational_acceleration
    u, v = interior(model.velocities.u), interior(model.velocities.v)
    η = interior(model.free_surface.displacement)
    Nx, Ny, _ = size(grid)
    return sum(Vᶠᶜᶜ(i, j, 1, grid) * u[i, j, 1]^2 / 2 +
               Vᶜᶠᶜ(i, j, 1, grid) * v[i, j, 1]^2 / 2 +
               g * Azᶜᶜᶜ(i, j, 1, grid) * η[i, j, 1]^2 / 2 for i in 1:Nx, j in 1:Ny)
end

function energy_growth_with_partial_cells(scheme, timestepper; N=24, steps=500, Δt=600, amplitude=0.05,
                                          gravitational_acceleration=0.01, momentum_advection=nothing)
    underlying_grid = RectilinearGrid(CPU(); size=(N, N, 1), halo=(3, 3, 3), x=(0, 1e6), y=(0, 1e6), z=(-4000, 0),
                                      topology=(Periodic, Periodic, Bounded))

    grid = partial_cell_grid(underlying_grid)

    model = HydrostaticFreeSurfaceModel(grid; timestepper, coriolis = FPlane(; f=1e-4, scheme),
                                        free_surface = ExplicitFreeSurface(; gravitational_acceleration),
                                        momentum_advection, buoyancy = nothing, tracers = nothing, closure = nothing)

    Random.seed!(1)
    set!(model, u = amplitude .* randn(N, N, 1), v = amplitude .* randn(N, N, 1))
    E₀ = total_energy(model)
    run!(Simulation(model; Δt, stop_iteration=steps, verbose=false))

    return total_energy(model) / E₀
end


#####
##### OrientedPotential: energy-neutral increment, potential-vorticity consistency, no null modes
#####

@inline function coriolis_pressure_increment_work_u(i, j, k, grid, coriolis, U)
    increment = - x_f_cross_U(i, j, k, grid, coriolis, U) - energy_conserving_f_flux_xᶠᶜᶜ(i, j, k, grid, coriolis, U[2])
    return ifelse(peripheral_node(i, j, k, grid, Face(), Center(), Center()), zero(grid), Vᶠᶜᶜ(i, j, k, grid) * U[1][i, j, k] * increment)
end

@inline function coriolis_pressure_increment_work_v(i, j, k, grid, coriolis, U)
    increment = - y_f_cross_U(i, j, k, grid, coriolis, U) + energy_conserving_f_flux_yᶜᶠᶜ(i, j, k, grid, coriolis, U[1])
    return ifelse(peripheral_node(i, j, k, grid, Center(), Face(), Center()), zero(grid), Vᶜᶠᶜ(i, j, k, grid) * U[2][i, j, k] * increment)
end

function prescribe_orientation!(scheme, Dx, Dy)
    set!(scheme.orientation.x, Dx)
    set!(scheme.orientation.y, Dy)
    compute_weights!(scheme)
    return nothing
end

# The increment does no work on any velocity, with land, z⋆ thicknesses and a spatially varying orientation
function test_coriolis_pressure_energy_neutrality(FT, arch)
    Random.seed!(1)
    underlying_grid = LatitudeLongitudeGrid(arch, FT; size = (16, 12, 3), longitude = (0, 64), latitude = (10, 58),
                                            z = MutableVerticalDiscretization([-300, -200, -100, 0]))
    bottom = Array(-300 .+ 250 .* (rand(16, 12) .< 0.2))
    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(on_architecture(arch, FT.(bottom))))
    scheme = OrientedPotential(grid)
    model = HydrostaticFreeSurfaceModel(grid; coriolis = HydrostaticSphericalCoriolis(FT; scheme), buoyancy = BuoyancyTracer(),
                                        tracers = :b, vertical_coordinate = ZStarCoordinate(), momentum_advection = nothing,
                                        free_surface = ExplicitFreeSurface())
    set!(model, u = (λ, φ, z) -> randn(), v = (λ, φ, z) -> randn(), b = (λ, φ, z) -> 1e-3 * (z + randn()) + 1e-2 * cospi((φ - 10) / 24),
                η = (λ, φ, z) -> randn())
    update_state!(model)
    Dx = interior(scheme.orientation.x)
    @test minimum(Dx) < 0 < maximum(Dx)
    Wu = Field(KernelFunctionOperation{Face, Center, Center}(coriolis_pressure_increment_work_u, grid, model.coriolis, model.velocities))
    Wv = Field(KernelFunctionOperation{Center, Face, Center}(coriolis_pressure_increment_work_v, grid, model.coriolis, model.velocities))
    compute!(Wu); compute!(Wv)
    work = sum(Wu) + sum(Wv)
    scale = sum(abs, Wu) + sum(abs, Wv)
    @test scale > 0
    @test abs(work) / scale < 100 * eps(FT)
    return nothing
end

# The increment does no work across the fold of a tripolar grid, with open ocean on the fold. The points on the fold are stored twice.
function test_coriolis_pressure_energy_neutrality_across_fold(FT, arch, fold_topology, pivot)
    Random.seed!(5)
    distance(λ, φ, λ₀) = max(abs(mod(λ - λ₀ + 180, 360) - 180) * cosd(φ), abs(φ - 55))
    islands(λ, φ) = min(distance(λ, φ, 70), distance(λ, φ, 250)) < 8 || φ < -70 ? 100 : -1000 + 500 * sind(3λ) * cosd(φ)
    grid = ImmersedBoundaryGrid(TripolarGrid(arch, FT; size = (40, 30, 2), z = (-1500, 0), halo = (4, 4, 4), fold_topology, pivot), GridFittedBottom(islands))
    scheme = OrientedPotential(grid; schedule = nothing)
    model = HydrostaticFreeSurfaceModel(grid; coriolis = HydrostaticSphericalCoriolis(FT; scheme), buoyancy = nothing, tracers = (),
                                        momentum_advection = nothing, free_surface = ExplicitFreeSurface())
    prescribe_orientation!(scheme, rand((-1, 1), 40, 30, 1), rand((-1, 1), 40, 30, 1))
    set!(model, u = (λ, φ, z) -> randn(), v = (λ, φ, z) -> randn())
    fill_halo_regions!(model.velocities)
    compute_coriolis_auxiliary_fields!(model.coriolis, model)
    Wu = Field(KernelFunctionOperation{Face, Center, Center}(coriolis_pressure_increment_work_u, grid, model.coriolis, model.velocities))
    Wv = Field(KernelFunctionOperation{Center, Face, Center}(coriolis_pressure_increment_work_v, grid, model.coriolis, model.velocities))
    compute!(Wu); compute!(Wv)
    Wu, Wv = Array(interior(Wu)), Array(interior(Wv))
    on_fold = fold_topology === CenterFolded ? Wu : Wv
    on_fold[:, end, :] ./= 2
    @test sum(abs, on_fold[:, end, :]) > 0
    @test abs(sum(Wu) + sum(Wv)) < 100 * eps(FT) * (sum(abs, Wu) + sum(abs, Wv))
    return nothing
end

# The pattern v = (-1)ⁱ, invisible to the four-point average, has a Coriolis tendency, and the Coriolis tendency of a
# nondivergent flow has no circulation
function test_coriolis_pressure_null_mode_and_circulation(FT, arch)
    grid = RectilinearGrid(arch, FT; size = (8, 8, 1), x = (0, 8), y = (0, 8), z = (0, 1), topology = (Periodic, Periodic, Bounded))
    oriented_scheme = OrientedPotential(grid)
    prescribe_orientation!(oriented_scheme, 1, -1)
    for (scheme, coupled) in ((EnergyConserving(), false), (oriented_scheme, true))
        model = HydrostaticFreeSurfaceModel(grid; coriolis = FPlane(FT; f = 1, scheme), momentum_advection = nothing,
                                            buoyancy = nothing, tracers = (), free_surface = ExplicitFreeSurface())
        set!(model, v = (x, y, z) -> cospi(x - 1/2))
        update_state!(model)
        tendency = Field(KernelFunctionOperation{Face, Center, Center}(x_f_cross_U, grid, model.coriolis, model.velocities))
        compute!(tendency)
        @test (maximum(abs, tendency) > 0.5) == coupled

        Random.seed!(2)
        ψ = Field{Face, Face, Center}(grid)
        set!(ψ, randn(8, 8, 1))
        fill_halo_regions!(ψ)
        set!(model, u = - ∂y(ψ), v = ∂x(ψ))
        update_state!(model)
        Gu = Field(KernelFunctionOperation{Face, Center, Center}(x_f_cross_U, grid, model.coriolis, model.velocities))
        Gv = Field(KernelFunctionOperation{Center, Face, Center}(y_f_cross_U, grid, model.coriolis, model.velocities))
        compute!(Gu); compute!(Gv)
        circulation = Field(∂x(Gv) - ∂y(Gu))
        vorticity = Field(∂x(model.velocities.v) - ∂y(model.velocities.u))
        @test maximum(abs, circulation) < 100 * eps(FT) * maximum(abs, vorticity)
    end
    return nothing
end

# The grid-scale velocities rotate at f on square cells, and no velocity rotates faster than f, also while the orientation moves
# between two signs: the operator is normal, so that the norm of its repeated application to a random velocity converges to the
# fastest rotation from below
function test_coriolis_pressure_rotation_rate(FT, arch)
    grid = RectilinearGrid(arch, FT; size = (16, 16, 1), x = (0, 16), y = (0, 16), z = (0, 1), topology = (Periodic, Periodic, Bounded))
    for Dx in (1, -1, 1/3), Dy in (1, -1, -2/3)
        scheme = OrientedPotential(grid)
        prescribe_orientation!(scheme, Dx, Dy)
        model = HydrostaticFreeSurfaceModel(grid; coriolis = FPlane(FT; f = 1, scheme), momentum_advection = nothing,
                                            buoyancy = nothing, tracers = (), free_surface = ExplicitFreeSurface())
        Gu = Field(KernelFunctionOperation{Face, Center, Center}(x_f_cross_U, grid, model.coriolis, model.velocities))
        Gv = Field(KernelFunctionOperation{Center, Face, Center}(y_f_cross_U, grid, model.coriolis, model.velocities))

        function rotation_rate(u, v)
            set!(model; u, v)
            update_state!(model)
            compute!(Gu); compute!(Gv)
            u′, v′ = Array(interior(Gu)), Array(interior(Gv))
            return u′, v′, sqrt((sum(abs2, u′) + sum(abs2, v′)) / (sum(abs2, u) + sum(abs2, v)))
        end

        stripes_x = FT[(-1)^i for i in 1:16, j in 1:16, k in 1:1]
        stripes_y = FT[(-1)^j for i in 1:16, j in 1:16, k in 1:1]
        for (u, v) in ((zero(stripes_x), stripes_x), (stripes_y, zero(stripes_y)), (stripes_x .* stripes_y, zero(stripes_x)))
            abs(Dx) == abs(Dy) == 1 && @test rotation_rate(u, v)[3] ≈ 1
        end

        Random.seed!(3)
        u, v = randn(FT, 16, 16, 1), randn(FT, 16, 16, 1)
        for _ in 1:20
            u, v, rate = rotation_rate(u, v)
            @test rate < 1 + 100 * eps(FT)
        end
    end
    return nothing
end

# The signs are those of the thermal-wind shear between the surface and the bottom
function test_coriolis_pressure_orientation(FT, arch)
    grid = RectilinearGrid(arch, FT; size = (8, 8, 4), x = (0, 8e5), y = (0, 8e5), z = (-1000, 0), topology = (Bounded, Bounded, Bounded))
    for f in (1e-4, -1e-4), U in (1, -1), V in (1, -1)
        model = HydrostaticFreeSurfaceModel(grid; coriolis = FPlane(FT; f, scheme = OrientedPotential(grid)), momentum_advection = nothing,
                                            buoyancy = BuoyancyTracer(), tracers = :b, free_surface = ExplicitFreeSurface())
        set!(model, b = (x, y, z) -> 1e-5 * z + 1e-4 * f * (V * x - U * y))
        update_state!(model)
        Dx, Dy = model.coriolis.scheme.orientation
        @test all(Array(interior(Dx)) .== U)
        @test all(Array(interior(Dy)) .== V)
    end
    return nothing
end

# The orientation moves to new signs as S + (D(tᵤ) - S) exp(-(t - tᵤ) / τ), without a jump at the updates, and the weights follow it
function test_coriolis_pressure_orientation_adjustment(FT, arch)
    grid = RectilinearGrid(arch, FT; size = (8, 8, 4), x = (0, 8e5), y = (0, 8e5), z = (-1000, 0), topology = (Periodic, Bounded, Bounded))
    τ = 1000
    scheme = OrientedPotential(grid; schedule = TimeInterval(500), adjustment_time = τ)
    model = HydrostaticFreeSurfaceModel(grid; coriolis = FPlane(FT; f = 1e-4, scheme), momentum_advection = nothing, buoyancy = BuoyancyTracer(),
                                        tracers = :b, free_surface = ExplicitFreeSurface(gravitational_acceleration = 1))
    front(x, y, z) = 1e-9 * y * (1 + z / 1000)
    set!(model, b = (x, y, z) -> 1e-5 * z + front(x, y, z))
    @test all(Array(interior(scheme.orientation.x)) .== -1)

    for _ in 1:2
        time_step!(model, 100)
    end
    set!(model, b = (x, y, z) -> 1e-5 * z - front(x, y, z))

    for _ in 3:10
        time_step!(model, 100)
        t = model.clock.time
        expected = t < 500 ? -1 : 1 - 2 * exp(- (t - 500) / τ)
        Dx = Array(interior(scheme.orientation.x))
        @test all(isapprox.(Dx, expected, rtol = sqrt(eps(FT))))
        @test all(Array(interior(scheme.orientation.y)) .== 1)
        @test Array(interior(scheme.weights.αx)) ≈ Dx ./ 256
    end
    return nothing
end

# A state saved without the time of an update keeps its orientation after the restore, also when the model was set with another
# state, and the orientation moves from it to the new signs without a jump
function test_coriolis_pressure_restore_without_update_time(FT, arch)
    grid = RectilinearGrid(arch, FT; size = (8, 8, 4), x = (0, 8e5), y = (0, 8e5), z = (-1000, 0), topology = (Periodic, Bounded, Bounded))
    τ = 1000
    saved = OrientedPotential(grid; schedule = nothing)
    prescribe_orientation!(saved, 1, 1)
    scheme = OrientedPotential(grid; schedule = TimeInterval(500), adjustment_time = τ)
    model = HydrostaticFreeSurfaceModel(grid; coriolis = FPlane(FT; f = 1e-4, scheme), momentum_advection = nothing, buoyancy = BuoyancyTracer(),
                                        tracers = :b, free_surface = ExplicitFreeSurface(gravitational_acceleration = 1))
    set!(model, b = (x, y, z) -> 1e-5 * z + 1e-9 * y * (1 + z / 1000))
    @test all(Array(interior(scheme.orientation.x)) .== -1)

    Oceananigans.restore_prognostic_state!(model.coriolis, (; orientation = Oceananigans.prognostic_state(saved.orientation)))
    model.clock.iteration = 10
    model.clock.time = 1000
    update_state!(model)
    @test all(Array(interior(scheme.orientation.x)) .== 1)

    time_step!(model, 100)
    @test all(isapprox.(Array(interior(scheme.orientation.x)), -1 + 2 * exp(- 100 / τ), rtol = sqrt(eps(FT))))
    return nothing
end

# The Coriolis term of a velocity that is uniform in depth is uniform in depth, for every orientation: the vertical modes of a
# flat ocean do not exchange energy
function test_coriolis_pressure_vertical_modes(FT, arch)
    Random.seed!(4)
    grid = RectilinearGrid(arch, FT; size = (8, 8, 3), x = (0, 8e5), y = (0, 8e5), z = [-1000, -300, -100, 0], topology = (Periodic, Periodic, Bounded))
    scheme = OrientedPotential(grid)
    model = HydrostaticFreeSurfaceModel(grid; coriolis = FPlane(FT; f = 1e-4, scheme), momentum_advection = nothing,
                                        buoyancy = nothing, tracers = (), free_surface = ExplicitFreeSurface())
    prescribe_orientation!(scheme, rand((-1, 1), 8, 8, 1), rand((-1, 1), 8, 8, 1))
    set!(model, u = repeat(randn(FT, 8, 8), 1, 1, 3), v = repeat(randn(FT, 8, 8), 1, 1, 3))
    update_state!(model)
    for (location, coriolis_term) in (((Face, Center, Center), x_f_cross_U), ((Center, Face, Center), y_f_cross_U))
        tendency = Field(KernelFunctionOperation{location...}(coriolis_term, grid, model.coriolis, model.velocities))
        compute!(tendency)
        G = Array(interior(tendency))
        @test maximum(abs, G .- G[:, :, 1:1]) < 100 * eps(FT) * maximum(abs, G)
    end
    return nothing
end

# The orientation follows the shear also over a sloping bottom, whatever the orientation stored before
function test_coriolis_pressure_orientation_over_topography(FT, arch)
    underlying_grid = RectilinearGrid(arch, FT; size = (8, 8, 4), x = (0, 8e3), y = (0, 8e3), z = (-1000, 0), topology = (Periodic, Bounded, Bounded))
    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom((x, y) -> -1000 + x / 10); active_cells_map = true)
    for initial in (1, -1)
        scheme = OrientedPotential(grid)
        model = HydrostaticFreeSurfaceModel(grid; coriolis = FPlane(FT; f = 1e-4, scheme), momentum_advection = nothing,
                                            buoyancy = BuoyancyTracer(), tracers = :b, free_surface = ExplicitFreeSurface())
        prescribe_orientation!(scheme, initial, initial)
        set!(model, b = (x, y, z) -> 1e-5 * (z + y / 1e3 * (1 + z / 1000)))
        update_state!(model)
        @test all(Array(interior(scheme.orientation.x)) .== -1)
    end
    return nothing
end

# The orientation of the reflection about the equator of a state is the reflection of its orientation: Dˣ is even, Dʸ is odd
function test_coriolis_pressure_mirror_symmetry(FT, arch)
    grid = LatitudeLongitudeGrid(arch, FT; size = (12, 16, 4), longitude = (0, 60), latitude = (-40, 40), z = (-1000, 0))
    model = HydrostaticFreeSurfaceModel(grid; coriolis = HydrostaticSphericalCoriolis(FT; scheme = OrientedPotential(grid)), momentum_advection = nothing,
                                        buoyancy = BuoyancyTracer(), tracers = :b, free_surface = ExplicitFreeSurface())
    set!(model, b = (λ, φ, z) -> 1e-5 * (z + 100 * cosd(φ)^2 * (1 + z / 1000) + 10 * sind(6λ) * cosd(3φ)))
    update_state!(model)
    Dx = Array(interior(model.coriolis.scheme.orientation.x))
    Dy = Array(interior(model.coriolis.scheme.orientation.y))
    return Dx ≈ reverse(Dx, dims = 2) && Dy ≈ -reverse(Dy, dims = 2)
end

# The buoyancy gradient changes sign between the last update of the orientation and the first checkpoint, and the orientation
# moves to the new signs at the second checkpoint
function test_coriolis_pressure_checkpoint_restart(FT, arch)
    grid = RectilinearGrid(arch, FT; size = (8, 8, 4), x = (0, 8e4), y = (0, 8e4), z = (-1000, 0), topology = (Periodic, Bounded, Bounded))
    dir = mktempdir()
    prefix = "coriolis_pressure_$FT"
    front(x, y, z) = 1e-9 * y * (1 + z / 1000)

    function front_simulation()
        scheme = OrientedPotential(grid; schedule = TimeInterval(400), adjustment_time = 300)
        model = HydrostaticFreeSurfaceModel(grid; coriolis = FPlane(FT; f = 1e-4, scheme), momentum_advection = nothing, tracers = :b,
                                            buoyancy = BuoyancyTracer(), free_surface = ExplicitFreeSurface(gravitational_acceleration = 1),
                                            forcing = (; b = (x, y, z, t) -> - front(x, y, z) / 450))
        set!(model, b = (x, y, z) -> 1e-5 * z + front(x, y, z), v = (x, y, z) -> (-1)^round(Int, x / 1e4 - 1/2) * sinpi(y / 8e4) / 10)
        simulation = Simulation(model; Δt = 100, stop_iteration = 15, verbose = false)
        simulation.output_writers[:checkpointer] = Checkpointer(model; schedule = IterationInterval(5), dir, prefix, cleanup = false)
        return simulation
    end

    uninterrupted = front_simulation()
    run!(uninterrupted)
    Dx = Array(interior(uninterrupted.model.coriolis.scheme.orientation.x))
    @test any(D -> 0 < abs(D) < 1, Dx)

    for pickup in (10, 5)
        restarted = front_simulation()
        run!(restarted; pickup)

        schedules = map(simulation -> simulation.model.coriolis.scheme.schedule, (restarted, uninterrupted))
        @test schedules[1].first_actuation_time == schedules[2].first_actuation_time
        @test schedules[1].actuations == schedules[2].actuations > 0
        @test Array(interior(restarted.model.coriolis.scheme.orientation.x)) == Dx
        @test Array(interior(restarted.model.velocities.u)) == Array(interior(uninterrupted.model.velocities.u))
        @test Array(interior(restarted.model.velocities.v)) == Array(interior(uninterrupted.model.velocities.v))
    end

    rm(dir; recursive = true)
end

function test_coriolis_pressure_grid_requirements(FT, arch)
    extent = (x = (0, 1), y = (0, 1), z = (-1, 0))
    @test_throws ArgumentError OrientedPotential(RectilinearGrid(arch, FT; size = (8, 8, 2), halo = (2, 3, 3), extent...))
    @test_throws ArgumentError OrientedPotential(RectilinearGrid(arch, FT; size = (8, 8, 2), halo = (3, 2, 3), extent...))
    @test_throws ArgumentError OrientedPotential(RectilinearGrid(arch, FT; size = (8, 2), x = (0, 1), z = (-1, 0), topology = (Periodic, Flat, Bounded)))
    return nothing
end

# The orientation is updated at the same steps with a clock in dates and with a clock in seconds
function test_coriolis_pressure_date_time_clock(FT, arch)
    grid = RectilinearGrid(arch, FT; size = (8, 8, 4), x = (0, 8e4), y = (0, 8e4), z = (-1000, 0), topology = (Periodic, Bounded, Bounded))
    updates = map(((0.0, 200), (DateTime(2000), Second(200)))) do (time, interval)
        scheme = OrientedPotential(grid; schedule = TimeInterval(interval))
        model = HydrostaticFreeSurfaceModel(grid; clock = Clock(; time), coriolis = FPlane(FT; f = 1e-4, scheme), momentum_advection = nothing,
                                            buoyancy = BuoyancyTracer(), tracers = :b, free_surface = ExplicitFreeSurface(gravitational_acceleration = 1))
        set!(model, b = (x, y, z) -> 1e-5 * z)
        map(1:5) do _
            time_step!(model, 100)
            scheme.schedule.actuations
        end
    end
    @test updates[1] == updates[2]
    @test last(updates[1]) > 0
    return nothing
end

#####
##### 1. Instantiation tests for new scheme types
#####

for arch in archs
    @testset "Coriolis scheme instantiation" begin
        for FT in float_types
            coriolis = SphericalCoriolis(FT, scheme=ActiveWeightedEnstrophyConserving())
            @test coriolis.scheme isa ActiveWeightedEnstrophyConserving

            coriolis = SphericalCoriolis(FT, scheme=ActiveWeightedEnergyConserving())
            @test coriolis.scheme isa ActiveWeightedEnergyConserving

            coriolis = SphericalCoriolis(FT, scheme=TriadScheme())
            @test coriolis.scheme isa TriadScheme

            coriolis = HydrostaticSphericalCoriolis(FT, scheme=ActiveWeightedEnstrophyConserving())
            @test coriolis.scheme isa ActiveWeightedEnstrophyConserving

            coriolis = HydrostaticSphericalCoriolis(FT, scheme=TriadScheme())
            @test coriolis.scheme isa TriadScheme

            # Default scheme for HydrostaticSphericalCoriolis is EnstrophyConserving
            coriolis = HydrostaticSphericalCoriolis(FT)
            @test coriolis.scheme isa EnstrophyConserving
        end
    end

    @testset "Coriolis scheme stencil correctness" begin
        for FT in float_types
            @testset "EnstrophyConserving uniform velocity [$FT]" begin
                test_enstrophy_conserving_uniform_v(FT)
                test_enstrophy_conserving_uniform_u(FT)
            end

            @testset "ActiveWeighted = plain on flat bottom [$FT]" begin
                test_active_weighted_equals_plain_flat_bottom(FT)
            end

            @testset "Immersed boundary Coriolis (Jamart correction)" begin
                test_jamart_correction_near_topography(FT)
            end

            @testset "EEN triad structure [$FT]" begin
                test_een_triad_structure(FT)
            end

            @testset "Coriolis and vorticity work with partial cells [$FT]" begin
                test_coriolis_work_with_partial_cells(FT)
            end

            @testset "Coriolis and vorticity work with z-star [$FT]" begin
                test_coriolis_work_with_zstar(FT)
            end

            @testset "EnergyConserving and TriadScheme on PartialCellBottom with uniform Δz [$FT]" begin
                test_partial_cell_energy_conserving_uniform_Δz(FT)
            end
        end
    end

    for FT in float_types, scheme in (EnstrophyConserving(),
                                      EnergyConserving(),
                                      ActiveWeightedEnstrophyConserving(),
                                      ActiveWeightedEnergyConserving(),
                                      TriadScheme())

        @testset "Antisymmetry [$FT]" begin
            @testset "scheme=$(summary(scheme))" begin
                test_coriolis_antisymmetry(FT, scheme)
            end
        end

        @testset "Geostrophic balance" begin
            @testset "scheme=$(summary(scheme))" begin
                test_geostrophic_balance_steady(FT, arch, scheme)
            end
        end


        @testset "Energy conservation" begin
            @testset "scheme=$(summary(scheme))" begin
                test_coriolis_energy_conservation(FT, arch, scheme)
            end
        end

        @testset "Inertial oscillation (f-plane)" begin
            @testset "scheme=$(summary(scheme))" begin
                test_inertial_oscillation(FT, arch, scheme)
            end
        end
    end

    if arch isa CPU
        for timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3)
            @testset "Spurious growing mode with single-level PartialCellBottom (#6397) [$timestepper]" begin
                @test energy_growth_with_partial_cells(EnstrophyConserving(), timestepper) > 2
                @test energy_growth_with_partial_cells(EnergyConserving(), timestepper) < 1.01
            end

            @testset "No growing mode with VectorInvariant vorticity and single-level PartialCellBottom [$timestepper]" begin
                momentum_advection = VectorInvariant(vorticity_scheme=EnergyConserving())
                @test energy_growth_with_partial_cells(EnergyConserving(), timestepper; momentum_advection,
                                                       gravitational_acceleration=9.81, amplitude=2, Δt=30, steps=4000) < 1
            end
        end
    end

    for FT in float_types
        @testset "OrientedPotential energy neutrality [$FT]" begin
            test_coriolis_pressure_energy_neutrality(FT, arch)
        end

        for (fold_topology, pivot) in ((CenterFolded, UPivot), (CenterFolded, TPivot), (FaceFolded, FPivot))
            @testset "OrientedPotential energy neutrality across the fold [$FT, $pivot]" begin
                test_coriolis_pressure_energy_neutrality_across_fold(FT, arch, fold_topology, pivot)
            end
        end

        @testset "OrientedPotential null mode and circulation [$FT]" begin
            test_coriolis_pressure_null_mode_and_circulation(FT, arch)
        end

        @testset "OrientedPotential rotation rate [$FT]" begin
            test_coriolis_pressure_rotation_rate(FT, arch)
        end

        @testset "OrientedPotential orientation [$FT]" begin
            test_coriolis_pressure_orientation(FT, arch)
        end

        @testset "OrientedPotential orientation adjustment [$FT]" begin
            test_coriolis_pressure_orientation_adjustment(FT, arch)
        end

        @testset "OrientedPotential restore without update time [$FT]" begin
            test_coriolis_pressure_restore_without_update_time(FT, arch)
        end

        @testset "OrientedPotential vertical modes [$FT]" begin
            test_coriolis_pressure_vertical_modes(FT, arch)
        end

        @testset "OrientedPotential orientation over topography [$FT]" begin
            test_coriolis_pressure_orientation_over_topography(FT, arch)
        end

        @testset "OrientedPotential mirror symmetry [$FT]" begin
            @test test_coriolis_pressure_mirror_symmetry(FT, arch)
        end

        @testset "OrientedPotential checkpoint restart [$FT]" begin
            test_coriolis_pressure_checkpoint_restart(FT, arch)
        end

        @testset "OrientedPotential grid requirements [$FT]" begin
            test_coriolis_pressure_grid_requirements(FT, arch)
        end

        @testset "OrientedPotential DateTime clock [$FT]" begin
            test_coriolis_pressure_date_time_clock(FT, arch)
        end
    end

    for FT in float_types, timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3, :SSPRungeKutta3)
        @testset "DualGridScheme inertial oscillations [$FT, $timestepper]" begin
            test_dual_grid_scheme_inertial_oscillations(FT, arch, timestepper)
        end

        @testset "DualGridScheme checkpoint restart [$FT, $timestepper]" begin
            test_dual_grid_scheme_checkpoint_restart(FT, arch, timestepper)
        end
    end
end
