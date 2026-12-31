include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: div_Uc, materialize_advection, update_advection!, update_flux_limiter!,
                              update_bounds_preserving_limiter!, bounds_preserving_limiter,
                              UnresolvedMinimumWeight, upwind_face_value_z
using Oceananigans.TimeSteppers: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Operators: Vᶜᶜᶜ
using Oceananigans.Models.HydrostaticFreeSurfaceModels: PrescribedVelocityFields
using Oceananigans.MultiRegion: MultiRegionGrid, XPartition, reconstruct_global_field
using Random

function periodic_advection_setup(order, bounds, N)
    grid = RectilinearGrid(CPU(), size=(N, N, N), x=(0, 1), y=(0, 1), z=(0, 1),
                           topology=(Periodic, Periodic, Periodic), halo=(6, 6, 6))

    scheme = materialize_advection(WENO(; order, bounds), grid)

    return grid, scheme, CenterField(grid), (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
end

function advect_forward_euler!(grid, scheme, c, U, N, steps, courant_number)
    ua, va, wa = 1.0, 0.7, -0.3
    set!(U.u, ua)
    set!(U.v, va)
    set!(U.w, wa)
    for field in (c, U.u, U.v, U.w)
        fill_halo_regions!(field)
    end

    Δt = courant_number / N / (abs(ua) + abs(va) + abs(wa))
    tendency = CenterField(grid)
    cᵐⁱⁿ, cᵐᵃˣ = minimum(interior(c)), maximum(interior(c))

    for step in 1:steps
        update_bounds_preserving_limiter!(scheme, grid, c, U, Δt) # a no-op without bounds
        update_flux_limiter!(scheme, grid, c, U, Δt)              # a no-op without the flux limiter
        for k in 1:N, j in 1:N, i in 1:N
            @inbounds tendency[i, j, k] = - div_Uc(i, j, k, grid, scheme, U, c)
        end
        c .= c .+ Δt .* tendency
        fill_halo_regions!(c)
        cᵐⁱⁿ = min(cᵐⁱⁿ, minimum(interior(c)))
        cᵐᵃˣ = max(cᵐᵃˣ, maximum(interior(c)))
    end

    return cᵐⁱⁿ, cᵐᵃˣ
end

# The L1 error of the cell averages of sin²(πx), which touch both bounds of [0, 1], after one period of
# advection at `u = 1` on a periodic unit interval with SSP-RK3 steps at the given Courant number.
cell_averaged_sin²(x, Δx) = 1/2 - (sin(2π * (x + Δx/2)) - sin(2π * (x - Δx/2))) / (4π * Δx)

function one_period_error(N, courant_number; order=5, bounds=(0, 1))
    grid = RectilinearGrid(CPU(), size=N, x=(0, 1), topology=(Periodic, Flat, Flat), halo=6)
    scheme = materialize_advection(WENO(; order, bounds), grid)

    Δx = 1 / N
    c = CenterField(grid)
    set!(c, x -> cell_averaged_sin²(x, Δx))
    c⁰ = copy(interior(c, :, 1, 1))

    U = (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
    set!(U.u, 1)
    fill_halo_regions!(U.u)

    steps = round(Int, 1 / (courant_number * Δx))
    Δt = 1 / steps
    cⁿ = similar(c⁰)
    tendency = similar(c⁰)
    cᵐⁱⁿ, cᵐᵃˣ = extrema(c⁰)

    function forward_euler_stage!()
        fill_halo_regions!(c)
        update_bounds_preserving_limiter!(scheme, grid, c, U, Δt)
        for i in 1:N
            tendency[i] = - div_Uc(i, 1, 1, grid, scheme, U, c)
        end
        interior(c, :, 1, 1) .+= Δt .* tendency
    end

    for step in 1:steps
        cⁿ .= interior(c, :, 1, 1)
        forward_euler_stage!()
        forward_euler_stage!()
        interior(c, :, 1, 1) .= 3/4 .* cⁿ .+ 1/4 .* interior(c, :, 1, 1)
        forward_euler_stage!()
        interior(c, :, 1, 1) .= 1/3 .* cⁿ .+ 2/3 .* interior(c, :, 1, 1)
        cᵐⁱⁿ = min(cᵐⁱⁿ, minimum(interior(c)))
        cᵐᵃˣ = max(cᵐᵃˣ, maximum(interior(c)))
    end

    L1 = sum(abs, interior(c, :, 1, 1) .- c⁰) * Δx
    return L1, cᵐⁱⁿ, cᵐᵃˣ
end

@testset "Bounds-preserving WENO advection" begin
    N = 8

    # These testsets evaluate the `div_Uc` stencil on the host, so they run only in the CPU job
    if child_arch isa CPU
        @testset "Conservation" begin
            for order in (5, 7, 9)
                grid, scheme, c, U = periodic_advection_setup(order, (0, 1), N)

                Random.seed!(1234)
                set!(c, (x, y, z) -> rand())
                set!(U.u, 1)
                set!(U.v, 0.7)
                set!(U.w, -0.3)
                for field in (c, U.u, U.v, U.w)
                    fill_halo_regions!(field)
                end

                update_advection!(scheme, (; grid, velocities=U), c)

                @test abs(sum(div_Uc(i, j, k, grid, scheme, U, c) * Vᶜᶜᶜ(i, j, k, grid)
                              for i in 1:N, j in 1:N, k in 1:N)) < 1e-12
            end
        end

        @testset "Three-dimensional bounds" begin
            sharp_cube(x, y, z) = (0.25 < x < 0.6) && (0.25 < y < 0.6) && (0.25 < z < 0.6) ? 1.0 : 0.0

            for order in (5, 7, 9)
                grid, scheme, c, U = periodic_advection_setup(order, (0, 1), N)
                set!(c, sharp_cube)
                tracer_content = sum(interior(c))

                cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 100, 5//18)

                @test cᵐⁱⁿ ≥ -1e-12
                @test cᵐᵃˣ ≤ 1 + 1e-12
                @test sum(interior(c)) ≈ tracer_content
            end

            # Without the limiter the same setup overshoots, so the bounds above are not vacuous.
            grid, scheme, c, U = periodic_advection_setup(5, nothing, N)
            set!(c, sharp_cube)
            cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 100, 5//18)

            @test cᵐⁱⁿ < -1e-6
        end

        @testset "maximum_cfl" begin
            sharp_cube(x, y, z) = (0.25 < x < 0.6) && (0.25 < y < 0.6) && (0.25 < z < 0.6) ? 1.0 : 0.0
            courant_number = 9//20

            grid, scheme, c, U = periodic_advection_setup(5, BoundsPreservation(0, 1; maximum_cfl=courant_number), N)
            set!(c, sharp_cube)
            cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 100, courant_number)

            @test cᵐⁱⁿ ≥ -1e-12
            @test cᵐᵃˣ ≤ 1 + 1e-12

            grid, scheme, c, U = periodic_advection_setup(5, (0, 1), N)
            set!(c, sharp_cube)
            default_cᵐⁱⁿ, default_cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 100, courant_number)

            @test default_cᵐⁱⁿ < -1e-12 || default_cᵐᵃˣ > 1 + 1e-12
        end

        @testset "Flux limiter" begin
            sharp_cube(x, y, z) = (0.25 < x < 0.6) && (0.25 < y < 0.6) && (0.25 < z < 0.6) ? 1.0 : 0.0
            sharp_hole(x, y, z) = 1 - sharp_cube(x, y, z)
            courant_number = 0.5 # above ω̂₁ = 5//18, where the rescaling alone no longer guarantees the bounds

            # The rescaling alone undershoots below the cube and, symmetrically, overshoots above the hole
            grid, scheme, c, U = periodic_advection_setup(5, (0, 1), N)
            set!(c, sharp_cube)
            cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 50, courant_number)
            @test cᵐⁱⁿ < -1e-6

            grid, scheme, c, U = periodic_advection_setup(5, (0, 1), N)
            set!(c, sharp_hole)
            cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 50, courant_number)
            @test cᵐᵃˣ > 1 + 1e-6

            for initial_condition in (sharp_cube, sharp_hole)
                grid, scheme, c, U = periodic_advection_setup(5, BoundsPreservation(0, 1; flux_limiter=true), N)
                set!(c, initial_condition)
                tracer_content = sum(interior(c))
                cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 50, courant_number)
                @test cᵐⁱⁿ ≥ -1e-12
                @test cᵐᵃˣ ≤ 1 + 1e-12
                @test sum(interior(c)) ≈ tracer_content
            end

            # Without the rescaling θ the flux limiter alone keeps the bounds
            for initial_condition in (sharp_cube, sharp_hole)
                grid, scheme, c, U = periodic_advection_setup(5, BoundsPreservation(0, 1; flux_limiter=true, rescaling=false), N)
                set!(c, initial_condition)
                tracer_content = sum(interior(c))
                cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 50, courant_number)
                @test cᵐⁱⁿ ≥ -1e-12
                @test cᵐᵃˣ ≤ 1 + 1e-12
                @test sum(interior(c)) ≈ tracer_content
            end

            @test_throws ArgumentError BoundsPreservation(0, 1; rescaling=false)

            # A nonzero lower bound: the limiter acts on the fluxes of c - cᵐⁱⁿ
            grid, scheme, c, U = periodic_advection_setup(5, BoundsPreservation(2, 3; flux_limiter=true), N)
            set!(c, (x, y, z) -> 2 + sharp_cube(x, y, z))
            tracer_content = sum(interior(c))
            cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 50, courant_number)
            @test cᵐⁱⁿ ≥ 2 - 1e-12
            @test cᵐᵃˣ ≤ 3 + 1e-12
            @test sum(interior(c)) ≈ tracer_content

            grid, scheme, c, U = periodic_advection_setup(5, (2, 3), N)
            set!(c, (x, y, z) -> 2 + sharp_cube(x, y, z))
            cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 50, courant_number)
            @test cᵐⁱⁿ < 2 - 1e-6
        end

        # The adaptive weight ω̂₁ = clamp(Λ, minimum_weight, maximum_cfl) guarantees the bounds for a forward
        # Euler update at Courant numbers Λ ≤ maximum_cfl, both where Λ lies between the clamps and at the
        # upper clamp, with the flux limiter off.
        @testset "Adaptive weight bounds" begin
            sharp_cube(x, y, z) = (0.25 < x < 0.6) && (0.25 < y < 0.6) && (0.25 < z < 0.6) ? 1.0 : 0.0

            for order in (5, 7, 9), courant_number in (0.1, 1/6)
                grid, scheme, c, U = periodic_advection_setup(order, BoundsPreservation(0, 1; adaptive_weight=true), N)
                @test scheme.bounds.minimum_weight < courant_number ≤ scheme.bounds.maximum_cfl
                set!(c, sharp_cube)
                tracer_content = sum(interior(c))

                cᵐⁱⁿ, cᵐᵃˣ = advect_forward_euler!(grid, scheme, c, U, N, 100, courant_number)

                @test cᵐⁱⁿ ≥ -1e-12
                @test cᵐᵃˣ ≤ 1 + 1e-12
                @test sum(interior(c)) ≈ tracer_content
            end
        end

        # At a smooth extremum touching a bound the fixed weight 5//18 clips the reconstruction, while the
        # adaptive weight, at a small Courant number, leaves it to the WENO reconstruction's own accuracy.
        @testset "Adaptive weight accuracy" begin
            courant_number = 0.05
            fixed_L1, fixed_cᵐⁱⁿ, fixed_cᵐᵃˣ = one_period_error(64, courant_number; bounds=BoundsPreservation(0, 1; maximum_cfl=5//18))
            adaptive_L1, adaptive_cᵐⁱⁿ, adaptive_cᵐᵃˣ = one_period_error(64, courant_number; bounds=BoundsPreservation(0, 1; adaptive_weight=true))
            unlimited_L1, unlimited_cᵐⁱⁿ, unlimited_cᵐᵃˣ = one_period_error(64, courant_number; bounds=nothing)

            @test fixed_L1 > 10 * adaptive_L1
            @test adaptive_L1 < 2 * unlimited_L1
            @test adaptive_cᵐⁱⁿ ≥ -1e-12
            @test adaptive_cᵐᵃˣ ≤ 1 + 1e-12
        end
    end

    @testset "Flux limiter options" begin
        @test_throws ArgumentError BoundsPreservation(0, 1; flux_limiter=:limited)
        @test WENO(order=5, bounds=BoundsPreservation(-1, 1; flux_limiter=true)).bounds.minimum_value == -1
    end

    @testset "Grouped bounds constructor" begin
        grouped = WENO(order=5, bounds=BoundsPreservation(0, 1; maximum_cfl=1//4, flux_limiter=FluxLimiter()))
        @test grouped.bounds.maximum_cfl === 0.25
        @test grouped.bounds.flux_limiter isa FluxLimiter
        @test WENO(order=5, bounds=(0, 1)).bounds == WENO(order=5, bounds=BoundsPreservation(0, 1)).bounds
        @test WENO(Float32; order=5, bounds=BoundsPreservation(0, 1)).bounds.maximum_value isa Float32

        @test_throws ArgumentError BoundsPreservation(1, 0)
        @test_throws ArgumentError BoundsPreservation(0, 1; maximum_cfl=1//2)
    end

    @testset "Adaptive weight options" begin
        # The lower clamp is the Gauss–Lobatto end weight 4 / ((N + 1) (N + 3)) of WENO order N
        for (order, minimum_weight) in ((3, 1//6), (5, 1//12), (7, 1//20), (9, 1//30))
            bounds = WENO(; order, bounds=BoundsPreservation(0, 1; adaptive_weight=true)).bounds
            @test bounds.minimum_weight ≈ minimum_weight
            @test bounds.maximum_cfl ≈ 1//6
            @test WENO(Float32; order, bounds=BoundsPreservation(0, 1; adaptive_weight=true)).bounds.minimum_weight isa Float32
        end

        @test WENO(order=5, bounds=(0, 1)).bounds.minimum_weight === nothing
        @test WENO(order=5, bounds=(0, 1)).bounds.maximum_cfl ≈ 5//18

        # The lower clamp cannot exceed the upper one
        @test WENO(order=5, bounds=BoundsPreservation(0, 1; adaptive_weight=true, maximum_cfl=1//20)).bounds.minimum_weight ≈ 1//20

        # A `BoundsPreservation` knows the order only once it is passed to `WENO`
        grouped = BoundsPreservation(0, 1; adaptive_weight=true)
        @test grouped.minimum_weight isa UnresolvedMinimumWeight
        @test WENO(order=7, bounds=grouped).bounds.minimum_weight ≈ 1//20

        @test sprint(show, WENO(order=5, bounds=grouped).bounds) == "(0.0, 1.0), adaptive_weight=true"
        @test sprint(show, WENO(order=5, bounds=BoundsPreservation(0, 1; adaptive_weight=true, flux_limiter=true)).bounds) == "(0.0, 1.0), adaptive_weight=true, flux_limiter=FluxLimiter()"
        @test sprint(show, WENO(order=5, bounds=(0, 1)).bounds) == "(0.0, 1.0)"

        @test_throws ArgumentError BoundsPreservation(0, 1; adaptive_weight=:yes)
    end

    # A step falling through a periodic column at vertical Courant number 0.9 for 20 forward Euler steps, where the
    # first-order upwind update still stays within the bounds but the bounds-preserving WENO update alone does not: flux-corrected
    # transport keeps the forward Euler update within the bounds and conserves the tracer.
    @testset "Step in a column at vertical Courant number 0.9" begin
        Nz = 32
        grid = RectilinearGrid(CPU(), size=Nz, z=(0, Nz), topology=(Flat, Flat, Periodic), halo=4)
        ν = 0.9

        function updated_column(flux_limiter)
            scheme = materialize_advection(WENO(; order=5, bounds=BoundsPreservation(0, 1; flux_limiter)), grid)
            c = CenterField(grid)
            set!(c, z -> 10 < z < 20 ? 1 : 0)
            fill_halo_regions!(c)
            U = (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
            set!(U.w, -ν)
            fill_halo_regions!(U.w)
            c⁰ = interior(c)[1, 1, :]
            minimum_fraction = 1.0
            cᵐⁱⁿ, cᵐᵃˣ = 0.0, 1.0
            model = (; grid, velocities=U, timestepper=nothing, clock=(; last_Δt=1))
            for step in 1:20
                update_advection!(scheme, model, c)
                limiter = scheme.bounds.flux_limiter
                isnothing(limiter) || (minimum_fraction = min(minimum_fraction, minimum(interior(limiter.outgoing_fraction))))
                c′ = [c[1, 1, k] - div_Uc(1, 1, k, grid, scheme, U, c) for k in 1:Nz]
                cᵐⁱⁿ, cᵐᵃˣ = min(cᵐⁱⁿ, minimum(c′)), max(cᵐᵃˣ, maximum(c′))
                interior(c)[1, 1, :] .= c′
                fill_halo_regions!(c)
            end
            return interior(c)[1, 1, :], c⁰, cᵐⁱⁿ, cᵐᵃˣ, minimum_fraction
        end

        _, _, cᵐⁱⁿ, cᵐᵃˣ, _ = updated_column(false)
        @test cᵐⁱⁿ < -1e-6 || cᵐᵃˣ > 1 + 1e-6

        c′, c⁰, cᵐⁱⁿ, cᵐᵃˣ, minimum_fraction = updated_column(true)
        @test cᵐⁱⁿ ≥ -1e-12
        @test cᵐᵃˣ ≤ 1 + 1e-12
        @test sum(c′) ≈ sum(c⁰)
        @test 0 ≤ minimum_fraction < 1 # the limiter acts at the step
    end

    @testset "Limiter is finite when the undershoot equals the regularizer" begin
        grid = RectilinearGrid(CPU(), Float32, size=16, x=(0, 1), topology=(Periodic, Flat, Flat))
        scheme = materialize_advection(WENO(Float32; order=5, bounds=(0, 1)), grid)
        c = CenterField(grid)
        c[9, 1, 1] = 4.615384f-20 # cell 8 rests on the lower bound and undershoots by ε₂ = 1e-20
        @test isfinite(bounds_preserving_limiter(8, 1, 1, grid, scheme, c, nothing, nothing))
    end

    @testset "Stored z face values follow the sign of the flux velocity" begin
        # Sedimenting tracers are fluxed with `w` plus a fall speed, which can point against the model's `w`.
        grid = RectilinearGrid(CPU(), size=(8, 8, 16), x=(0, 1), y=(0, 1), z=(0, 1),
                               topology=(Periodic, Periodic, Bounded), halo=(6, 6, 6))

        scheme = materialize_advection(WENO(order=5, bounds=(0, 1)), grid)
        c = CenterField(grid)
        U = (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))

        Random.seed!(1234)
        set!(c, (x, y, z) -> rand())
        set!(U.u, 0.1)
        set!(U.w, 0.3)
        for field in (c, U.u, U.v, U.w)
            fill_halo_regions!(field)
        end

        update_bounds_preserving_limiter!(scheme, grid, c, U, 0.01)
        θ = scheme.bounds.reconstruction_limiter
        ĉ = scheme.bounds.upwind_face_values

        for w̃ in (0.3, -0.5), i in 1:8, j in 1:8, k in 2:16
            stored = upwind_face_value_z(i, j, k, grid, scheme, ĉ, θ, w̃, c)
            computed = upwind_face_value_z(i, j, k, grid, scheme, nothing, θ, w̃, c)
            @test stored ≈ computed atol=10eps()
        end
    end

    @testset "Order adaptation keeps one bounds-preserving scheme" begin
        bounds = BoundsPreservation(0, 1; flux_limiter=true)

        # A single Bounded cell needs no reduction: the stencil continues past the boundary by extrapolation
        grid = RectilinearGrid(CPU(), size=(64, 1), x=(0, 1), z=(0, 1), halo=(7, 3), topology=(Periodic, Flat, Bounded))
        model = HydrostaticFreeSurfaceModel(grid; velocities=PrescribedVelocityFields(u=1), tracers=:c, buoyancy=nothing,
                                            tracer_advection=WENO(order=5; bounds), timestepper=:SSPRungeKutta3)
        @test model.advection.c isa WENO{3}
        @test model.advection.c.bounds.flux_limiter isa FluxLimiter

        set!(model, c=(x, z) -> 0.6 < x < 0.9 ? 1.0 : 0.0)
        for _ in 1:64
            time_step!(model, 0.8 / 64)
        end
        @test minimum(interior(model.tracers.c)) ≥ 0
        @test maximum(interior(model.tracers.c)) ≤ 1

        # A short periodic direction lowers the order of the whole scheme and keeps its bounds
        grid = RectilinearGrid(CPU(), size=(16, 2, 4), extent=(1, 1, 1), halo=(4, 2, 4))
        scheme = Oceananigans.Advection.adapt_advection_order(WENO(order=7; bounds), grid)
        @test scheme isa WENO{2}
        @test scheme.bounds.flux_limiter isa FluxLimiter
    end

    @testset "Flux limiter on multi-region grids" begin
        bounds = BoundsPreservation(0, 1; flux_limiter=true)
        u(x, y, z, t) = 1.0
        v(x, y, z, t) = 0.6
        initial_patch(x, y, z) = (0.3 < x < 0.6) && (0.3 < y < 0.7) ? 1.0 : 0.0

        function advected_patch(grid)
            model = HydrostaticFreeSurfaceModel(grid; velocities=PrescribedVelocityFields(; u, v), tracers=:c, buoyancy=nothing,
                                                tracer_advection=WENO(order=5; bounds), timestepper=:SSPRungeKutta3)
            set!(model, c=initial_patch)
            for _ in 1:20
                time_step!(model, 0.01)
            end
            c = model.tracers.c
            return c.grid isa MultiRegionGrid ? Array(interior(reconstruct_global_field(c))) : Array(interior(c))
        end

        # Regions see the same limited fluxes as one grid, including at the region boundaries
        kw = (size=(32, 32, 4), x=(0, 1), y=(0, 1), z=(0, 1), halo=(7, 7, 7), topology=(Periodic, Periodic, Bounded))
        single = advected_patch(RectilinearGrid(CPU(); kw...))
        multi = advected_patch(MultiRegionGrid(RectilinearGrid(CPU(); kw...), partition=XPartition(2)))
        @test multi ≈ single atol=1e-13
        @test minimum(multi) ≥ 0
        @test maximum(multi) ≤ 1

        # Flow across the panel edges of a cubed sphere
        grid = ConformalCubedSphereGrid(CPU(); panel_size=(16, 16, 2), z=(-1, 0), radius=1,
                                        horizontal_direction_halo=7, z_halo=7)
        model = HydrostaticFreeSurfaceModel(grid; tracers=:c, buoyancy=nothing, momentum_advection=nothing,
                                            tracer_advection=WENO(order=5; bounds), timestepper=:SSPRungeKutta3,
                                            free_surface=ExplicitFreeSurface(gravitational_acceleration=0))
        set!(model, c=(λ, φ, z) -> (abs(λ) < 30) && (abs(φ) < 30) ? 1.0 : 0.0, u=(λ, φ, z) -> cosd(φ))
        for _ in 1:20
            time_step!(model, 0.02)
        end
        @test minimum(model.tracers.c) ≥ 0
        @test maximum(model.tracers.c) ≤ 1
    end

    @testset "Halo covers the limiter's extended range" begin
        @test Oceananigans.Grids.required_halo_size_x(WENO(order=5, bounds=(0, 1))) == 4
        @test Oceananigans.Grids.required_halo_size_z(WENO(order=5, bounds=(0, 1))) == 3

        grid = RectilinearGrid(CPU(), size=(4, 4, 4), extent=(1, 1, 1), halo=(3, 3, 3))
        @test_throws ArgumentError HydrostaticFreeSurfaceModel(grid; tracers=:c, tracer_advection=WENO(order=5, bounds=(0, 1)))
        @test_throws ArgumentError HydrostaticFreeSurfaceModel(grid; tracers=:c, tracer_advection=(; c=WENO(order=5, bounds=(0, 1))))
        @test_throws ArgumentError NonhydrostaticModel(grid; advection=WENO(order=5, bounds=(0, 1)), tracers=:c)
    end

    @testset "Model integration" begin
        for arch in archs
            underlying_grid = RectilinearGrid(arch, size=(N, N, N), x=(0, 1), y=(0, 1), z=(0, 1),
                                              topology=(Periodic, Periodic, Bounded), halo=(6, 6, 6))

            for model_type in (:nonhydrostatic, :hydrostatic), immersed in (false, true), flux_limiter in (false, true), adaptive_weight in (false, true)
                grid = immersed ?
                    ImmersedBoundaryGrid(underlying_grid, GridFittedBottom((x, y) -> x < 0.5 ? -0.5 : -1)) :
                    underlying_grid

                advection = WENO(order=5, bounds=BoundsPreservation(0, 1; flux_limiter, adaptive_weight))

                model = if model_type === :nonhydrostatic
                    NonhydrostaticModel(grid; advection, tracers=:c)
                else
                    HydrostaticFreeSurfaceModel(grid; tracers=:c,
                                                momentum_advection = WENO(order=5),
                                                tracer_advection = advection)
                end

                set!(model, u=(x, y, z) -> 0.1 * randn(), c=(x, y, z) -> x > 0.5 ? 1.0 : 0.0)
                time_step!(model, 1e-3)

                @test all(isfinite, interior(model.tracers.c))
            end
        end
    end
end

# With adaptive-implicit vertical advection, the bounded divergence must advect only the explicit,
# CFL-limited part of `w`: the implicit solve adds the rest. Far from its bounds (θ = 1) the bounded
# scheme must then reproduce the unbounded one, including where the vertical Courant number exceeds `cfl`.
@testset "Bounded WENO with adaptive-implicit vertical advection" begin
    N = 16
    grid = RectilinearGrid(CPU(), size=(8, 8, N), x=(0, 1), y=(0, 1), z=(-1, 0),
                           topology=(Periodic, Periodic, Bounded), halo=(6, 6, 6))

    Δt = 0.05
    tds = map(1:2) do _
        td = AdaptiveVerticallyImplicitDiscretization(cfl=0.5)
        td.Δt[] = Δt
        td
    end

    bounded   = materialize_advection(WENO(order=5, bounds=(0, 100), time_discretization=tds[1]), grid)
    unbounded = materialize_advection(WENO(order=5, time_discretization=tds[2]), grid)

    c = CenterField(grid)
    set!(c, (x, y, z) -> 34 + 0.5 * sin(2π * x) + 0.3 * cos(3π * z))
    fill_halo_regions!(c)

    U = (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
    set!(U.u, (x, y, z) -> 0.2 * cos(2π * y))
    set!(U.w, (x, y, z) -> -1.5 * sin(π * z)) # |w| Δt / Δz reaches 1.2, above cfl = 0.5
    foreach(fill_halo_regions!, U)

    update_bounds_preserving_limiter!(bounded, grid, c, U, Δt)

    max_difference = 0.0
    for k in 1:N, j in 1:8, i in 1:8
        db = div_Uc(i, j, k, grid, bounded,   U, c)
        du = div_Uc(i, j, k, grid, unbounded, U, c)
        max_difference = max(max_difference, abs(db - du))
    end

    @test max_difference < 1e-10
end
