include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: WholeStencils, div_Uc, materialize_advection, compute_advective_tracer_fluxes!,
                              advective_tracer_flux_fields, update_bounds_preserving_limiter!, update_flux_limiter!
using Oceananigans.TimeSteppers: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Utils: KernelParameters, launch!
using KernelAbstractions: @kernel, @index
using Random

@kernel function _divergence_from_both_faces!(G, grid, advection, U, c)
    i, j, k = @index(Global, NTuple)
    @inbounds G[i, j, k] = div_Uc(i, j, k, grid, advection, U, c)
end

@kernel function _divergence_from_fluxes!(G, grid, fluxes)
    i, j, k = @index(Global, NTuple)
    @inbounds G[i, j, k] = div_Uc(i, j, k, grid, fluxes)
end

function set_and_fill_halos!(field, values)
    set!(field, values)
    fill_halo_regions!(field)
    return field
end

random_field!(field) = set_and_fill_halos!(field, (args...) -> rand() - 1/2)

# Tracers for the bounds (0, 1): within them, at them in two thirds of the cells, and outside them
random_tracer!(c, ::Val{:unbounded}) = random_field!(c)
random_tracer!(c, ::Val{:within_bounds}) = set_and_fill_halos!(c, (args...) -> rand())
random_tracer!(c, ::Val{:at_bounds}) = set_and_fill_halos!(c, (args...) -> rand((0, 1, rand())))
random_tracer!(c, ::Val{:out_of_bounds}) = set_and_fill_halos!(c, (args...) -> 2rand() - 1/2)

function test_grid(arch, FT, topology; immersed = false)
    extent = (x = (0, 1), y = (0, 2), z = (-1, 0))
    active = [name for (name, T) in zip((:x, :y, :z), topology) if T != Flat]
    grid = RectilinearGrid(arch, FT; topology, size = ntuple(_ -> 12, length(active)), halo = ntuple(_ -> 6, length(active)),
                           NamedTuple{Tuple(active)}(Tuple(extent[name] for name in active))...)

    return immersed ? ImmersedBoundaryGrid(grid, GridFittedBottom((x, y) -> -1 + x / 2)) : grid
end

# The divergence of the advective fluxes of a random tracer from `div_Uc(i, j, k, grid, advection, U, c)`,
# which computes the fluxes through both faces of each cell, and from the fluxes computed once per face
function both_divergences(arch, topology, advection; FT = Float64, tracer = :unbounded, Δt = 0.1, immersed = false)
    Random.seed!(123)
    grid = test_grid(arch, FT, topology; immersed)
    advection = materialize_advection(advection, grid)
    c = random_tracer!(CenterField(grid), Val(tracer))
    U = (u = random_field!(XFaceField(grid)), v = random_field!(YFaceField(grid)), w = random_field!(ZFaceField(grid)))
    fluxes = advective_tracer_flux_fields(grid)
    from_both_faces, from_fluxes = CenterField(grid), CenterField(grid)

    # No-ops for schemes without bounds. With a Courant number of about 1/2 the flux limiter withholds
    # part of the antidiffusive fluxes.
    update_bounds_preserving_limiter!(advection, grid, c, U, Δt)
    update_flux_limiter!(advection, grid, c, U, Δt)

    launch!(arch, grid, :xyz, _divergence_from_both_faces!, from_both_faces, grid, advection, U, c)
    compute_advective_tracer_fluxes!(fluxes, grid, advection, U, c)
    launch!(arch, grid, :xyz, _divergence_from_fluxes!, from_fluxes, grid, fluxes)

    return Array(interior(from_both_faces)), Array(interior(from_fluxes)), advection
end

# The two paths evaluate the same expressions, but the compiler contracts the `@muladd` reconstructions into
# fused multiply-adds differently in the two kernels, so the divergences differ in their last bits.
agree(a, b) = maximum(abs, a .- b) ≤ 16 * eps(eltype(b)) * maximum(abs, b)

function adaptive_vertically_implicit(; cfl = 0.1, Δt = 0.1)
    time_discretization = AdaptiveVerticallyImplicitDiscretization(cfl = cfl)
    time_discretization.Δt[] = Δt # |w| Δt / Δz reaches 0.6, so the explicit part of w is scaled down
    return time_discretization
end

topologies = ((Periodic, Periodic, Periodic), (Bounded, Bounded, Bounded), (Periodic, Bounded, Bounded),
              (Bounded, Flat, Bounded), (Flat, Periodic, Flat))

@testset "Advective tracer fluxes computed once per face" begin
    schemes = (Centered(order = 2), Centered(order = 4), UpwindBiased(order = 3), UpwindBiased(order = 5),
               WENO(order = 5), WENO(order = 9),
               WENO(order = 5, time_discretization = adaptive_vertically_implicit()),
               FluxFormAdvection(WENO(order = 5), UpwindBiased(order = 3), Centered(order = 2)))

    for arch in archs, topology in topologies, advection in schemes
        @testset "$(summary(advection)) on $topology [$(typeof(arch))]" begin
            from_both_faces, from_fluxes = both_divergences(arch, topology, advection)
            @test agree(from_fluxes, from_both_faces)
        end
    end

    for arch in archs, advection in (Centered(order = 2), WENO(order = 5))
        @testset "$(summary(advection)) on an immersed boundary grid [$(typeof(arch))]" begin
            from_both_faces, from_fluxes = both_divergences(arch, (Periodic, Bounded, Bounded), advection; immersed = true)
            @test agree(from_fluxes, from_both_faces)
        end
    end
end

@testset "Bounds-preserving advective tracer fluxes computed once per face" begin
    bounds = (fixed_weight = BoundsPreservation(0, 1),
              adaptive_weight = BoundsPreservation(0, 1; adaptive_weight = true),
              flux_limiter = BoundsPreservation(0, 1; flux_limiter = true),
              adaptive_weight_and_flux_limiter = BoundsPreservation(0, 1; adaptive_weight = true, flux_limiter = true))

    tracers = (:within_bounds, :at_bounds, :out_of_bounds)

    for arch in archs, topology in topologies, name in keys(bounds), tracer in tracers
        @testset "WENO(order=5) with $name, tracer $tracer, on $topology [$(typeof(arch))]" begin
            advection = WENO(order = 5, bounds = bounds[name])
            from_both_faces, from_fluxes, advection = both_divergences(arch, topology, advection; tracer)
            @test agree(from_fluxes, from_both_faces)

            # The limiter is active: it rescales the reconstructions of some cells, but not of all
            θ = Array(interior(advection.bounds.reconstruction_limiter))
            @test all(0 .≤ θ .≤ 1)
            @test any(θ .< 1)
        end
    end

    @testset "The fluxes differ from those of WENO without bounds [$(typeof(arch))]" for arch in archs
        topology = (Periodic, Bounded, Bounded)
        _, bounded, _ = both_divergences(arch, topology, WENO(order = 5, bounds = (0, 1)); tracer = :at_bounds)
        _, unbounded, _ = both_divergences(arch, topology, WENO(order = 5); tracer = :at_bounds)
        @test !(bounded ≈ unbounded)
    end

    # The configuration of microphysical tracers in atmosphere models
    FT = Float32
    for arch in archs, topology in topologies, name in keys(bounds)
        @testset "WENO(order=5) with $name and adaptive implicit vertical advection, $FT, on $topology [$(typeof(arch))]" begin
            advection = WENO(FT; order = 5, bounds = bounds[name], time_discretization = adaptive_vertically_implicit())
            from_both_faces, from_fluxes = both_divergences(arch, topology, advection; FT, tracer = :at_bounds)
            @test eltype(from_fluxes) == FT
            @test agree(from_fluxes, from_both_faces)
        end
    end

    for arch in archs, name in keys(bounds)
        @testset "WENO(order=5) with $name on an immersed boundary grid [$(typeof(arch))]" begin
            advection = WENO(order = 5, bounds = bounds[name])
            from_both_faces, from_fluxes = both_divergences(arch, (Periodic, Bounded, Bounded), advection; tracer = :at_bounds, immersed = true)
            @test agree(from_fluxes, from_both_faces)
        end
    end
end

# In these cells every node of every stencil has data
@testset "WholeStencils away from the boundaries [$(typeof(arch)), immersed=$immersed]" for arch in archs, immersed in (false, true)
    grid = test_grid(arch, Float64, (Bounded, Bounded, Bounded); immersed)
    c = random_field!(CenterField(grid))
    U = (u = random_field!(XFaceField(grid)), v = random_field!(YFaceField(grid)), w = random_field!(ZFaceField(grid)))
    indices = immersed ? (4:6, 4:9, 9:9) : (4:9, 4:9, 4:9)

    for Scheme in (Centered, UpwindBiased, WENO)
        order = Scheme === Centered ? 6 : 5
        divergences = map((MinmodExtrapolation(), WholeStencils())) do boundary_extrapolation
            advection = materialize_advection(Scheme(; order, boundary_extrapolation), grid)
            G = CenterField(grid)
            launch!(arch, grid, KernelParameters(indices...), _divergence_from_both_faces!, G, grid, advection, U, c)
            return Array(interior(G, indices...))
        end
        @test maximum(abs, divergences[1]) > 0
        @test agree(divergences...)
    end
end
