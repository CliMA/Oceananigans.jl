include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: div_Uc, materialize_advection, compute_advective_tracer_fluxes!
using Oceananigans.Utils: launch!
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

function random_field!(field)
    set!(field, (args...) -> rand() - 1/2)
    fill_halo_regions!(field)
    return field
end

function both_divergences(arch, topology, advection)
    Random.seed!(123)
    extent = (x = (0, 1), y = (0, 2), z = (-1, 0))
    active = [name for (name, T) in zip((:x, :y, :z), topology) if T != Flat]
    grid = RectilinearGrid(arch; topology, size = ntuple(_ -> 12, length(active)), halo = ntuple(_ -> 6, length(active)),
                           NamedTuple{Tuple(active)}(Tuple(extent[name] for name in active))...)

    advection = materialize_advection(advection, grid)
    c = random_field!(CenterField(grid))
    U = (u = random_field!(XFaceField(grid)), v = random_field!(YFaceField(grid)), w = random_field!(ZFaceField(grid)))
    fluxes = (x = XFaceField(grid), y = YFaceField(grid), z = ZFaceField(grid))
    from_both_faces, from_fluxes = CenterField(grid), CenterField(grid)

    launch!(arch, grid, :xyz, _divergence_from_both_faces!, from_both_faces, grid, advection, U, c)
    compute_advective_tracer_fluxes!(fluxes, grid, advection, U, c)
    launch!(arch, grid, :xyz, _divergence_from_fluxes!, from_fluxes, grid, fluxes)

    return Array(interior(from_both_faces)), Array(interior(from_fluxes))
end

@testset "Advective tracer fluxes computed once per face" begin
    topologies = ((Periodic, Periodic, Periodic), (Bounded, Bounded, Bounded), (Periodic, Bounded, Bounded),
                  (Bounded, Flat, Bounded), (Flat, Periodic, Flat))
    schemes = (Centered(order = 2), Centered(order = 4), UpwindBiased(order = 3), UpwindBiased(order = 5),
               WENO(order = 5), WENO(order = 9),
               FluxFormAdvection(WENO(order = 5), UpwindBiased(order = 3), Centered(order = 2)))

    for arch in archs, topology in topologies, advection in schemes
        @testset "$(summary(advection)) on $topology [$(typeof(arch))]" begin
            from_both_faces, from_fluxes = both_divergences(arch, topology, advection)
            @test from_fluxes ≈ from_both_faces rtol = 1e-12
        end
    end
end
