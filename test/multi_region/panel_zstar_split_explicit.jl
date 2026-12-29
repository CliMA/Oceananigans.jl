include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Utils: getregion

# A small gravity wave without rotation or advection is the same on z★ and static grids up to `η / H`. It differs
# if the barotropic halos of the z★ grid are not filled as vectors and scalars, as the panel seams require.
function panel_wave(arch, panels, z, vertical_coordinate)
    radius = 6.4e6
    grid = panels == :yin_yang ?
           YinYangGrid(arch; size = (48, 16, 2), halo = (4, 4, 4), radius, z) :
           ConformalCubedSphereGrid(arch; panel_size = (16, 16, 2), horizontal_direction_halo = 4, z_halo = 4, radius, z)

    free_surface = SplitExplicitFreeSurface(grid; substeps = 30, extend_halos = false)

    model = HydrostaticFreeSurfaceModel(grid; free_surface, vertical_coordinate,
                                        momentum_advection = nothing, coriolis = nothing,
                                        tracers = (), buoyancy = nothing)

    λ₀, φ₀ = panels == :yin_yang ? (20, 45) : (45, 35)
    set!(model, η = (λ, φ, z) -> 0.01 * exp(-((λ - λ₀)^2 + (φ - φ₀)^2) / 15^2))

    for _ in 1:30
        time_step!(model, 600)
    end

    Nregions = panels == :yin_yang ? 2 : 6
    fields = (model.free_surface.displacement, model.velocities.u, model.velocities.v)
    return map(f -> [Array(interior(getregion(f, r))) for r in 1:Nregions], fields)
end

largest(a) = maximum(x -> maximum(abs, x), a)

@testset "z★ split-explicit gravity wave across panel seams [$(typeof(arch))]" for arch in archs
    for panels in (:yin_yang, :cubed_sphere)
        moving = panel_wave(arch, panels, MutableVerticalDiscretization((-1000, 0)), ZStarCoordinate())
        static = panel_wave(arch, panels, (-1000, 0), ZCoordinate())

        for (a, b) in zip(moving, static)
            @test largest(a .- b) < 1e-4 * largest(b)
        end
    end
end
