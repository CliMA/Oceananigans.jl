include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Utils: getregion

# Largest departure of the edge halos of `c`, which is constant in the interior, from that constant
function edge_halo_error(c, value)
    grid = c.grid
    Nx, Ny, _ = size(grid)
    Hx, Hy, _ = halo_size(grid)
    error = 0.0
    for region in 1:6
        data = on_architecture(CPU(), getregion(c, region).data)
        for halo in (data[1-Hx:0, 1:Ny, 1], data[Nx+1:Nx+Hx, 1:Ny, 1], data[1:Nx, 1-Hy:0, 1], data[1:Nx, Ny+1:Ny+Hy, 1])
            error = max(error, maximum(abs, halo .- value))
        end
    end
    return error
end

@testset "Pairs of scalars on the conformal cubed sphere keep their own halo values" begin
    for arch in archs
        grid = ConformalCubedSphereGrid(arch; panel_size = (8, 8, 1), z = (-1, 0), horizontal_direction_halo = 3)

        for LZ in (Center, Face) # a pair of tracers and, say, of vertical velocities
            c = Field{Center, Center, LZ}(grid)
            d = Field{Center, Center, LZ}(grid)
            set!(c, 1)
            set!(d, 2)

            for arguments in ((), (Clock(grid), (; c, d)))
                fill_halo_regions!((; c, d), arguments...)
                @test edge_halo_error(c, 1) == 0
                @test edge_halo_error(d, 2) == 0
            end
        end

        # A model with exactly two tracers fills them as such a pair
        model = HydrostaticFreeSurfaceModel(grid; tracers = (:T, :S), buoyancy = nothing,
                                              free_surface = SplitExplicitFreeSurface(grid; substeps = 5, extend_halos = false))
        set!(model, T = 1, S = 2)
        @test edge_halo_error(model.tracers.T, 1) == 0
        @test edge_halo_error(model.tracers.S, 2) == 0
    end
end

@testset "Closure fields that are a pair of scalars keep their own halo values" begin
    for arch in archs
        grid = ConformalCubedSphereGrid(arch; panel_size = (8, 8, 2), z = (-1, 0), horizontal_direction_halo = 3)
        closure = ConvectiveAdjustmentVerticalDiffusivity(convective_κz = 1, background_κz = 1, convective_νz = 2, background_νz = 2)
        model = HydrostaticFreeSurfaceModel(grid; closure, tracers = :b, buoyancy = BuoyancyTracer(),
                                              free_surface = SplitExplicitFreeSurface(grid; substeps = 5, extend_halos = false))
        κ = model.closure_fields
        set!(κ.κᶜ, 1)
        set!(κ.κᵘ, 2)
        fill_halo_regions!(κ; only_local_halos = true)
        @test edge_halo_error(κ.κᶜ, 1) == 0
        @test edge_halo_error(κ.κᵘ, 2) == 0
    end
end

@testset "A FieldTimeSeries of a scalar with two times keeps their own halo values" begin
    for arch in archs
        grid = ConformalCubedSphereGrid(arch; panel_size = (8, 8, 1), z = (-1, 0), horizontal_direction_halo = 3)
        fts = FieldTimeSeries{Center, Center, Center}(grid, [0.0, 1.0])
        for n in 1:2
            set!(fts[n], n)
        end
        fill_halo_regions!(fts)
        for n in 1:2
            @test edge_halo_error(fts[n], n) == 0
        end
    end
end

# The tracers of a model do not depend on how many others there are, and a uniform one stays uniform
@testset "Two tracers on the conformal cubed sphere evolve as they do beside a third" begin
    for arch in archs
        grid = ConformalCubedSphereGrid(arch; panel_size = (16, 16, 1), z = (-1000, 0), horizontal_direction_halo = 4)
        models = map(((:c, :one), (:c, :one, :another))) do tracers
            model = HydrostaticFreeSurfaceModel(grid; tracers, buoyancy = nothing, tracer_advection = WENO(),
                                                  momentum_advection = WENOVectorInvariant(order = 5),
                                                  free_surface = SplitExplicitFreeSurface(grid; substeps = 20, extend_halos = false))
            set!(model, c = (λ, φ, z) -> sind(φ) + cosd(λ) * cosd(φ), one = 1, u = (λ, φ, z) -> cosd(φ))
            for _ in 1:5
                time_step!(model, 1200)
            end
            model
        end
        two, three = models
        for region in 1:6
            values(name, model) = Array(interior(getregion(getproperty(model.tracers, name), region)))
            @test values(:c, two) == values(:c, three)
            @test values(:one, two) == values(:one, three)
            @test maximum(abs, values(:one, two) .- 1) < 1e-12
        end
    end
end

# Across a panel edge the cube is mirror symmetric, so a metric in a halo equals the metric of the cell (or face) as far
# inside the edge. Across a rotated edge that takes the metric of the other direction: the constructor relies on the
# unsigned exchange of the pair (Δx, Δy), which filling each of the two fields by itself would lose.
@testset "Metric halos of the conformal cubed sphere equal their mirror images inside the panel" begin
    for non_uniform_conformal_mapping in (false, true)
        N, H = 8, 3
        grid = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, 1), z = (-1, 0), horizontal_direction_halo = H,
                                        non_uniform_conformal_mapping)

        # `ox` and `oy` are 1 for a location on faces, where the mirror index shifts by one
        for (name, ox, oy) in ((:Δxᶜᶜᵃ, 0, 0), (:Δyᶜᶜᵃ, 0, 0), (:Azᶜᶜᵃ, 0, 0),
                               (:Δxᶠᶜᵃ, 1, 0), (:Δyᶠᶜᵃ, 1, 0), (:Azᶠᶜᵃ, 1, 0),
                               (:Δxᶜᶠᵃ, 0, 1), (:Δyᶜᶠᵃ, 0, 1), (:Azᶜᶠᵃ, 0, 1))
            error = 0.0
            for region in 1:6
                M = getproperty(getregion(grid, region), name)
                difference(halo, inside) = abs(halo / inside - 1)
                for d in 1:H, t in 1:N
                    error = max(error,
                                difference(M[1-d, t],      M[d+ox, t]),     # west
                                difference(M[N+d, t],      M[N+1+ox-d, t]), # east
                                difference(M[t, 1-d],      M[t, d+oy]),     # south
                                difference(M[t, N+d],      M[t, N+1+oy-d])) # north
                end
            end
            @info "  Metric halo mirror error" non_uniform_conformal_mapping name error
            @test error < 1e-3
        end
    end
end
