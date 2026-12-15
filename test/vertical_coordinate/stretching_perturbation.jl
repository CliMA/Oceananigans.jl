include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans: TracerTendencyCallsite
using Oceananigans.Grids: MutableVerticalDiscretization, rnode, static_column_depthᶜᶜᵃ, static_column_depthᶜᶠᵃ,
                          static_column_depthᶠᶜᵃ, static_column_depthᶠᶠᵃ, znode
using Oceananigans.ImmersedBoundaries: GridFittedVerticalBoundaries, PartialCellBottom
using Oceananigans.Models.HydrostaticFreeSurfaceModels: update_zstar_scaling!
using Oceananigans.Operators: Δx⁻¹ᶜᶜᶜ, Δx⁻¹ᶜᶜᶠ, Δx⁻¹ᶜᶠᶜ, Δx⁻¹ᶜᶠᶠ, Δx⁻¹ᶠᶜᶜ, Δx⁻¹ᶠᶜᶠ, Δx⁻¹ᶠᶠᶜ, Δy⁻¹ᶜᶜᶜ, Δy⁻¹ᶜᶜᶠ, Δy⁻¹ᶜᶠᶜ, Δy⁻¹ᶜᶠᶠ,
                              Δy⁻¹ᶠᶜᶜ, Δy⁻¹ᶠᶜᶠ, Δy⁻¹ᶠᶠᶜ, δxᶜᶜᶜ, δxᶜᶜᶠ, δxᶜᶠᶜ, δxᶜᶠᶠ, δxᶠᶜᶜ, δxᶠᶜᶠ, δxᶠᶠᶜ, δyᶜᶜᶜ, δyᶜᶜᶠ, δyᶜᶠᶜ,
                              δyᶜᶠᶠ, δyᶠᶜᶜ, δyᶠᶜᶠ, δyᶠᶠᶜ, ∂x_zᶜᶜᶜ, ∂x_zᶜᶜᶠ, ∂x_zᶜᶠᶜ, ∂x_zᶜᶠᶠ, ∂x_zᶠᶜᶜ, ∂x_zᶠᶜᶠ, ∂x_zᶠᶠᶜ,
                              ∂y_zᶜᶜᶜ, ∂y_zᶜᶜᶠ, ∂y_zᶜᶠᶜ, ∂y_zᶜᶠᶠ, ∂y_zᶠᶜᶜ, ∂y_zᶠᶜᶠ, ∂y_zᶠᶠᶜ

#####
##### Grids with a non-flat free surface
#####

const z_faces = [-2000, -1600, -1250, -950, -700, -480, -300, -150, 0]

# Functions of horizontal coordinates scaled to [0, 1]. The ridge emerges, so that some columns are dry
η̂(ξ, ζ) = 0.2 + 0.7 * sin(2π * ξ) * cos(π * ζ)
ridge(ξ, ζ) = -2000 + 3200 * exp(-((ξ - 1/2)^2 + (ζ - 1/3)^2) * 40) + 150 * ζ
ice_shelf(ξ, ζ) = ifelse(ξ < 1/2, -200 - 400 * ξ, 0)

scaled(f, ::Val{:rectilinear}) = (x, y, z...) -> f(x / 80e3, y / 60e3)
scaled(f, ::Val{:latitude_longitude}) = (λ, φ, z...) -> f(λ / 8, (φ - 15) / 6)

function displaced_grid(arch, horizontal, bottom)
    z = MutableVerticalDiscretization(z_faces)
    size = (8, 6, 8)
    halo = (4, 4, 4)
    topology = (Periodic, Bounded, Bounded)

    grid = if horizontal == :rectilinear
        RectilinearGrid(arch; size, halo, topology, z, x=(0, 80e3), y=(0, 60e3))
    else
        LatitudeLongitudeGrid(arch; size, halo, topology, z, longitude=(0, 8), latitude=(15, 21))
    end

    bottom_height = scaled(ridge, Val(horizontal))
    top_height = scaled(ice_shelf, Val(horizontal))

    if bottom == :grid_fitted
        grid = ImmersedBoundaryGrid(grid, GridFittedBottom(bottom_height))
    elseif bottom == :partial_cell
        grid = ImmersedBoundaryGrid(grid, PartialCellBottom(bottom_height))
    elseif bottom == :immersed_top
        grid = ImmersedBoundaryGrid(grid, GridFittedVerticalBoundaries(; bottom_height, top_height))
    end

    η = Field{Center, Center, Face}(grid; indices=(:, :, size[3]+1))
    set!(η, scaled(η̂, Val(horizontal)))
    fill_halo_regions!(η)
    update_zstar_scaling!(grid, η)

    return grid
end

#####
##### The grid slopes as differences of node heights, with σ = (h + η) / h
#####

@inline quotient_stretching(h, η) = ifelse(h == 0, one(h), (h + η) / h)

@inline quotient_stretching(i, j, grid, ::Center, ::Center) = quotient_stretching(static_column_depthᶜᶜᵃ(i, j, grid), @inbounds grid.z.ηⁿ[i, j, 1])
@inline quotient_stretching(i, j, grid, ::Face,   ::Center) = quotient_stretching(static_column_depthᶠᶜᵃ(i, j, grid), ℑxᶠᵃᵃ(i, j, 1, grid, grid.z.ηⁿ))
@inline quotient_stretching(i, j, grid, ::Center, ::Face)   = quotient_stretching(static_column_depthᶜᶠᵃ(i, j, grid), ℑyᵃᶠᵃ(i, j, 1, grid, grid.z.ηⁿ))
@inline quotient_stretching(i, j, grid, ::Face,   ::Face)   = quotient_stretching(static_column_depthᶠᶠᵃ(i, j, grid), ℑxyᶠᶠᵃ(i, j, 1, grid, grid.z.ηⁿ))

@inline surface_height(i, j, grid, ::Center, ::Center) = @inbounds grid.z.ηⁿ[i, j, 1]
@inline surface_height(i, j, grid, ::Face,   ::Center) = ℑxᶠᵃᵃ(i, j, 1, grid, grid.z.ηⁿ)
@inline surface_height(i, j, grid, ::Center, ::Face)   = ℑyᵃᶠᵃ(i, j, 1, grid, grid.z.ηⁿ)
@inline surface_height(i, j, grid, ::Face,   ::Face)   = ℑxyᶠᶠᵃ(i, j, 1, grid, grid.z.ηⁿ)

@inline quotient_znode(i, j, k, grid, ℓx, ℓy, ℓz) =
    rnode(i, j, k, grid, ℓx, ℓy, ℓz) * quotient_stretching(i, j, grid, ℓx, ℓy) + surface_height(i, j, grid, ℓx, ℓy)

@inline node_height_slope(i, j, k, grid, node_height, δ, Δ⁻¹, ℓx, ℓy, ℓz) = δ(i, j, k, grid, node_height, ℓx, ℓy, ℓz) * Δ⁻¹(i, j, k, grid)

const C = Center
const F = Face

# The slope, its location, and the difference, reciprocal spacing and node locations it is the difference of
const grid_slopes = ((∂x_zᶠᶜᶜ, (F, C, C), δxᶠᶜᶜ, Δx⁻¹ᶠᶜᶜ, (C, C, C)),
                     (∂x_zᶜᶜᶜ, (C, C, C), δxᶜᶜᶜ, Δx⁻¹ᶜᶜᶜ, (F, C, C)),
                     (∂x_zᶠᶜᶠ, (F, C, F), δxᶠᶜᶠ, Δx⁻¹ᶠᶜᶠ, (C, C, F)),
                     (∂x_zᶜᶠᶜ, (C, F, C), δxᶜᶠᶜ, Δx⁻¹ᶜᶠᶜ, (F, F, C)),
                     (∂x_zᶠᶠᶜ, (F, F, C), δxᶠᶠᶜ, Δx⁻¹ᶠᶠᶜ, (C, F, C)),
                     (∂x_zᶜᶜᶠ, (C, C, F), δxᶜᶜᶠ, Δx⁻¹ᶜᶜᶠ, (F, C, F)),
                     (∂x_zᶜᶠᶠ, (C, F, F), δxᶜᶠᶠ, Δx⁻¹ᶜᶠᶠ, (F, F, F)),
                     (∂y_zᶜᶠᶜ, (C, F, C), δyᶜᶠᶜ, Δy⁻¹ᶜᶠᶜ, (C, C, C)),
                     (∂y_zᶜᶜᶜ, (C, C, C), δyᶜᶜᶜ, Δy⁻¹ᶜᶜᶜ, (C, F, C)),
                     (∂y_zᶜᶠᶠ, (C, F, F), δyᶜᶠᶠ, Δy⁻¹ᶜᶠᶠ, (C, C, F)),
                     (∂y_zᶠᶜᶜ, (F, C, C), δyᶠᶜᶜ, Δy⁻¹ᶠᶜᶜ, (F, F, C)),
                     (∂y_zᶠᶠᶜ, (F, F, C), δyᶠᶠᶜ, Δy⁻¹ᶠᶠᶜ, (F, C, C)),
                     (∂y_zᶜᶜᶠ, (C, C, F), δyᶜᶜᶠ, Δy⁻¹ᶜᶜᶠ, (C, F, F)),
                     (∂y_zᶠᶜᶠ, (F, F, F), δyᶠᶜᶠ, Δy⁻¹ᶠᶜᶠ, (F, F, F)))

evaluate(location, f, grid, arguments...) =
    Array(interior(compute!(Field(KernelFunctionOperation{location...}(f, grid, arguments...)))))

"""
Return the largest difference over the 14 grid slopes and all their nodes, dry ones included, between the slope and
the difference of `node_height` over the spacing, and the largest slope.
"""
function grid_slope_differences(grid, node_height)
    difference = zero(grid)
    largest_slope = zero(grid)

    for (slope, location, δ, Δ⁻¹, node_location) in grid_slopes
        ℓx, ℓy, ℓz = map(L -> L(), node_location)
        computed = evaluate(location, slope, grid)
        expected = evaluate(location, node_height_slope, grid, node_height, δ, Δ⁻¹, ℓx, ℓy, ℓz)
        difference = max(difference, maximum(abs, computed .- expected))
        largest_slope = max(largest_slope, maximum(abs, expected))
    end

    return (; difference, largest_slope)
end

# A node height of magnitude Lz is rounded four times, twice in σ, in the product and in the sum, each by up to
# eps(Lz) / 2. The measured difference is 2.6 eps(Lz) over the spacing at most.
slope_round_off(grid) = 4 * eps(grid.Lz) / min(minimum_xspacing(grid), minimum_yspacing(grid))

#####
##### The thickness-weighted tracer update (σc)ⁿ⁺¹ = (σc)ⁿ + Δt G, from the states recorded at every tendency evaluation
#####

center_stretching(grid) = evaluate((Center, Center, Center), σⁿ, grid, Center(), Center(), Center())

function record_tracer_step!(model, records)
    push!(records, (c = Array(interior(model.tracers.c)),
                    G = Array(interior(model.timestepper.Gⁿ.c)),
                    σ = center_stretching(model.grid)))
    return nothing
end

thickness_weighted_update(model, ::Val{:QuasiAdamsBashforth2}, records, σ, Δt) =
    (records[end].σ .* records[end].c .+
     Δt .* ((3/2 + model.timestepper.χ) .* records[end].G .- (1/2 + model.timestepper.χ) .* records[end-1].G)) ./ σ

thickness_weighted_update(model, ::Val{:SplitRungeKutta3}, records, σ, Δt) =
    (records[end-2].σ .* records[end-2].c .+ model.clock.last_stage_Δt .* records[end].G) ./ σ

function thickness_weighted_update(model, ::Val{:SSPRungeKutta3}, records, σ, Δt)
    a, b = model.timestepper.coefficients[3]
    return (a .* records[end-2].σ .* records[end-2].c .+ b .* (records[end].σ .* records[end].c .+ Δt .* records[end].G)) ./ σ
end

"""
Return the largest difference between the tracer `c` after three time steps and the thickness-weighted update
of the last step, the largest tracer value, and the largest change of the stretching over the last step.
"""
function tracer_update_differences(grid, timestepper)
    model = HydrostaticFreeSurfaceModel(grid; timestepper, tracers = (:b, :c), buoyancy = BuoyancyTracer(),
                                        free_surface = SplitExplicitFreeSurface(grid; substeps=20),
                                        tracer_advection = WENO(order=5))

    set!(model, b = (x, y, z) -> 1e-5 * z, c = (x, y, z) -> 1 + sin(2π * x / 80e3) * exp(z / 500),
         η = (x, y, z) -> η̂(x / 80e3, y / 60e3))

    records = []
    callbacks = [Callback(model -> record_tracer_step!(model, records), callsite = TracerTendencyCallsite())]
    Δt = 60

    for step in 1:3
        time_step!(model, Δt; callbacks)
    end

    c = Array(interior(model.tracers.c))
    σ = center_stretching(model.grid)
    expected = thickness_weighted_update(model, Val(timestepper), records, σ, Δt)

    return (difference = maximum(abs, c .- expected), largest_tracer = maximum(abs, c),
            stretching_change = maximum(abs, σ .- records[end].σ))
end

#####
##### Tests
#####

@testset "Stretching perturbation of the z-star coordinate [$(summary(arch))]" for arch in archs
    @testset "Stored stretching [$horizontal, $bottom]" for horizontal in (:rectilinear, :latitude_longitude),
                                                             bottom in (:flat, :grid_fitted, :partial_cell)

        grid = displaced_grid(arch, horizontal, bottom)
        z = grid.z

        for (ε, σ, σ⁻¹, location) in ((z.εᶜᶜⁿ, z.σᶜᶜⁿ, z.σ⁻¹ᶜᶜⁿ, (Center, Center, Nothing)),
                                      (z.εᶠᶜⁿ, z.σᶠᶜⁿ, z.σ⁻¹ᶠᶜⁿ, (Face,   Center, Nothing)),
                                      (z.εᶜᶠⁿ, z.σᶜᶠⁿ, z.σ⁻¹ᶜᶠⁿ, (Center, Face,   Nothing)),
                                      (z.εᶠᶠⁿ, z.σᶠᶠⁿ, z.σ⁻¹ᶠᶠⁿ, (Face,   Face,   Nothing)))

            ℓx, ℓy = location[1](), location[2]()
            quotient(i, j, k, grid) = quotient_stretching(i, j, grid, ℓx, ℓy)
            expected = evaluate(location, quotient, grid)
            ε, σ, σ⁻¹ = map(a -> Array(interior(Field{location...}(grid; data=a))), (ε, σ, σ⁻¹))

            @test maximum(abs, ε) > 1e-4
            @test maximum(abs, 1 .+ ε .- expected) ≤ 2 * eps(1.0)
            @test maximum(abs, σ .- expected) ≤ 2 * eps(1.0)
            @test maximum(abs, σ .* σ⁻¹ .- 1) ≤ 2 * eps(1.0)
        end
    end

    @testset "Grid slopes [$horizontal, $bottom]" for horizontal in (:rectilinear, :latitude_longitude),
                                                      bottom in (:flat, :grid_fitted, :partial_cell)

        grid = displaced_grid(arch, horizontal, bottom)
        slopes = grid_slope_differences(grid, quotient_znode)

        @test slopes.largest_slope > 1e-6
        @test slopes.difference ≤ slope_round_off(grid)
    end

    @testset "Grid slopes beneath an immersed top" begin
        grid = displaced_grid(arch, :rectilinear, :immersed_top)
        slopes = grid_slope_differences(grid, znode)

        @test slopes.largest_slope > 1e-6
        @test slopes.difference ≤ slope_round_off(grid)
    end

    @testset "Tracer update [$bottom, $timestepper]" for bottom in (:flat, :grid_fitted, :partial_cell),
                                                         timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3, :SSPRungeKutta3)

        grid = displaced_grid(arch, :rectilinear, bottom)
        update = tracer_update_differences(grid, timestepper)

        @test update.stretching_change > 1e-6
        @test update.difference ≤ 8 * eps(update.largest_tracer)
    end
end
