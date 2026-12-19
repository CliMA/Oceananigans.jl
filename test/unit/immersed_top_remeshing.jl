include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.ImmersedBoundaries: GridFittedVerticalBoundaries, PartialCellVerticalBoundaries, immersed_cell, bottom_height_interior, mask_immersed_field!,
                                       set_top_height!, wet_vertical_spacings, remap_vertically!
using Oceananigans.Models: remesh_immersed_top!
using Oceananigans.OutputWriters: checkpoint
using Oceananigans.Models.HydrostaticFreeSurfaceModels: update_zstar_scaling!
using Oceananigans.Grids: static_column_depthᶠᶜᵃ, static_column_depthᶜᶠᵃ
using Oceananigans.Operators: Δr⁻¹ᶜᶜᶜ, Δr⁻¹ᶜᶜᶠ

immersed_cells(grid) = Array(interior(compute!(Field(KernelFunctionOperation{Center, Center, Center}(immersed_cell, grid)))))

heights(grid) = (Array(bottom_height_interior(grid.immersed_boundary.bottom_height)),
                 Array(bottom_height_interior(grid.immersed_boundary.top_height)))

active_cells(grid) = (Array(grid.interior_active_cells), Array(grid.active_z_columns))

@inline face_column_depthᶠᶜᶜ(i, j, k, grid) = static_column_depthᶠᶜᵃ(i, j, grid)
@inline face_column_depthᶜᶠᶜ(i, j, k, grid) = static_column_depthᶜᶠᵃ(i, j, grid)

face_column_depths(grid) = (Array(interior(compute!(Field(KernelFunctionOperation{Face, Center, Center}(face_column_depthᶠᶜᶜ, grid))))),
                            Array(interior(compute!(Field(KernelFunctionOperation{Center, Face, Center}(face_column_depthᶜᶠᶜ, grid))))))

reciprocal_spacings(grid) = (Array(interior(compute!(Field(KernelFunctionOperation{Center, Center, Center}(Δr⁻¹ᶜᶜᶜ, grid))))),
                             Array(interior(compute!(Field(KernelFunctionOperation{Center, Center, Face}(Δr⁻¹ᶜᶜᶠ, grid))))))

column_content(field, spacings) = dropdims(sum(Array(interior(field)) .* Array(interior(spacings)), dims=3), dims=3)

remeshing_bottom(x, y) = -0.9 + 0.05 * sin(2π * x) * cos(2π * y)
remeshing_top(x, y) = -0.45 + 0.3 * x
lowered_top(x, y) = -0.5 + 0.2 * y

function test_set_top_height_matches_new_grid(FT, arch, Boundary)
    underlying_grid = RectilinearGrid(arch, FT, size=(4, 4, 10), extent=(1, 1, 1))
    ibg = ImmersedBoundaryGrid(underlying_grid, Boundary(bottom_height=remeshing_bottom, top_height=remeshing_top))
    reference_heights = heights(ibg)
    reference_immersed_cells = immersed_cells(ibg)
    reference_face_column_depths = face_column_depths(ibg)
    reference_reciprocal_spacings = reciprocal_spacings(ibg)

    set_top_height!(ibg, lowered_top)
    lowered_ibg = ImmersedBoundaryGrid(underlying_grid, Boundary(bottom_height=remeshing_bottom, top_height=lowered_top))
    @test heights(ibg) == heights(lowered_ibg)
    @test immersed_cells(ibg) == immersed_cells(lowered_ibg)
    @test Array(interior(wet_vertical_spacings(CenterField(ibg)))) == Array(interior(wet_vertical_spacings(CenterField(lowered_ibg))))
    @test face_column_depths(ibg) == face_column_depths(lowered_ibg)
    @test reciprocal_spacings(ibg) == reciprocal_spacings(lowered_ibg)

    set_top_height!(ibg, remeshing_top)
    @test heights(ibg) == reference_heights
    @test immersed_cells(ibg) == reference_immersed_cells
    @test face_column_depths(ibg) == reference_face_column_depths
    @test reciprocal_spacings(ibg) == reference_reciprocal_spacings

    active_ibg = ImmersedBoundaryGrid(underlying_grid, Boundary(bottom_height=remeshing_bottom, top_height=remeshing_top); active_cells_map=true)
    bottom_only_ibg = ImmersedBoundaryGrid(underlying_grid, Boundary(bottom_height=remeshing_bottom); active_cells_map=true)
    @test active_cells(active_ibg) == active_cells(bottom_only_ibg)

    set_top_height!(active_ibg, lowered_top)
    @test active_cells(active_ibg) == active_cells(bottom_only_ibg)

    return nothing
end

function test_remap_vertically_conserves_content(FT, arch, Boundary)
    underlying_grid = RectilinearGrid(arch, FT, size=(4, 4, 10), extent=(1, 1, 1))
    ibg = ImmersedBoundaryGrid(underlying_grid, Boundary(bottom_height=remeshing_bottom, top_height=remeshing_top))

    c = CenterField(ibg)
    u = XFaceField(ibg)
    constant = CenterField(ibg)
    set!(c, (x, y, z) -> 1 + x * z + y^2)
    set!(u, (x, y, z) -> sin(2π * x) * z)
    set!(constant, 3)
    mask_immersed_field!(c)
    mask_immersed_field!(u)
    mask_immersed_field!(constant)

    original_c = Array(interior(c))
    old_center_spacings = wet_vertical_spacings(c)
    old_face_spacings = wet_vertical_spacings(u)
    remap_vertically!(c, old_center_spacings)
    @test Array(interior(c)) == original_c

    old_c_content = column_content(c, old_center_spacings)
    old_u_content = column_content(u, old_face_spacings)
    old_constant_content = column_content(constant, old_center_spacings)

    set_top_height!(ibg, lowered_top)
    remap_vertically!(c, old_center_spacings)
    remap_vertically!(u, old_face_spacings)
    remap_vertically!(constant, old_center_spacings)
    new_center_spacings = wet_vertical_spacings(c)
    new_face_spacings = wet_vertical_spacings(u)

    @test column_content(c, new_center_spacings) ≈ old_c_content rtol=100eps(FT)
    @test column_content(u, new_face_spacings) ≈ old_u_content rtol=100eps(FT)
    @test column_content(constant, new_center_spacings) ≈ old_constant_content rtol=100eps(FT)
    @test all(Array(interior(c))[immersed_cells(ibg) .== 1] .== 0)

    return nothing
end

function test_zstar_column_remesh(FT, arch, Boundary)
    z = MutableVerticalDiscretization(collect(-5:0))
    underlying_grid = RectilinearGrid(arch, FT; size=(2, 2, 5), x=(0, 1), y=(0, 1), z, topology=(Periodic, Periodic, Bounded))
    Nz = size(underlying_grid, 3)

    # Split when η exceeds the cell above the top, merge when -η exceeds the top cell
    for (top, η₀, shifted_top) in ((-2, 1.2, -1), (-2, -1.1, -3))
        ibg = ImmersedBoundaryGrid(underlying_grid, Boundary(bottom_height=-5, top_height=top))
        η = Field{Center, Center, Face}(ibg; indices=(:, :, Nz+1))
        set!(η, η₀)
        update_zstar_scaling!(ibg, η)

        c = CenterField(ibg)
        constant = CenterField(ibg)
        set!(c, (x, y, z) -> 2 + z)
        set!(constant, 3)
        mask_immersed_field!(c)
        mask_immersed_field!(constant)

        old_spacings = wet_vertical_spacings(c)
        old_content = column_content(c, old_spacings)

        set_top_height!(ibg, shifted_top)
        set!(η, η₀ - (shifted_top - top))
        update_zstar_scaling!(ibg, η)
        remap_vertically!(c, old_spacings)
        remap_vertically!(constant, old_spacings)
        new_spacings = wet_vertical_spacings(c)

        @test sum(Array(interior(new_spacings)), dims=3) ≈ sum(Array(interior(old_spacings)), dims=3)
        @test column_content(c, new_spacings) ≈ old_content rtol=100eps(FT)
        wet = immersed_cells(ibg) .== 0
        @test all(Array(interior(constant))[wet] .≈ 3)
        @test count(wet[1, 1, :]) == Int(shifted_top + 5)
    end

    return nothing
end

remeshing_domain_length = 12kilometers
capped_top(x, y) = x < remeshing_domain_length / 2 ? -2 : 0
remeshing_free_surface(x, y, z) = x < remeshing_domain_length / 6 ? 1.2 : x < remeshing_domain_length / 3 ? -1.1 : x < remeshing_domain_length / 2 ? 0.5 : 0.3

function remeshing_model(FT, arch, Boundary; top_height=capped_top, top_pressure=0, buoyancy=BuoyancyTracer(), active_cells_map=false, kw...)
    z = MutableVerticalDiscretization(collect(-5:0))
    underlying_grid = RectilinearGrid(arch, FT; size=(6, 2, 5), x=(0, remeshing_domain_length), y=(0, 2kilometers), z,
                                      topology=(Bounded, Periodic, Bounded))
    ibg = ImmersedBoundaryGrid(underlying_grid, Boundary(; bottom_height=-5, top_height); active_cells_map)
    tracers = isnothing(buoyancy) ? (:c,) : (:b, :c)
    return HydrostaticFreeSurfaceModel(ibg; free_surface = SplitExplicitFreeSurface(ibg; substeps=8), tracers, buoyancy, top_pressure, kw...)
end

surface_state(model) = (vec(Array(interior(model.free_surface.displacement))),
                        vec(heights(model.grid)[2]),
                        vec(Array(interior(model.pressure.top_pressure))))

function test_remesh_immersed_top(FT, arch, Boundary)
    model = remeshing_model(FT, arch, Boundary; timestepper=:SplitRungeKutta3, vertical_coordinate=ZStarCoordinate())
    set!(model, c=(x, y, z) -> 2 + z, η=remeshing_free_surface)
    g = model.free_surface.gravitational_acceleration

    η⁻, top⁻, Φ⁻ = surface_state(model)
    old_spacings = wet_vertical_spacings(model.tracers.c)
    old_content = column_content(model.tracers.c, old_spacings)

    @test remesh_immersed_top!(model)

    η⁺, top⁺, Φ⁺ = surface_state(model)
    new_spacings = wet_vertical_spacings(model.tracers.c)

    @test top⁺ == repeat(FT[-1, -3, -2, 0, 0, 0], size(model.grid, 2))
    @test top⁺ .+ η⁺ ≈ top⁻ .+ η⁻
    @test g .* η⁺ .+ Φ⁺ ≈ g .* η⁻ .+ Φ⁻
    @test column_content(model.tracers.c, new_spacings) ≈ old_content rtol=100eps(FT)
    @test face_column_depths(model.free_surface.displacement.grid) == face_column_depths(model.grid)
    @test !remesh_immersed_top!(model)

    ab2_model = remeshing_model(FT, arch, Boundary; vertical_coordinate=ZStarCoordinate())
    set!(ab2_model, η=remeshing_free_surface)
    @test remesh_immersed_top!(ab2_model)
    @test ab2_model.clock.last_Δt == Inf

    return nothing
end

# Tops between faces are reconstructed from the partial-cell index only to round-off, which must not trigger a remesh
function test_remesh_immersed_top_between_faces(FT, arch, Boundary)
    top_height(x, y) = x < remeshing_domain_length / 2 ? -0.3 - 0.37 * x / kilometers : 0
    model = remeshing_model(FT, arch, Boundary; top_height, timestepper=:SplitRungeKutta3, vertical_coordinate=ZStarCoordinate())
    _, top⁻, _ = surface_state(model)

    @test !remesh_immersed_top!(model)

    _, top⁺, _ = surface_state(model)
    @test top⁺ == top⁻

    return nothing
end

function test_remesh_immersed_top_rest_state(FT, arch, Boundary)
    for timestepper in (:SplitRungeKutta3, :QuasiAdamsBashforth2)
        model = remeshing_model(FT, arch, Boundary; timestepper, vertical_coordinate=ZStarCoordinate())
        set!(model, c=(x, y, z) -> 2 + z, η=1.2)
        Cᵢ = Array(interior(compute!(Field(Integral(model.tracers.c)))))[1]

        for _ in 1:3
            time_step!(model, 2minutes)
        end
        @test remesh_immersed_top!(model)
        for _ in 1:5
            time_step!(model, 2minutes)
        end

        η = Array(interior(model.free_surface.displacement))
        Cₙ = Array(interior(compute!(Field(Integral(model.tracers.c)))))[1]
        capped = size(model.grid, 1) ÷ 2

        @test maximum(abs, interior(model.velocities.u)) ≤ 5000 * eps(FT)
        @test maximum(abs, interior(model.velocities.v)) ≤ 5000 * eps(FT)
        @test all(η[1:capped, :, :] .≈ FT(0.2))
        @test all(η[capped+1:end, :, :] .≈ FT(1.2))
        @test Cₙ ≈ Cᵢ
    end

    return nothing
end

function test_remesh_immersed_top_checkpoint(FT, arch, Boundary)
    dir = mktempdir()
    filepath = joinpath(dir, "remeshed.jld2")
    new_model() = remeshing_model(FT, arch, Boundary; timestepper=:SplitRungeKutta3, vertical_coordinate=ZStarCoordinate())

    model = new_model()
    set!(model, c=(x, y, z) -> 2 + z, η=remeshing_free_surface)
    remesh_immersed_top!(model)
    simulation = Simulation(model; Δt=2minutes, stop_iteration=1, verbose=false)
    run!(simulation)
    checkpoint(simulation; filepath)

    restarted_model = new_model()
    restarted_simulation = Simulation(restarted_model; Δt=2minutes, stop_iteration=2, verbose=false)
    @test_logs (:info, r"^Picking up simulation from checkpoint file") set!(restarted_simulation; checkpoint=filepath)
    @test heights(restarted_model.grid) == heights(model.grid)
    @test surface_state(restarted_model) == surface_state(model)

    simulation.stop_iteration = 2
    run!(simulation)
    run!(restarted_simulation)
    @test surface_state(restarted_model) == surface_state(model)
    @test Array(interior(restarted_model.tracers.c)) == Array(interior(model.tracers.c))
    @test Array(interior(restarted_model.velocities.u)) == Array(interior(model.velocities.u))

    rm(dir; recursive=true)
    return nothing
end

function test_remesh_immersed_top_active_cells_map(FT, arch, Boundary)
    models = map((false, true)) do active_cells_map
        model = remeshing_model(FT, arch, Boundary; active_cells_map, timestepper=:SplitRungeKutta3, vertical_coordinate=ZStarCoordinate())
        set!(model, b=(x, y, z) -> 1e-4 * z, c=(x, y, z) -> 2 + z, η=remeshing_free_surface)
        remesh_immersed_top!(model)
        for _ in 1:3
            time_step!(model, 2minutes)
        end
        return model
    end
    model, active_model = models

    @test maximum(abs, Array(interior(model.velocities.u))) > 0
    @test surface_state(active_model) == surface_state(model)
    for name in (:u, :v, :w)
        @test Array(interior(active_model.velocities[name])) ≈ Array(interior(model.velocities[name])) rtol=100eps(FT)
    end
    for name in (:b, :c)
        @test Array(interior(active_model.tracers[name])) ≈ Array(interior(model.tracers[name])) rtol=100eps(FT)
    end

    return nothing
end

# Columns move to their physical top zᵗ + η, except where the top cell would be thinner than `minimum_top_fraction`
function test_remesh_immersed_top_physical_top(FT, arch)
    model = remeshing_model(FT, arch, PartialCellVerticalBoundaries; timestepper=:SplitRungeKutta3, vertical_coordinate=ZStarCoordinate())
    set!(model, c=(x, y, z) -> 2 + z, η=remeshing_free_surface)
    g = model.free_surface.gravitational_acceleration

    η⁻, top⁻, Φ⁻ = surface_state(model)
    old_spacings = wet_vertical_spacings(model.tracers.c)
    old_content = column_content(model.tracers.c, old_spacings)

    @test remesh_immersed_top!(model; threshold=1/20, physical_top=true, minimum_top_fraction=1/4)

    η⁺, top⁺, Φ⁺ = surface_state(model)
    new_spacings = wet_vertical_spacings(model.tracers.c)

    @test top⁺ ≈ repeat(FT[-0.75, -3.1, -1.5, 0, 0, 0], size(model.grid, 2))
    @test η⁺ ≈ repeat(FT[-0.05, 0, 0, 0.3, 0.3, 0.3], size(model.grid, 2)) atol=10eps(FT)
    @test top⁺ .+ η⁺ ≈ top⁻ .+ η⁻
    @test g .* η⁺ .+ Φ⁺ ≈ g .* η⁻ .+ Φ⁻
    @test column_content(model.tracers.c, new_spacings) ≈ old_content rtol=100eps(FT)
    @test face_column_depths(model.free_surface.displacement.grid) == face_column_depths(model.grid)
    @test !remesh_immersed_top!(model; threshold=1/20, physical_top=true, minimum_top_fraction=1/4)

    grid_fitted_model = remeshing_model(FT, arch, GridFittedVerticalBoundaries; vertical_coordinate=ZStarCoordinate())
    @test_throws ArgumentError remesh_immersed_top!(grid_fitted_model; physical_top=true)

    return nothing
end

function test_remesh_immersed_top_validation(FT, arch, Boundary)
    @test_throws ArgumentError remesh_immersed_top!(remeshing_model(FT, arch, Boundary; vertical_coordinate=ZCoordinate()))
    @test_throws ArgumentError remesh_immersed_top!(remeshing_model(FT, arch, Boundary; top_pressure=nothing, vertical_coordinate=ZStarCoordinate()))
    @test_throws ArgumentError remesh_immersed_top!(remeshing_model(FT, arch, Boundary; buoyancy=nothing, vertical_coordinate=ZStarCoordinate()))

    underlying_grid = RectilinearGrid(arch, FT; size=(2, 2, 2), extent=(1, 1, 1))
    grid = ImmersedBoundaryGrid(underlying_grid, Boundary(; bottom_height=-1, top_height=-1/2))
    @test_throws ArgumentError remesh_immersed_top!(NonhydrostaticModel(grid; buoyancy=BuoyancyTracer(), tracers=:b))
    return nothing
end

@testset "Immersed top remeshing" begin
    for arch in archs, FT in float_types
        A = typeof(arch)
        for Boundary in (GridFittedVerticalBoundaries, PartialCellVerticalBoundaries)
            @testset "$Boundary set_top_height! [$FT, $A]"    test_set_top_height_matches_new_grid(FT, arch, Boundary)
            @testset "$Boundary remap_vertically! [$FT, $A]"  test_remap_vertically_conserves_content(FT, arch, Boundary)
            @testset "$Boundary z-star column remesh [$FT, $A]" test_zstar_column_remesh(FT, arch, Boundary)
            @testset "$Boundary remesh_immersed_top! [$FT, $A]" test_remesh_immersed_top(FT, arch, Boundary)
            @testset "$Boundary remesh rest state [$FT, $A]"    test_remesh_immersed_top_rest_state(FT, arch, Boundary)
            @testset "$Boundary remesh between faces [$FT, $A]" test_remesh_immersed_top_between_faces(FT, arch, Boundary)
            @testset "$Boundary remesh checkpoint [$FT, $A]"    test_remesh_immersed_top_checkpoint(FT, arch, Boundary)
            @testset "$Boundary remesh active cells map [$FT, $A]" test_remesh_immersed_top_active_cells_map(FT, arch, Boundary)
            @testset "$Boundary remesh validation [$FT, $A]"    test_remesh_immersed_top_validation(FT, arch, Boundary)
        end
        @testset "remesh to the physical top [$FT, $A]" test_remesh_immersed_top_physical_top(FT, arch)
    end
end
