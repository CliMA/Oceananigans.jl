include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.ImmersedBoundaries: GridFittedVerticalBoundaries, PartialCellVerticalBoundaries, immersed_cell, bottom_height_interior, mask_immersed_field!,
                                       set_top_height!, wet_vertical_spacings, remap_vertically!
using Oceananigans.Models: remesh_immersed_top!, update_top_pressure!, grounded_ice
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
capped_column(x, y) = x < remeshing_domain_length / 6 ? -2 : 0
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

function test_floating_top_pressure(FT, arch, Boundary)
    reference_buoyancy(x, y, z) = 1e-4 * z
    top_pressure = TopPressure((; b = reference_buoyancy))
    model = remeshing_model(FT, arch, Boundary; top_pressure, timestepper=:SplitRungeKutta3, vertical_coordinate=ZStarCoordinate())
    grid = model.grid

    # Reference tracers are evaluated on the unstretched grid, as by `TopPressure`
    b = CenterField(grid.underlying_grid)
    set!(b, reference_buoyancy)
    set!(model, b=reference_buoyancy, η=remeshing_free_surface)
    ice_draft = Field{Center, Center, Nothing}(grid)
    set!(ice_draft, (x, y) -> -capped_top(x, y))
    top_pressure_state(model) = surface_state(model)[3]

    Φ₀ = top_pressure_state(model)
    @test maximum(abs, Φ₀) > 0
    update_top_pressure!(model, ice_draft, (; b))
    @test top_pressure_state(model) ≈ Φ₀ rtol=100eps(FT)

    @test remesh_immersed_top!(model)
    Φ⁺ = top_pressure_state(model)
    update_top_pressure!(model, ice_draft, (; b))
    @test top_pressure_state(model) ≈ Φ⁺ rtol=100eps(FT)

    set!(ice_draft, 0)
    update_top_pressure!(model, ice_draft, (; b))
    open = vec(heights(grid)[2]) .== 0
    @test all(top_pressure_state(model)[open] .== 0)

    return nothing
end

column_value(values) = (x, y, z...) -> values[floor(Int, 6x / remeshing_domain_length) + 1]

function test_remesh_immersed_top_open_and_cap(FT, arch, Boundary)
    free_surface = column_value((1.9, -2.4, 1.9, -1.2, -1.2, -0.6))
    model = remeshing_model(FT, arch, Boundary; timestepper=:SplitRungeKutta3, vertical_coordinate=ZStarCoordinate())
    set!(model, c=(x, y, z) -> 2 + z, η=free_surface)
    @test remesh_immersed_top!(model)
    @test surface_state(model)[2] == repeat(FT[-1, -4, -1, 0, 0, 0], size(model.grid, 2))

    model = remeshing_model(FT, arch, Boundary; timestepper=:SplitRungeKutta3, vertical_coordinate=ZStarCoordinate())
    set!(model, c=(x, y, z) -> 2 + z, η=free_surface)
    ice_draft = Field{Center, Center, Nothing}(model.grid)
    set!(ice_draft, column_value((0, 3, 1, 1, 0, 1)))
    g = model.free_surface.gravitational_acceleration

    η⁻, top⁻, Φ⁻ = surface_state(model)
    old_spacings = wet_vertical_spacings(model.tracers.c)
    old_content = column_content(model.tracers.c, old_spacings)

    @test remesh_immersed_top!(model; ice_draft)

    η⁺, top⁺, Φ⁺ = surface_state(model)
    opened = (top⁺ .== 0) .& (top⁻ .< 0)
    @test top⁺ == repeat(FT[0, -4, -1, -1, 0, -1], size(model.grid, 2))
    @test top⁺ .+ η⁺ ≈ top⁻ .+ η⁻
    @test all(Φ⁺[opened] .== 0)
    @test (g .* η⁺ .+ Φ⁺)[.!opened] ≈ (g .* η⁻ .+ Φ⁻)[.!opened]
    @test column_content(model.tracers.c, wet_vertical_spacings(model.tracers.c)) ≈ old_content rtol=100eps(FT)
    @test !remesh_immersed_top!(model; ice_draft)

    return nothing
end

function test_remesh_immersed_top_opens_without_ice(FT, arch, Boundary)
    top_height = column_value((-1, -1, -1, 0, 0, 0))
    free_surface = column_value((0.8, 0.3, 0.8, 0, 0, 0))
    model = remeshing_model(FT, arch, Boundary; top_height, timestepper=:SplitRungeKutta3, vertical_coordinate=ZStarCoordinate())
    set!(model, c=(x, y, z) -> 2 + z, η=free_surface)
    ice_draft = Field{Center, Center, Nothing}(model.grid)
    set!(ice_draft, column_value((0, 0, 1, 0, 0, 0)))

    η⁻, top⁻, Φ⁻ = surface_state(model)
    old_content = column_content(model.tracers.c, wet_vertical_spacings(model.tracers.c))

    # Ice-free columns open below the threshold
    @test remesh_immersed_top!(model; ice_draft)

    η⁺, top⁺, Φ⁺ = surface_state(model)
    opened = (top⁺ .== 0) .& (top⁻ .< 0)
    @test top⁺ == repeat(FT[0, 0, -1, 0, 0, 0], size(model.grid, 2))
    @test top⁺ .+ η⁺ ≈ top⁻ .+ η⁻
    @test all(Φ⁺[opened] .== 0)
    @test column_content(model.tracers.c, wet_vertical_spacings(model.tracers.c)) ≈ old_content rtol=100eps(FT)
    @test !remesh_immersed_top!(model; ice_draft)

    return nothing
end

# Columns are capped exactly where there is ice, even ice thinner than the top cell
function test_remesh_immersed_top_follows_ice(FT, arch, Boundary; physical_top=false)
    model = remeshing_model(FT, arch, Boundary; timestepper=:SplitRungeKutta3, vertical_coordinate=ZStarCoordinate())
    set!(model, c=(x, y, z) -> 2 + z)
    ice_draft = Field{Center, Center, Nothing}(model.grid)
    set!(ice_draft, column_value((0, 2, 2, 0.1, 0.4, 0)))
    threshold = physical_top ? 1/20 : 1
    remesh(model) = remesh_immersed_top!(model; ice_draft, threshold, physical_top, minimum_top_fraction=1/4)

    η⁻, top⁻, Φ⁻ = surface_state(model)
    old_content = column_content(model.tracers.c, wet_vertical_spacings(model.tracers.c))

    @test remesh(model)

    η⁺, top⁺, Φ⁺ = surface_state(model)
    capped_ice = physical_top ? FT[-0.1, -0.4] : FT[-1, -1]
    @test top⁺ ≈ repeat(FT[0, -2, -2, capped_ice..., 0], size(model.grid, 2))
    @test top⁺ .+ η⁺ ≈ top⁻ .+ η⁻
    @test column_content(model.tracers.c, wet_vertical_spacings(model.tracers.c)) ≈ old_content rtol=100eps(FT)
    @test face_column_depths(model.free_surface.displacement.grid) == face_column_depths(model.grid)

    # The water above the base of thin ice does not reopen the column
    @test !remesh(model)

    set!(ice_draft, 0)
    @test remesh(model)
    @test all(surface_state(model)[2] .== 0)

    return nothing
end

total_volume(model) = sum(surface_state(model)[2] .+ surface_state(model)[1] .+ 5)
total_content(c) = Array(interior(compute!(Field(Integral(c)))))[1]

function test_remesh_immersed_top_open_and_cap_while_time_stepping(FT, arch, Boundary)
    reference_buoyancy(x, y, z) = 1e-4 * z
    top_pressure = TopPressure((; b = reference_buoyancy))
    Nramp, Nhold = 20, 40

    for timestepper in (:SplitRungeKutta3, :QuasiAdamsBashforth2)
        model = remeshing_model(FT, arch, Boundary; top_height=capped_column, top_pressure, timestepper, vertical_coordinate=ZStarCoordinate())
        b = CenterField(model.grid.underlying_grid)
        set!(b, reference_buoyancy)
        set!(model, b=reference_buoyancy, c=(x, y, z) -> 2 + z)
        ice_draft = Field{Center, Center, Nothing}(model.grid)
        first_column = 1:size(model.grid, 1):size(model.grid, 1) * size(model.grid, 2)
        V₀ = total_volume(model)
        C₀ = total_content(model.tracers.c)

        # Ramp the draft of the first column from 2 to 0 (open), then from 0 to 2 (cap)
        for (d⁻, d⁺) in ((2, 0), (0, 2))
            finite = true
            volume_conserved = true
            ice_free_columns_unloaded = true
            above_bottom = true

            for n in 1:Nramp+Nhold
                d = d⁻ + (d⁺ - d⁻) * min(n / Nramp, 1)
                set!(ice_draft, column_value((d, 0, 0, 0, 0, 0)))
                update_top_pressure!(model, ice_draft, (; b))
                remesh_immersed_top!(model; ice_draft)
                time_step!(model, 2minutes)

                η, top, Φ = surface_state(model)
                finite &= all(isfinite, η) & all(isfinite, Array(interior(model.velocities.u)))
                volume_conserved &= isapprox(total_volume(model), V₀; rtol=1000eps(FT))
                ice_free = (top .== 0) .& (vec(Array(interior(ice_draft))) .== 0)
                ice_free_columns_unloaded &= all(Φ[ice_free] .== 0)
                above_bottom &= all(top .+ η .> -5)
            end

            η, top, Φ = surface_state(model)
            @test finite
            @test volume_conserved
            @test ice_free_columns_unloaded
            @test above_bottom
            @test total_content(model.tracers.c) ≈ C₀
            @test d⁺ == 0 ? all(top[first_column] .== 0) : all(top[first_column] .< 0)
        end
    end

    return nothing
end

# Draft of a vertical ice front at `xᶠ` with draft `dᶠ` east of the first column, which keeps a draft of 2
function advancing_front_draft(xᶠ, dᶠ)
    Δx = remeshing_domain_length / 6
    return ntuple(i -> i == 1 ? 2 : dᶠ * clamp(xᶠ / Δx - (i - 1), 0, 1), 6)
end

function test_remesh_immersed_top_advancing_and_retreating_front(FT, arch, Boundary)
    reference_buoyancy(x, y, z) = 1e-4 * z
    top_pressure = TopPressure((; b = reference_buoyancy))
    Δx = remeshing_domain_length / 6
    dᶠ = 5//2
    Nramp, Nhold = 40, 60

    for timestepper in (:SplitRungeKutta3, :QuasiAdamsBashforth2)
        model = remeshing_model(FT, arch, Boundary; top_height=capped_column, top_pressure, timestepper, vertical_coordinate=ZStarCoordinate())
        b = CenterField(model.grid.underlying_grid)
        set!(b, reference_buoyancy)
        set!(model, b=reference_buoyancy, c=(x, y, z) -> 2 + z)
        ice_draft = Field{Center, Center, Nothing}(model.grid)
        Nx, Ny = size(model.grid, 1), size(model.grid, 2)
        column(i) = i:Nx:Nx*Ny
        V₀ = total_volume(model)
        C₀ = total_content(model.tracers.c)

        # The front advances over columns 2 and 3, then retreats to the first column
        for (x⁻, x⁺, covered) in ((Δx, 3Δx, 1:3), (3Δx, Δx, 1:1))
            finite = true
            volume_conserved = true
            ice_free_columns_unloaded = true
            above_bottom = true

            for n in 1:Nramp+Nhold
                xᶠ = x⁻ + (x⁺ - x⁻) * min(n / Nramp, 1)
                set!(ice_draft, column_value(advancing_front_draft(xᶠ, dᶠ)))
                update_top_pressure!(model, ice_draft, (; b))
                remesh_immersed_top!(model; ice_draft)
                time_step!(model, 2minutes)

                η, top, Φ = surface_state(model)
                finite &= all(isfinite, η) & all(isfinite, Array(interior(model.velocities.u)))
                volume_conserved &= isapprox(total_volume(model), V₀; rtol=1000eps(FT))
                ice_free = (top .== 0) .& (vec(Array(interior(ice_draft))) .== 0)
                ice_free_columns_unloaded &= all(Φ[ice_free] .== 0)
                above_bottom &= all(top .+ η .> -5)
            end

            top = surface_state(model)[2]
            @test finite
            @test volume_conserved
            @test ice_free_columns_unloaded
            @test above_bottom
            @test total_content(model.tracers.c) ≈ C₀
            @test all(i -> all(top[column(i)] .< 0), covered)
            @test all(i -> all(top[column(i)] .== 0), last(covered)+1:Nx)
        end
    end

    return nothing
end

function test_remesh_immersed_top_flux_switching(FT, arch, Boundary)
    reference_buoyancy(x, y, z) = 1e-4 * z
    top_pressure = TopPressure((; b = reference_buoyancy))
    Qᵗ, Qⁱ = -1e-3, 3e-3
    c_bcs = FieldBoundaryConditions(top=FluxBoundaryCondition(Qᵗ), immersed=ImmersedBoundaryCondition(top=FluxBoundaryCondition(Qⁱ)))
    Nramp, Nhold = 20, 40
    Δt = 2minutes

    for timestepper in (:SplitRungeKutta3, :QuasiAdamsBashforth2)
        model = remeshing_model(FT, arch, Boundary; top_height=capped_column, top_pressure, timestepper,
                                vertical_coordinate=ZStarCoordinate(), boundary_conditions=(; c=c_bcs))
        b = CenterField(model.grid.underlying_grid)
        set!(b, reference_buoyancy)
        set!(model, b=reference_buoyancy)
        ice_draft = Field{Center, Center, Nothing}(model.grid)
        first_column = 1:size(model.grid, 1):size(model.grid, 1) * size(model.grid, 2)
        Az = remeshing_domain_length / size(model.grid, 1) * 2kilometers / size(model.grid, 2)
        expected_content = zero(FT)
        budget_closed = true

        # Ramp the draft of the first column from 2 to 0 (open), then from 0 to 2 (cap)
        for (d⁻, d⁺) in ((2, 0), (0, 2))
            for n in 1:Nramp+Nhold
                d = d⁻ + (d⁺ - d⁻) * min(n / Nramp, 1)
                set!(ice_draft, column_value((d, 0, 0, 0, 0, 0)))
                update_top_pressure!(model, ice_draft, (; b))
                remesh_immersed_top!(model; ice_draft)

                # Positive surface fluxes leave the fluid, positive immersed-top fluxes enter it
                top = surface_state(model)[2]
                expected_content += Δt * Az * sum(ifelse.(top .== 0, -Qᵗ, Qⁱ))
                time_step!(model, Δt)
                budget_closed &= isapprox(total_content(model.tracers.c), expected_content; rtol=sqrt(eps(FT)))
            end

            top = surface_state(model)[2]
            @test budget_closed
            @test d⁺ == 0 ? all(top[first_column] .== 0) : all(top[first_column] .< 0)
        end
    end

    return nothing
end

function test_remesh_immersed_top_momentum_flux_switching(FT, arch, Boundary)
    reference_buoyancy(x, y, z) = 1e-4 * z
    top_pressure = TopPressure((; b = reference_buoyancy))
    τᵗ, τⁱ = -1e-4, 3e-4
    v_bcs = FieldBoundaryConditions(top=FluxBoundaryCondition(τᵗ), immersed=ImmersedBoundaryCondition(top=FluxBoundaryCondition(τⁱ)))
    Nramp, Nhold = 20, 40
    Δt = 2minutes

    # AB2 does not conserve momentum on a z-star grid whose free surface moves, even without remeshing
    for timestepper in (:SplitRungeKutta3,)
        model = remeshing_model(FT, arch, Boundary; top_height=capped_column, top_pressure, timestepper, momentum_advection=nothing,
                                vertical_coordinate=ZStarCoordinate(), boundary_conditions=(; v=v_bcs))
        b = CenterField(model.grid.underlying_grid)
        set!(b, reference_buoyancy)
        set!(model, b=reference_buoyancy)
        ice_draft = Field{Center, Center, Nothing}(model.grid)
        Az = remeshing_domain_length / size(model.grid, 1) * 2kilometers / size(model.grid, 2)
        expected_momentum = zero(FT)
        budget_closed = true

        for (d⁻, d⁺) in ((2, 0), (0, 2))
            for n in 1:Nramp+Nhold
                d = d⁻ + (d⁺ - d⁻) * min(n / Nramp, 1)
                set!(ice_draft, column_value((d, 0, 0, 0, 0, 0)))
                update_top_pressure!(model, ice_draft, (; b))
                remesh_immersed_top!(model; ice_draft)

                top = surface_state(model)[2]
                expected_momentum += Δt * Az * sum(ifelse.(top .== 0, -τᵗ, τⁱ))
                time_step!(model, Δt)
                budget_closed &= isapprox(total_content(model.velocities.v), expected_momentum; rtol=sqrt(eps(FT)))
            end

            @test budget_closed
        end
    end

    return nothing
end

grounded_column(x, y) = x < remeshing_domain_length / 6 ? -4 : x < remeshing_domain_length / 2 ? -2 : 0
column_thicknesses(model) = surface_state(model)[2] .+ surface_state(model)[1] .- vec(heights(model.grid)[1])

function grounding_model(FT, arch, Boundary; top_height, timestepper=:SplitRungeKutta3, active_cells_map=false)
    reference_buoyancy(x, y, z) = 1e-4 * z
    top_pressure = TopPressure((; b = reference_buoyancy))
    model = remeshing_model(FT, arch, Boundary; top_height, top_pressure, timestepper, active_cells_map, vertical_coordinate=ZStarCoordinate())
    b = CenterField(model.grid.underlying_grid)
    set!(b, reference_buoyancy)
    set!(model, b=reference_buoyancy, c=(x, y, z) -> 2 + z)
    return model, (; b)
end

grounded_ice_node(i, j, k, grid, ice_draft) = grounded_ice(i, j, grid, ice_draft)

function test_grounded_top_pressure(FT, arch, Boundary)
    model, reference_tracers = grounding_model(FT, arch, Boundary; top_height=grounded_column)
    ice_draft = Field{Center, Center, Nothing}(model.grid)
    Nx, Ny = size(model.grid, 1), size(model.grid, 2)
    first_column = 1:Nx:Nx*Ny

    load(d) = (set!(ice_draft, column_value((d, 2, 2, 0, 0, 0))); update_top_pressure!(model, ice_draft, reference_tracers); surface_state(model)[3])

    # The floating base is limited to the top of the film, one reference cell above the bottom
    Φᶠ = load(4)
    @test load(5)[first_column] == Φᶠ[first_column]
    @test load(7)[first_column] == Φᶠ[first_column]
    @test all(load(3)[first_column] .< Φᶠ[first_column])

    # Ice is grounded where its floating base lies at or below the top of the film
    grounded(d) = (set!(ice_draft, column_value((d, 2, 2, 0, 0, 0)));
                   vec(Array(interior(compute!(Field(KernelFunctionOperation{Center, Center, Nothing}(grounded_ice_node, model.grid, ice_draft)))))))
    @test findall(grounded(5) .> 0) == first_column
    @test findall(grounded(4) .> 0) == first_column
    @test !any(grounded(3) .> 0)

    # Grounded ice at rest on the film is not remeshed
    load(5)
    @test !remesh_immersed_top!(model; ice_draft)
    @test all(heights(model.grid)[2][first_column] .== -4)

    return nothing
end

function test_remesh_immersed_top_retreating_grounding_line(FT, arch, Boundary)
    Nramp, Nhold = 40, 80

    for timestepper in (:SplitRungeKutta3, :QuasiAdamsBashforth2)
        model, reference_tracers = grounding_model(FT, arch, Boundary; top_height=grounded_column, timestepper)
        ice_draft = Field{Center, Center, Nothing}(model.grid)
        Nx, Ny = size(model.grid, 1), size(model.grid, 2)
        first_column = 1:Nx:Nx*Ny
        V = sum(column_thicknesses(model))
        C = total_content(model.tracers.c)
        finite = true
        budget_closed = true
        remeshes = 0

        # Thin the grounded ice of the first column from a draft of 5 to 2
        for n in 1:Nramp+Nhold
            d = 5 - 3 * min(n / Nramp, 1)
            set!(ice_draft, column_value((d, 2, 2, 0, 0, 0)))
            update_top_pressure!(model, ice_draft, reference_tracers)
            remeshes += remesh_immersed_top!(model; ice_draft)
            time_step!(model, 2minutes)
            finite &= all(isfinite, surface_state(model)[1]) & all(isfinite, Array(interior(model.velocities.u)))
            budget_closed &= isapprox(sum(column_thicknesses(model)), V; rtol=1000eps(FT)) &
                             isapprox(total_content(model.tracers.c), C; rtol=sqrt(eps(FT)))
        end

        η, top, Φ = surface_state(model)
        @test remeshes > 0
        @test finite
        @test budget_closed
        @test all(top[first_column] .> -4)
        @test all(top[first_column] .+ η[first_column] .> -3)
    end

    return nothing
end

function test_remesh_immersed_top_advancing_grounding_line(FT, arch, Boundary)
    Nramp, Nhold = 40, 80

    for timestepper in (:SplitRungeKutta3, :QuasiAdamsBashforth2)
        model, reference_tracers = grounding_model(FT, arch, Boundary; top_height=capped_top, timestepper)
        ice_draft = Field{Center, Center, Nothing}(model.grid)
        Nx, Ny = size(model.grid, 1), size(model.grid, 2)
        first_column = 1:Nx:Nx*Ny
        V = sum(column_thicknesses(model))
        C = total_content(model.tracers.c)
        finite = true
        budget_closed = true
        film = true

        # Thicken the floating ice of the first column from a draft of 2 to beyond the full depth of 5
        for n in 1:Nramp+Nhold
            d = 2 + 4 * min(n / Nramp, 1)
            set!(ice_draft, column_value((d, 2, 2, 0, 0, 0)))
            update_top_pressure!(model, ice_draft, reference_tracers)
            remesh_immersed_top!(model; ice_draft)
            time_step!(model, 2minutes)
            finite &= all(isfinite, surface_state(model)[1]) & all(isfinite, Array(interior(model.velocities.u)))
            budget_closed &= isapprox(sum(column_thicknesses(model)), V; rtol=1000eps(FT)) &
                             isapprox(total_content(model.tracers.c), C; rtol=sqrt(eps(FT)))
            film &= all(heights(model.grid)[2][first_column] .≥ -4)
        end

        η, top, Φ = surface_state(model)
        @test finite
        @test budget_closed
        @test film
        @test all(top[first_column] .== -4)
        @test all(column_thicknesses(model)[first_column] .> 0)
    end

    return nothing
end

function test_remesh_immersed_top_retreat_active_cells_map(FT, arch, Boundary)
    models = map((false, true)) do active_cells_map
        model, reference_tracers = grounding_model(FT, arch, Boundary; top_height=grounded_column, active_cells_map)
        ice_draft = Field{Center, Center, Nothing}(model.grid)
        set!(ice_draft, column_value((2, 2, 2, 0, 0, 0)))
        update_top_pressure!(model, ice_draft, reference_tracers)
        for _ in 1:20
            remesh_immersed_top!(model; ice_draft)
            time_step!(model, 2minutes)
        end
        return model
    end
    model, active_model = models

    @test all(heights(model.grid)[2][1, :] .> -4)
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
            @testset "$Boundary floating top pressure [$FT, $A]"   test_floating_top_pressure(FT, arch, Boundary)
            @testset "$Boundary remesh open and cap [$FT, $A]"  test_remesh_immersed_top_open_and_cap(FT, arch, Boundary)
            @testset "$Boundary remesh opens without ice [$FT, $A]" test_remesh_immersed_top_opens_without_ice(FT, arch, Boundary)
            @testset "$Boundary remesh follows ice [$FT, $A]" test_remesh_immersed_top_follows_ice(FT, arch, Boundary)
            @testset "$Boundary remesh open and cap while time stepping [$FT, $A]" test_remesh_immersed_top_open_and_cap_while_time_stepping(FT, arch, Boundary)
            @testset "$Boundary remesh advancing and retreating front [$FT, $A]" test_remesh_immersed_top_advancing_and_retreating_front(FT, arch, Boundary)
            @testset "$Boundary remesh flux switching [$FT, $A]" test_remesh_immersed_top_flux_switching(FT, arch, Boundary)
            @testset "$Boundary remesh momentum flux switching [$FT, $A]" test_remesh_immersed_top_momentum_flux_switching(FT, arch, Boundary)
            @testset "$Boundary grounded top pressure [$FT, $A]"  test_grounded_top_pressure(FT, arch, Boundary)
            @testset "$Boundary remesh retreating grounding line [$FT, $A]" test_remesh_immersed_top_retreating_grounding_line(FT, arch, Boundary)
            @testset "$Boundary remesh advancing grounding line [$FT, $A]" test_remesh_immersed_top_advancing_grounding_line(FT, arch, Boundary)
            @testset "$Boundary remesh retreat active cells map [$FT, $A]" test_remesh_immersed_top_retreat_active_cells_map(FT, arch, Boundary)
            @testset "$Boundary remesh validation [$FT, $A]"    test_remesh_immersed_top_validation(FT, arch, Boundary)
        end
        @testset "remesh to the physical top [$FT, $A]" test_remesh_immersed_top_physical_top(FT, arch)
        @testset "remesh physical top follows ice [$FT, $A]" test_remesh_immersed_top_follows_ice(FT, arch, PartialCellVerticalBoundaries; physical_top=true)
    end
end
