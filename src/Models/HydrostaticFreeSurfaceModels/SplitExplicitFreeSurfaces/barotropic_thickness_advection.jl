#####
##### Column thickness changes on moving grids
#####
##### The barotropic transport satisfies `∂t U = H ∂t ū + ū ∂t H`, where `ū` is the column velocity. The substeps evolve
##### `V = U - ū (H - H⁰)`, which has the pressure gradient and the slow forcing only, and the free surface is advanced
##### with `V + ū (H - H⁰)`. `H⁰` is the column depth at the start of the sub-cycle. Since the thickness change is taken
##### from the substeps' own free surface it does not lag, and a uniform flow stays uniform.

# The fields are added to the filtered state of moving grids only
materialize_thickness_advection(grid, velocities, free_surface, bcs) = NamedTuple()

thickness_advection_fields(state) =
    haskey(state, :η⁰) ? (; state.ū, state.v̄, state.Aˣ, state.Aʸ, state.η⁰, state.η⁻) : nothing

function materialize_thickness_advection(grid::MutableGridOfSomeKind, velocities, free_surface, bcs)
    ū  = Field{Face, Center, Nothing}(grid, boundary_conditions = bcs.U)
    v̄  = Field{Center, Face, Nothing}(grid, boundary_conditions = bcs.V)
    Aˣ = Field{Face, Center, Nothing}(grid, boundary_conditions = bcs.U) # ū (H - H⁰)
    Aʸ = Field{Center, Face, Nothing}(grid, boundary_conditions = bcs.V)
    η⁰ = free_surface_displacement_field(velocities, free_surface, grid) # η at the start of the sub-cycle
    η⁻ = free_surface_displacement_field(velocities, free_surface, grid) # η at the previous substep
    return (; ū, v̄, Aˣ, Aʸ, η⁰, η⁻)
end

#####
##### Column velocities
#####

compute_column_velocities!(::Nothing, grid, model) = nothing

function compute_column_velocities!(thickness_advection, grid, model)
    ū, v̄ = thickness_advection.ū, thickness_advection.v̄
    u, v = model.transport_velocities.u, model.transport_velocities.v # the velocities before this step
    moving = model.vertical_coordinate isa ZStarCoordinate
    @apply_regionally launch!(architecture(grid), grid, :xy, _compute_column_velocities!, ū, v̄, grid, u, v, moving)
    fill_halo_regions!((ū, v̄))
    return nothing
end

@kernel function _compute_column_velocities!(ū, v̄, grid, u, v, moving)
    i, j = @index(Global, NTuple)

    U = zero(grid)
    V = zero(grid)

    for k in 1:grid.Nz
        @inbounds U += Δzᶠᶜᶜ(i, j, k, grid) * u[i, j, k] * !peripheral_node(i, j, k, grid, Face(), Center(), Center())
        @inbounds V += Δzᶜᶠᶜ(i, j, k, grid) * v[i, j, k] * !peripheral_node(i, j, k, grid, Center(), Face(), Center())
    end

    Hᶠᶜ = column_depthᶠᶜᵃ(i, j, grid)
    Hᶜᶠ = column_depthᶜᶠᵃ(i, j, grid)

    @inbounds ū[i, j, 1] = ifelse(moving & (Hᶠᶜ != 0), U / Hᶠᶜ, zero(grid))
    @inbounds v̄[i, j, 1] = ifelse(moving & (Hᶜᶠ != 0), V / Hᶜᶠ, zero(grid))
end

initialize_thickness_advection!(::Nothing, η) = nothing

function initialize_thickness_advection!(thickness_advection, η)
    parent(thickness_advection.η⁰) .= parent(η)
    parent(thickness_advection.η⁻) .= parent(η)
    return nothing
end

#####
##### Change of the column depth at velocity points
#####

# Interpolation to faces; topology-aware when the halos are not filled between substeps. The topology-aware differences
# are defined on underlying grids only (an immersed grid would fall back to reading the halos), while `f` needs `grid`.
@inline topology_grid(grid) = grid
@inline topology_grid(ibg::IBG) = ibg.underlying_grid
@inline evaluate_on(i, j, k, _grid, grid, f, args...) = f(i, j, k, grid, args...)

@inline x_face_mean(i, j, k, grid, ::Val{true}, f, args...) = ℑxᶠᵃᵃ(i, j, k, grid, f, args...)
@inline y_face_mean(i, j, k, grid, ::Val{true}, f, args...) = ℑyᵃᶠᵃ(i, j, k, grid, f, args...)

@inline x_face_mean(i, j, k, grid, ::Val{false}, f, args...) =
    f(i, j, k, grid, args...) - δxTᶠᵃᵃ(i, j, k, topology_grid(grid), evaluate_on, grid, f, args...) / 2

@inline y_face_mean(i, j, k, grid, ::Val{false}, f, args...) =
    f(i, j, k, grid, args...) - δyTᵃᶠᵃ(i, j, k, topology_grid(grid), evaluate_on, grid, f, args...) / 2

# Free surface change since the start of the sub-cycle, and its value extrapolated half a substep ahead,
# which centres the advection of the forward-backward scheme
@inline free_surface_change(i, j, k, grid, η, η⁰) = @inbounds η[i, j, k] - η⁰[i, j, k]
@inline extrapolated_free_surface_change(i, j, k, grid, η, η⁻, η⁰) = @inbounds (3 * η[i, j, k] - η⁻[i, j, k]) / 2 - η⁰[i, j, k]

@inline column_depth_changeᶠᶜ(i, j, k, grid, filled_halos, Δη, args...) = x_face_mean(i, j, k, grid, filled_halos, Δη, args...)
@inline column_depth_changeᶜᶠ(i, j, k, grid, filled_halos, Δη, args...) = y_face_mean(i, j, k, grid, filled_halos, Δη, args...)

# Beneath an immersed top a face stretches with the mean of its two columns, `H = h (σ⁻ + σ⁺) / 2`
@inline function relative_change(i, j, k, grid, Δη, args...)
    h = static_column_depthᶜᶜᵃ(i, j, grid)
    return ifelse(h == 0, zero(grid), Δη(i, j, k, grid, args...) / h)
end

@inline column_depth_changeᶠᶜ(i, j, k, grid::MutableImmersedTopGrid, filled_halos, Δη, args...) =
    static_column_depthᶠᶜᵃ(i, j, grid) * x_face_mean(i, j, k, grid, filled_halos, relative_change, Δη, args...)

@inline column_depth_changeᶜᶠ(i, j, k, grid::MutableImmersedTopGrid, filled_halos, Δη, args...) =
    static_column_depthᶜᶠᵃ(i, j, grid) * y_face_mean(i, j, k, grid, filled_halos, relative_change, Δη, args...)

# Forward-backward substeps store `ū (H - H⁰)`: the free surface kernel cannot read the neighbours of the η it writes
@inline store_thickness_advection!(::Nothing, i, j, grid, filled_halos, η) = nothing

@inline function store_thickness_advection!(thickness_advection, i, j, grid, filled_halos, η)
    (; ū, v̄, Aˣ, Aʸ, η⁰, η⁻) = thickness_advection
    k_top = grid.Nz + 1

    @inbounds Aˣ[i, j, 1] = ū[i, j, 1] * column_depth_changeᶠᶜ(i, j, k_top, grid, filled_halos, extrapolated_free_surface_change, η, η⁻, η⁰)
    @inbounds Aʸ[i, j, 1] = v̄[i, j, 1] * column_depth_changeᶜᶠ(i, j, k_top, grid, filled_halos, extrapolated_free_surface_change, η, η⁻, η⁰)

    return nothing
end

@inline cache_thickness_free_surface!(::Nothing, i, j, k, η) = nothing
@inline cache_thickness_free_surface!(thickness_advection, i, j, k, η) = @inbounds thickness_advection.η⁻[i, j, k] = η[i, j, k]

# The transports that advance the free surface
@inline advancing_Uᶠᶜ(i, j, k, grid, ::Nothing, timestepper, U) = U★(i, j, k, grid, timestepper, U)
@inline advancing_Vᶜᶠ(i, j, k, grid, ::Nothing, timestepper, V) = V★(i, j, k, grid, timestepper, V)
@inline advancing_Uᶠᶜ(i, j, k, grid, ta, timestepper, U) = @inbounds U★(i, j, k, grid, timestepper, U) + ta.Aˣ[i, j, 1]
@inline advancing_Vᶜᶠ(i, j, k, grid, ta, timestepper, V) = @inbounds V★(i, j, k, grid, timestepper, V) + ta.Aʸ[i, j, 1]

# The stages of RungeKutta3Scheme read the previous stage, which they do not write, so nothing is stored. `grid` is
# passed again because the masked differences of immersed grids evaluate their operand on the underlying grid.
@inline stage_Uᶠᶜ(i, j, k, _grid, grid, ::Nothing, filled_halos, U, η) = @inbounds U[i, j, 1]
@inline stage_Vᶜᶠ(i, j, k, _grid, grid, ::Nothing, filled_halos, V, η) = @inbounds V[i, j, 1]

@inline function stage_Uᶠᶜ(i, j, k, _grid, grid, ta, filled_halos, U, η)
    ΔH = column_depth_changeᶠᶜ(i, j, grid.Nz + 1, grid, filled_halos, free_surface_change, η, ta.η⁰)
    return @inbounds U[i, j, 1] + ta.ū[i, j, 1] * ΔH
end

@inline function stage_Vᶜᶠ(i, j, k, _grid, grid, ta, filled_halos, V, η)
    ΔH = column_depth_changeᶜᶠ(i, j, grid.Nz + 1, grid, filled_halos, free_surface_change, η, ta.η⁰)
    return @inbounds V[i, j, 1] + ta.v̄[i, j, 1] * ΔH
end

#####
##### Recovering the transport at the end of the sub-cycle: `U = V + ū (H - H⁰)`
#####

add_thickness_advection!(::Nothing, U, V, grid, η̅) = nothing

function add_thickness_advection!(thickness_advection, U, V, grid, η̅)
    (; ū, v̄, η⁰) = thickness_advection
    fill_halo_regions!(η̅)
    @apply_regionally launch!(architecture(grid), grid, :xy, _add_thickness_advection!, U, V, grid, ū, v̄, η̅, η⁰)
    return nothing
end

@kernel function _add_thickness_advection!(U, V, grid, ū, v̄, η̅, η⁰)
    i, j = @index(Global, NTuple)
    k_top = grid.Nz + 1

    @inbounds U[i, j, 1] += ū[i, j, 1] * column_depth_changeᶠᶜ(i, j, k_top, grid, Val(true), free_surface_change, η̅, η⁰)
    @inbounds V[i, j, 1] += v̄[i, j, 1] * column_depth_changeᶜᶠ(i, j, k_top, grid, Val(true), free_surface_change, η̅, η⁰)
end
