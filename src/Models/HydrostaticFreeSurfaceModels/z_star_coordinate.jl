using Oceananigans: prognostic_state, restore_prognostic_state!
using Oceananigans.Grids: AbstractGrid, Flat, column_depthᶜᶠᵃ, column_depthᶠᶜᵃ, halo_size, static_column_depthᶜᶜᵃ, topology
using Oceananigans.ImmersedBoundaries: MutableGridOfSomeKind, stretching_perturbationᶜᶜᵃ, stretching_perturbationᶜᶠᵃ,
                                       stretching_perturbationᶠᶜᵃ, stretching_perturbationᶠᶠᵃ

#####
##### Mutable-specific vertical spacings update
#####

# The easy case
barotropic_transport(free_surface::SplitExplicitFreeSurface) =
    (U = free_surface.filtered_state.Ũ,
     V = free_surface.filtered_state.Ṽ)

# The easy case
barotropic_velocities(free_surface::SplitExplicitFreeSurface) =
    free_surface.barotropic_velocities

# The "harder" case, barotropic velocities are computed on the fly
barotropic_velocities(free_surface) = nothing, nothing
barotropic_transport(free_surface)  = nothing, nothing

"""
$(TYPEDSIGNATURES)

Update z-star grid scaling factors during an AB2 time step.

Copies the free surface height `η` from the model to the grid's internal storage,
then recomputes the stretching perturbations `ε` and factors `σ = 1 + ε` at all staggered locations.
The previous perturbation `εᶜᶜ⁻` is also updated for use in tracer evolution.
"""
function ab2_step_grid!(grid::MutableGridOfSomeKind, model, ztype::ZStarCoordinate, Δt, χ)
    parent(grid.z.εᶜᶜ⁻) .= parent(grid.z.εᶜᶜⁿ)
    update_zstar_scaling!(grid, model.free_surface.displacement)
    return nothing
end

"""
$(TYPEDSIGNATURES)

Update z-star grid scaling factors during a split Runge-Kutta substep.

As `ab2_step_grid!`, so that `εᶜᶜ⁻` holds the stretching perturbation of the previous stage.
"""
function rk_substep_grid!(grid::MutableGridOfSomeKind, model, ztype::ZStarCoordinate, Δt)
    parent(grid.z.εᶜᶜ⁻) .= parent(grid.z.εᶜᶜⁿ)
    update_zstar_scaling!(grid, model.free_surface.displacement)
    return nothing
end

"""
$(TYPEDSIGNATURES)

Store the free surface displacement `η` in `grid.z.ηⁿ` and recompute the stretching
perturbations `ε = η / h` and factors `σ = 1 + ε` at all staggered locations from it.
"""
function update_zstar_scaling!(grid, η)
    arch = architecture(grid)
    parameters = surface_kernel_parameters(grid)
    launch!(arch, grid, parameters, _update_grid_free_surface!, grid, η)
    # the face scalings read `ηⁿ` in neighbouring columns, so they are computed in a second pass
    launch!(arch, grid, parameters, _update_grid_scaling!, grid)
    return nothing
end

@kernel function _update_grid_free_surface!(grid, η)
    i, j = @index(Global, NTuple)
    @inbounds grid.z.ηⁿ[i, j, 1] = η[i, j, grid.Nz+1]
end

@kernel function _update_grid_scaling!(grid)
    i, j = @index(Global, NTuple)
    update_grid_scaling!(grid.z, i, j, grid)
end

@inline function update_grid_scaling!(z_coordinate, i, j, grid)
    εᶜᶜ = stretching_perturbationᶜᶜᵃ(i, j, 1, grid, z_coordinate.ηⁿ)
    εᶠᶜ = stretching_perturbationᶠᶜᵃ(i, j, 1, grid, z_coordinate.ηⁿ)
    εᶜᶠ = stretching_perturbationᶜᶠᵃ(i, j, 1, grid, z_coordinate.ηⁿ)
    εᶠᶠ = stretching_perturbationᶠᶠᵃ(i, j, 1, grid, z_coordinate.ηⁿ)

    @inbounds begin
        z_coordinate.εᶜᶜⁿ[i, j, 1] = εᶜᶜ
        z_coordinate.εᶠᶜⁿ[i, j, 1] = εᶠᶜ
        z_coordinate.εᶜᶠⁿ[i, j, 1] = εᶜᶠ
        z_coordinate.εᶠᶠⁿ[i, j, 1] = εᶠᶠ

        z_coordinate.σᶜᶜⁿ[i, j, 1] = 1 + εᶜᶜ
        z_coordinate.σᶠᶜⁿ[i, j, 1] = 1 + εᶠᶜ
        z_coordinate.σᶜᶠⁿ[i, j, 1] = 1 + εᶜᶠ
        z_coordinate.σᶠᶠⁿ[i, j, 1] = 1 + εᶠᶠ

        z_coordinate.σ⁻¹ᶜᶜⁿ[i, j, 1] = 1 / (1 + εᶜᶜ)
        z_coordinate.σ⁻¹ᶠᶜⁿ[i, j, 1] = 1 / (1 + εᶠᶜ)
        z_coordinate.σ⁻¹ᶜᶠⁿ[i, j, 1] = 1 / (1 + εᶜᶠ)
        z_coordinate.σ⁻¹ᶠᶠⁿ[i, j, 1] = 1 / (1 + εᶠᶠ)
    end
end

"""
    update_grid_vertical_velocity!(velocities, model, grid::MutableGridOfSomeKind, ::ZStarCoordinate;
                                   parameters=surface_kernel_parameters(grid))

Compute the time derivative of the z-star grid stretching factor `∂t_σ`.

For z-star coordinates, `∂t_σ = -∇·U / H` where `U` is the barotropic transport
and `H` is the static column depth. This represents the rate of change of the
vertical grid spacing due to free surface motion.

The barotropic transport is obtained from `barotropic_velocities` for prognostic
velocities or `barotropic_transport` for transport velocities (which may differ
when using split-explicit free surface).
"""
function update_grid_vertical_velocity!(velocities, model, grid::MutableGridOfSomeKind, ::ZStarCoordinate; parameters=surface_kernel_parameters(grid))

    # the barotropic velocities are retrieved from the free surface model for a
    # SplitExplicitFreeSurface and are calculated for other free surface models
    # Here we distinguish between the model (prognostic) velocities and the transport velocities
    # used to advect tracers...
    if parent(velocities.u) === parent(model.velocities.u)
        U, V = barotropic_velocities(model.free_surface)
    else
        U, V = barotropic_transport(model.free_surface)
    end

    u, v, _ = velocities
    ∂t_σ    = grid.z.∂t_σ
    Fη      = model.forcing.η

    # Update the time derivative of the vertical spacing,
    # No need to fill the halo as the scaling is updated _IN_ the halos through the parameters
    launch!(architecture(grid), grid, parameters, _update_grid_vertical_velocity!, ∂t_σ, grid, U, V, u, v, Fη, model.clock, fields(model))

    return nothing
end

@kernel function _update_grid_vertical_velocity!(∂t_σ, grid, U, V, u, v, Fη, clock, fields)
    i, j = @index(Global, NTuple)
    kᴺ = size(grid, 3)

    hᶜᶜ = static_column_depthᶜᶜᵃ(i, j, grid)

    # ∂(η / H)/∂t = - ∇ ⋅ ∫udz / H
    δU = δxᶜᵃᵃ(i, j, kᴺ, grid, Δy_qᶠᶜᶜ, barotropic_U, U, u)
    δV = δyᵃᶜᵃ(i, j, kᴺ, grid, Δx_qᶜᶠᶜ, barotropic_V, V, v)

    δh_U = (δU + δV) * Az⁻¹ᶜᶜᶜ(i, j, kᴺ, grid)
    fη   = Fη(i, j, kᴺ+1, grid, clock, fields)

    @inbounds ∂t_σ[i, j, 1] = ifelse(hᶜᶜ == 0, zero(grid), (- δh_U + fη) / hᶜᶜ)
end

#####
##### Multiply by grid scaling
#####

# fallback
scale_by_stretching_factor!(Gⁿ, tracers, grid) = nothing

"""
$(TYPEDSIGNATURES)

Multiply tracer tendencies by the grid stretching factor `σ` for z-star coordinates.

For z-star coordinates, the evolved quantity is `σ * c` rather than `c` alone.
This function scales tendencies after they are computed so that the time-stepping
advances `σ * c` correctly.
"""
function scale_by_stretching_factor!(Gⁿ, tracers, grid::MutableGridOfSomeKind)
    scale_by_stretching_factor!(Gⁿ, grid, Val(propertynames(tracers)))
    return nothing
end

@inline scale_by_stretching_factor!(Gⁿ, grid, ::Val{()}) = nothing

@inline function scale_by_stretching_factor!(Gⁿ, grid, ::Val{names}) where names
    name = first(names)
    launch!(architecture(grid), grid, :xyz, _scale_by_stretching_factor!, Gⁿ[name], grid)
    scale_by_stretching_factor!(Gⁿ, grid, Val(Base.tail(names)))
    return nothing
end

@kernel function _scale_by_stretching_factor!(G, grid)
    i, j, k = @index(Global, NTuple)
    @inbounds G[i, j, k] *= σⁿ(i, j, k, grid, Center(), Center(), Center())
end

#####
##### Reconcile vertical coordinate
#####

"""
$(TYPEDSIGNATURES)

Reconcile the vertical coordinate with the current free surface displacement.

For `ZCoordinate` (static grids), this is a no-op.
For `ZStarCoordinate`, recomputes the grid stretching factors `σ` from the
free surface height (we assume that `∂t_σ = 0`).
"""
reconcile_vertical_coordinate!(::ZCoordinate, model, grid) = nothing

function reconcile_vertical_coordinate!(::ZStarCoordinate, model, grid::MutableGridOfSomeKind)
    update_zstar_scaling!(grid, model.free_surface.displacement)
    parent(grid.z.εᶜᶜ⁻) .= parent(grid.z.εᶜᶜⁿ)
    return nothing
end

#####
##### Checkpointing
#####

Oceananigans.prognostic_state(::ZCoordinate, grid) = nothing
Oceananigans.restore_prognostic_state!(::ZCoordinate, grid, ::Nothing) = ZCoordinate()

function Oceananigans.prognostic_state(::ZStarCoordinate, grid)
    z = grid.z
    return (ηⁿ   = prognostic_state(z.ηⁿ),
            εᶜᶜⁿ = prognostic_state(z.εᶜᶜⁿ),
            εᶠᶜⁿ = prognostic_state(z.εᶠᶜⁿ),
            εᶜᶠⁿ = prognostic_state(z.εᶜᶠⁿ),
            εᶠᶠⁿ = prognostic_state(z.εᶠᶠⁿ),
            εᶜᶜ⁻ = prognostic_state(z.εᶜᶜ⁻))
end

function Oceananigans.restore_prognostic_state!(::ZStarCoordinate, grid, from)
    z = grid.z
    restore_prognostic_state!(z.ηⁿ,   from.ηⁿ)
    restore_prognostic_state!(z.εᶜᶜⁿ, from.εᶜᶜⁿ)
    restore_prognostic_state!(z.εᶠᶜⁿ, from.εᶠᶜⁿ)
    restore_prognostic_state!(z.εᶜᶠⁿ, from.εᶜᶠⁿ)
    restore_prognostic_state!(z.εᶠᶠⁿ, from.εᶠᶠⁿ)
    restore_prognostic_state!(z.εᶜᶜ⁻, from.εᶜᶜ⁻)
    parent(z.σᶜᶜⁿ) .= 1 .+ parent(z.εᶜᶜⁿ)
    parent(z.σᶠᶜⁿ) .= 1 .+ parent(z.εᶠᶜⁿ)
    parent(z.σᶜᶠⁿ) .= 1 .+ parent(z.εᶜᶠⁿ)
    parent(z.σᶠᶠⁿ) .= 1 .+ parent(z.εᶠᶠⁿ)
    parent(z.σ⁻¹ᶜᶜⁿ) .= 1 ./ parent(z.σᶜᶜⁿ)
    parent(z.σ⁻¹ᶠᶜⁿ) .= 1 ./ parent(z.σᶠᶜⁿ)
    parent(z.σ⁻¹ᶜᶠⁿ) .= 1 ./ parent(z.σᶜᶠⁿ)
    parent(z.σ⁻¹ᶠᶠⁿ) .= 1 ./ parent(z.σᶠᶠⁿ)
    return ZStarCoordinate()
end
