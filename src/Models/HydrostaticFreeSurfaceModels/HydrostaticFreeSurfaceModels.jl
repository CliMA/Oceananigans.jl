module HydrostaticFreeSurfaceModels

export
    HydrostaticFreeSurfaceModel,
    ExplicitFreeSurface, ImplicitFreeSurface, SplitExplicitFreeSurface,
    PrescribedVelocityFields, ZStarCoordinate, ZCoordinate

using Adapt: Adapt
using DocStringExtensions: TYPEDFIELDS
using KernelAbstractions: @index, @kernel

using Oceananigans: Oceananigans, fields, prognostic_fields
using Oceananigans.Advection: Advection, cell_advection_timescale
using Oceananigans.Architectures: Architectures, architecture, on_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!, step_boundary_conditions!
using Oceananigans.Coriolis: Coriolis
using Oceananigans.DistributedComputations: DistributedComputations
using Oceananigans.Fields: Fields, ZFaceField
using Oceananigans.Grids: Grids, AbstractGrid, OrthogonalSphericalShellGrid, Periodic, RectilinearGrid,
                          StaticVerticalDiscretization, surface_kernel_parameters
using Oceananigans.Models: Models, default_free_surface_boundary_conditions, materialize_free_surface
using Oceananigans.Operators: Δzᶜᶠᶜ, Δzᶠᶜᶜ
using Oceananigans.Simulations: Simulations, timestepper
using Oceananigans.TimeSteppers: TimeSteppers, MultiStageTimeStepper, QuasiAdamsBashforth2TimeStepper, SplitRungeKuttaName,
                                 SSPRungeKutta3TimeStepper, SplitRungeKuttaTimeStepper, step_lagrangian_particles!,
                                 substep_lagrangian_particles!,
                                 update_lagrangian_particle_state!
using Oceananigans.TurbulenceClosures: TurbulenceClosures
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: TKEBasedVerticalDiffusivities
using Oceananigans.Utils: Utils, @apply_regionally, foreach_name, launch!, SIGNATURES, TYPEDSIGNATURES

# The only grid type that can support an FFT implicit free-surface solver
const XYRegularStaticRG = RectilinearGrid{<:Any, <:Any, <:Any, <:Any, <:StaticVerticalDiscretization, <:Number, <:Any, <:Any, <:Any, <:Number}

abstract type AbstractFreeSurface{E, G} end

struct ZCoordinate end
struct ZStarCoordinate end

Base.summary(::ZStarCoordinate) = "ZStarCoordinate"
Base.show(io::IO, c::ZStarCoordinate) = print(io, summary(c))

#####
##### Utilities to compute the vertically integrated ``barotropic'' velocities
#####

# If U and V are prognostic (for example in `SplitExplicitFreeSurface`), we use them
@inline barotropic_U(i, j, k, grid, U, u) = @inbounds U[i, j, 1]
@inline barotropic_V(i, j, k, grid, V, v) = @inbounds V[i, j, 1]

# convenience for when we do not have prognostic `U` and `V`
@inline barotropic_U(i, j, k, grid, u) = barotropic_U(i, j, k, grid, nothing, u)
@inline barotropic_V(i, j, k, grid, v) = barotropic_V(i, j, k, grid, nothing, v)

# If either U or V are not available, we compute them
@inline function barotropic_U(i, j, k′, grid, ::Nothing, u)
    U = zero(grid)
    for k in 1:size(grid, 3)
        @inbounds U += u[i, j, k] * Δzᶠᶜᶜ(i, j, k, grid)
    end
    return U
end

@inline function barotropic_V(i, j, k′, grid, ::Nothing, v)
    V = zero(grid)
    for k in 1:size(grid, 3)
        @inbounds V += v[i, j, k] * Δzᶜᶠᶜ(i, j, k, grid)
    end
    return V
end

#####
##### HydrostaticFreeSurfaceModel definition
#####

function free_surface_displacement_field(velocities, free_surface, grid; boundary_conditions = nothing)
    Nz = size(grid, 3)
    indices = (:, :, Nz + 1)
    if isnothing(boundary_conditions)
        return ZFaceField(grid; indices)
    else
        bcs = boundary_conditions
        @apply_regionally windowed = windowed_bc(bcs, Nz)
        return ZFaceField(grid; indices, boundary_conditions = windowed)
    end
end

windowed_bc(bcs, Nz) = FieldBoundaryConditions((:, :, Nz+1:Nz+1), bcs.west, bcs.east, bcs.south, bcs.north, bcs.bottom, bcs.top, bcs.immersed)

free_surface_displacement_field(velocities, ::Nothing, grid) = nothing

# Fallback
reconcile_free_surface!(free_surface, grid, clock, velocities) = nothing

# Transport velocity computation
function compute_transport_velocities! end

#####
##### Hooks that let an architecture choose where the velocity halos are filled and how far into the halos
##### the diagnostic and transport velocities are computed. The defaults are the choices for CPUs and GPUs.
#####

# By default the horizontal velocity halos are filled before the tracer tendencies, and the barotropic correction
# keeps them consistent by also correcting the halos.
fill_velocity_halos_before_correction!(u, v, model, grid, free_surface) =
    fill_halo_regions!((u, v), model.clock, fields(model); async=true)

fill_velocity_halos_after_correction!(u, v, model, grid, free_surface) = nothing

# By default `w` is computed over the halos, so its halos need no fill before the closure fields are computed.
vertical_velocity_kernel_parameters(grid, vertical_coordinate) = surface_kernel_parameters(grid)
fill_vertical_velocity_halos!(w, grid, vertical_coordinate, model) = nothing

update_transport_velocities!(model, free_surface) =
    update_transport_velocities!(model.transport_velocities, model.velocities, free_surface)

#####
##### Hooks for grids with an operator that computes the volume fluxes through the faces from the evolved velocities.
##### Continuity, the free surface and tracer advection then use the velocities normal to the faces, held in
##### `model.volume_fluxes`. By default there are none: the evolved velocities are the normal velocities.
#####

# Throws an error if the free surface or the vertical coordinate cannot use separate volume fluxes
materialize_volume_fluxes(grid, velocities, free_surface, vertical_coordinate) = nothing

# The velocities whose divergence gives `w`. May exchange halos, so it is called outside `@apply_regionally`
compute_volume_flux_velocities!(::Nothing, velocities) = velocities

# Replace the evolved velocities in `transport_velocities` by the normal velocities, for the same time level
replace_transport_velocities!(transport_velocities, ::Nothing) = nothing

# The depth-integrated normal velocities, computed on every face that the divergence in the interior reads.
# The halos of `U` and `V` are filled
barotropic_flux_velocities(::Nothing, U, V) = (U, V)
compute_barotropic_fluxes!(::Nothing, U, V) = nothing

# Whether `velocities` are the normal velocities that the volume fluxes are computed from, rather than the evolved ones
are_volume_flux_velocities(fluxes, velocities) = false

# Advance the barotropic state through all substeps with a solver that belongs to the volume fluxes, and fill its halos.
# Returns `false`, and does nothing, if there is no such solver for these arguments
advance_barotropic_state!(volume_fluxes, free_surface, model, timestepper, Δτᴮ, Δt, weights, transport_weights) = false

# Hook for free surfaces that restrict the boundary conditions the user may pass
validate_free_surface_boundary_conditions(free_surface, boundary_conditions, grid) = nothing


include("compute_w_from_continuity.jl")
include("hydrostatic_free_surface_field_tuples.jl")

# No free surface
include("nothing_free_surface.jl")

# Explicit free-surface solver functionality
include("explicit_free_surface.jl")

# Split-Explicit free-surface solver functionality
include("SplitExplicitFreeSurfaces/SplitExplicitFreeSurfaces.jl")
using .SplitExplicitFreeSurfaces: SplitExplicitFreeSurfaces, SplitExplicitFreeSurface

# Implicit free-surface solver functionality
include("fft_based_implicit_free_surface_solver.jl")
include("pcg_implicit_free_surface_solver.jl")
include("implicit_free_surface.jl")

# ZStarCoordinate implementation
include("z_star_coordinate.jl")

# Hydrostatic model implementation
include("hydrostatic_free_surface_model.jl")
include("show_hydrostatic_free_surface_model.jl")
include("set_hydrostatic_free_surface_model.jl")

#####
##### AbstractModel interface
#####

Advection.cell_advection_timescale(model::HydrostaticFreeSurfaceModel) = cell_advection_timescale(model.grid, model.velocities)

"""
$(TYPEDSIGNATURES)

Return a flattened `NamedTuple` of the fields in `model.velocities`, `model.free_surface`,
`model.tracers`, and any auxiliary fields for a `HydrostaticFreeSurfaceModel` model.
"""
@inline Oceananigans.fields(model::HydrostaticFreeSurfaceModel) =
    merge(hydrostatic_fields(model.velocities, model.free_surface, model.tracers),
          model.auxiliary_fields,
          biogeochemical_auxiliary_fields(model.biogeochemistry))

Base.@constprop :aggressive constructor_field_names(user_velocities, user_tracers, user_free_surface, auxiliary_fields, biogeochemistry, grid) =
    tuple(:u, :v, :w,
          tracernames(user_tracers)...,
          free_surface_names(user_free_surface, user_velocities, grid)...,
          keys(auxiliary_fields)...,
          keys(biogeochemical_auxiliary_fields(biogeochemistry))...)

"""
$(TYPEDSIGNATURES)

Return a flattened `NamedTuple` of the prognostic fields associated with `HydrostaticFreeSurfaceModel`.
"""
@inline Oceananigans.prognostic_fields(model::HydrostaticFreeSurfaceModel) =
    hydrostatic_prognostic_fields(model.velocities, model.free_surface, model.tracers)

@inline horizontal_velocities(velocities) = (u=velocities.u, v=velocities.v)

# Note: we do not distinguish between prognostic and auxiliary free surface fields
# even though arguably the "filtered state" is an auxiliary part of the free surface state.
@inline free_surface_names(free_surface, velocities, grid) = tuple(:η)
@inline free_surface_names(free_surface::SplitExplicitFreeSurface, velocities, grid) = (:η, :U, :V)

@inline free_surface_fields(free_surface) = (; η=free_surface.displacement)
@inline free_surface_fields(::Nothing) = NamedTuple()
@inline free_surface_fields(free_surface::SplitExplicitFreeSurface) = (η = free_surface.displacement,
                                                                       U = free_surface.barotropic_velocities.U,
                                                                       V = free_surface.barotropic_velocities.V)

@inline hydrostatic_prognostic_fields(velocities, free_surface, tracers) =
    merge(horizontal_velocities(velocities), tracers, free_surface_fields(free_surface))

# Include vertical velocity
@inline hydrostatic_fields(velocities, free_surface, tracers) =
    merge((u=velocities.u, v=velocities.v, w=velocities.w),
          tracers,
          free_surface_fields(free_surface))

displacement(free_surface) = free_surface.displacement
displacement(::Nothing) = nothing

# Unpack model.particles to update particle properties. See Models/LagrangianParticleTracking/LagrangianParticleTracking.jl
TimeSteppers.step_lagrangian_particles!(model::HydrostaticFreeSurfaceModel, Δt) = step_lagrangian_particles!(model.particles, model, Δt)
TimeSteppers.substep_lagrangian_particles!(model::HydrostaticFreeSurfaceModel, Δt, stage) = substep_lagrangian_particles!(model.particles, model, Δt, stage)
TimeSteppers.update_lagrangian_particle_state!(model::HydrostaticFreeSurfaceModel) = update_lagrangian_particle_state!(model.particles, model)

include("boundary_targeted_transport.jl")
include("barotropic_pressure_correction.jl")
include("immersed_top_advective_form_correction.jl")
include("hydrostatic_free_surface_tendency_kernel_functions.jl")
include("compute_hydrostatic_free_surface_tendencies.jl")
include("compute_hydrostatic_free_surface_buffers.jl")
include("compute_hydrostatic_flux_bcs.jl")
include("update_hydrostatic_free_surface_model_state.jl")
include("deferred_barotropic_acceleration.jl")
include("hydrostatic_free_surface_ab2_step.jl")
include("hydrostatic_free_surface_rk_step.jl")
include("hydrostatic_free_surface_ssp_step.jl")
include("cache_hydrostatic_free_surface_tendencies.jl")
include("prescribed_hydrostatic_velocity_fields.jl")
include("single_column_model_mode.jl")
include("slice_ensemble_model_mode.jl")

#####
##### Some diagnostics
#####

include("vertical_vorticity.jl")

end # module
