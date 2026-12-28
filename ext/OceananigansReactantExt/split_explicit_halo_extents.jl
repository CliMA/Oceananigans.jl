#####
##### Narrower halo extents for split-explicit hydrostatic models on serial and sharded Reactant
#####
##### On CPUs and GPUs (and on Reactant with MPI), the velocities are computed in the halos to avoid halo fills.
##### On serial and sharded Reactant, one XLA program steps the global arrays, and computing in the halos instead
##### reads halo values that are later overwritten (loop-carried dependencies XLA cannot remove) and, on sharded
##### grids, adds collective permutes. These methods compute in the interior and fill the halos once afterwards.
#####

using KernelAbstractions: @index, @kernel

using Oceananigans: fields
using Oceananigans.Advection: BoundsPreservingWENO, FluxFormAdvection
using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.DistributedComputations: synchronize_communication!
using Oceananigans.Fields: Field
using Oceananigans.Grids: Center, Face, Flat, Open, Periodic, TwoSided, column_depthᶜᶠᵃ, column_depthᶠᶜᵃ,
                          immersed_inactive_node, immersed_peripheral_node, surface_kernel_parameters, topology
using Oceananigans.ImmersedBoundaries: ActiveInteriorIBG
using Oceananigans.Models.HydrostaticFreeSurfaceModels: HydrostaticFreeSurfaceModels, SplitExplicitFreeSurface,
                                                        ZStarCoordinate, compute_transport_velocities!,
                                                        update_transport_velocities!, update_vertical_velocities!
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: SplitExplicitFreeSurfaces,
                                                                                  barotropic_corrector_kernel_parameters
using Oceananigans.Operators: Δzᶜᶠᶜ, Δzᶠᶜᶜ
using Oceananigans.Utils: KernelParameters, launch!

using ..Grids: SerialReactantGrid

const SerialOrShardedReactantGrid = Union{SerialReactantGrid, ShardedGrid}

const SerialOrShardedReactantHFSM = Union{
    HydrostaticFreeSurfaceModel{<:Any, <:Any, <:ReactantState},
    HydrostaticFreeSurfaceModel{<:Any, <:Any, <:ShardedDistributed},
}

has_open_side(topology) = false
has_open_side(::Type{TwoSided{L, R}}) where {L, R} = (L === Open) | (R === Open)

# Open boundaries step their halos and the active cells map holds halo cells, so these keep the default extents
function computes_velocities_in_interior(grid)
    Tx, Ty, _ = topology(grid)
    return !(grid isa ActiveInteriorIBG) && !has_open_side(Tx) && !has_open_side(Ty)
end

has_bounds_preserving_advection(scheme) = false
has_bounds_preserving_advection(::BoundsPreservingWENO) = true
has_bounds_preserving_advection(scheme::FluxFormAdvection) =
    has_bounds_preserving_advection(scheme.x) | has_bounds_preserving_advection(scheme.y) | has_bounds_preserving_advection(scheme.z)
has_bounds_preserving_advection(advection::NamedTuple) = any(has_bounds_preserving_advection, values(advection))

# Tracer advection reads the transport velocities on the faces of the interior, unless the
# vertical coordinate or a bounds-preserving scheme reads them in the halos
narrows_transport_velocities(model) = computes_velocities_in_interior(model.grid) &&
                                      !(model.vertical_coordinate isa ZStarCoordinate) &&
                                      !has_bounds_preserving_advection(model.advection)

#####
##### Velocity halos and the barotropic correction
#####

function HydrostaticFreeSurfaceModels.fill_velocity_halos_before_correction!(u, v, model, grid::SerialOrShardedReactantGrid,
                                                                            ::SplitExplicitFreeSurface)
    computes_velocities_in_interior(grid) || fill_halo_regions!((u, v), model.clock, fields(model); async=true)
    return nothing
end

function HydrostaticFreeSurfaceModels.fill_velocity_halos_after_correction!(u, v, model, grid::SerialOrShardedReactantGrid,
                                                                           ::SplitExplicitFreeSurface)
    computes_velocities_in_interior(grid) && fill_halo_regions!((u, v), model.clock, fields(model); async=true)
    return nothing
end

function SplitExplicitFreeSurfaces.barotropic_split_explicit_corrector_parameters(grid::SerialOrShardedReactantGrid)
    if computes_velocities_in_interior(grid)
        return (:xy, :xyz)
    else
        return (surface_kernel_parameters(grid), barotropic_corrector_kernel_parameters(grid; include_vertical_halos=true))
    end
end

#####
##### Diagnostic vertical velocity: computed in the interior, and its halos filled for the closures
#####

# Filling the halos of `w` reproduces the values computed from continuity only in periodic directions.
# On other sides the boundary conditions set the halos, and momentum advection on boundary faces reads them.
periodic_or_flat(topology) = false
periodic_or_flat(::Type{Periodic}) = true
periodic_or_flat(::Type{Flat}) = true

function computes_vertical_velocity_in_interior(grid)
    Tx, Ty, _ = topology(grid)
    return computes_velocities_in_interior(grid) && periodic_or_flat(Tx) && periodic_or_flat(Ty)
end

HydrostaticFreeSurfaceModels.vertical_velocity_kernel_parameters(grid::SerialOrShardedReactantGrid, vertical_coordinate) =
    computes_vertical_velocity_in_interior(grid) ? :xy : surface_kernel_parameters(grid)

HydrostaticFreeSurfaceModels.vertical_velocity_kernel_parameters(grid::SerialOrShardedReactantGrid, ::ZStarCoordinate) =
    surface_kernel_parameters(grid)

function HydrostaticFreeSurfaceModels.fill_vertical_velocity_halos!(w, grid::SerialOrShardedReactantGrid, vertical_coordinate, model)
    computes_vertical_velocity_in_interior(grid) && fill_halo_regions!(w, model.clock, fields(model); async=true)
    return nothing
end

HydrostaticFreeSurfaceModels.fill_vertical_velocity_halos!(w, grid::SerialOrShardedReactantGrid, ::ZStarCoordinate, model) = nothing

#####
##### Split-explicit transport velocities on the faces that tracer advection reads
#####

function transport_u_kernel_parameters(grid)
    Nx, Ny, Nz = size(grid)
    Tx, _, _ = topology(grid)
    ii = ifelse(Tx == Flat, 1:Nx, 1:Nx+1)
    return KernelParameters(ii, 1:Ny, 1:Nz)
end

function transport_v_kernel_parameters(grid)
    Nx, Ny, Nz = size(grid)
    _, Ty, _ = topology(grid)
    jj = ifelse(Ty == Flat, 1:Ny, 1:Ny+1)
    return KernelParameters(1:Nx, jj, 1:Nz)
end

function transport_U_kernel_parameters(grid)
    Nx, Ny, _ = size(grid)
    Tx, _, _ = topology(grid)
    ii = ifelse(Tx == Flat, 1:Nx, 1:Nx+1)
    return KernelParameters(ii, 1:Ny)
end

function transport_V_kernel_parameters(grid)
    Nx, Ny, _ = size(grid)
    _, Ty, _ = topology(grid)
    jj = ifelse(Ty == Flat, 1:Ny, 1:Ny+1)
    return KernelParameters(1:Nx, jj)
end

@kernel function _copy_transport_velocity!(dst, src)
    i, j, k = @index(Global, NTuple)
    @inbounds dst[i, j, k] = src[i, j, k]
end

copy_transport_velocity!(dst::Field, src::Field, parameters) =
    launch!(architecture(dst), dst.grid, parameters, _copy_transport_velocity!, dst, src)

copy_transport_velocity!(dst, src, parameters) = nothing

function HydrostaticFreeSurfaceModels.update_transport_velocities!(model::SerialOrShardedReactantHFSM,
                                                                  free_surface::SplitExplicitFreeSurface)
    transport_velocities = model.transport_velocities
    velocities = model.velocities

    narrows_transport_velocities(model) ||
        return update_transport_velocities!(transport_velocities, velocities, free_surface)

    parent(transport_velocities.u) === parent(velocities.u) && return nothing

    grid = model.grid
    copy_transport_velocity!(transport_velocities.u, velocities.u, transport_u_kernel_parameters(grid))
    copy_transport_velocity!(transport_velocities.v, velocities.v, transport_v_kernel_parameters(grid))

    # A split-explicit free surface rebuilds `w̃` from continuity, so `w` is not stashed
    return nothing
end

@kernel function _compute_barotropic_u!(U̅, grid, u)
    i, j = @index(Global, NTuple)
    @inbounds U̅[i, j, 1] = Δzᶠᶜᶜ(i, j, 1, grid) * u[i, j, 1]
    for k in 2:grid.Nz
        @inbounds U̅[i, j, 1] += Δzᶠᶜᶜ(i, j, k, grid) * u[i, j, k]
    end
end

@kernel function _compute_barotropic_v!(V̅, grid, v)
    i, j = @index(Global, NTuple)
    @inbounds V̅[i, j, 1] = Δzᶜᶠᶜ(i, j, 1, grid) * v[i, j, 1]
    for k in 2:grid.Nz
        @inbounds V̅[i, j, 1] += Δzᶜᶠᶜ(i, j, k, grid) * v[i, j, k]
    end
end

@kernel function _compute_split_explicit_transport_u!(ũ, grid, Ũ, u, U̅)
    i, j, k = @index(Global, NTuple)
    Hᶠᶜ = column_depthᶠᶜᵃ(i, j, grid)
    immersedᶠᶜᶜ = immersed_peripheral_node(i, j, k, grid, Face(), Center(), Center()) |
                  immersed_inactive_node(i, j, k, grid, Face(), Center(), Center())
    δuᵢ = @inbounds Ũ[i, j, 1] - U̅[i, j, 1]
    u_correction = ifelse(Hᶠᶜ == 0, zero(grid), δuᵢ / Hᶠᶜ)
    @inbounds ũ[i, j, k] = ifelse(immersedᶠᶜᶜ, zero(grid), u[i, j, k] + u_correction)
end

@kernel function _compute_split_explicit_transport_v!(ṽ, grid, Ṽ, v, V̅)
    i, j, k = @index(Global, NTuple)
    Hᶜᶠ = column_depthᶜᶠᵃ(i, j, grid)
    immersedᶜᶠᶜ = immersed_peripheral_node(i, j, k, grid, Center(), Face(), Center()) |
                  immersed_inactive_node(i, j, k, grid, Center(), Face(), Center())
    δvⱼ = @inbounds Ṽ[i, j, 1] - V̅[i, j, 1]
    v_correction = ifelse(Hᶜᶠ == 0, zero(grid), δvⱼ / Hᶜᶠ)
    @inbounds ṽ[i, j, k] = ifelse(immersedᶜᶠᶜ, zero(grid), v[i, j, k] + v_correction)
end

function HydrostaticFreeSurfaceModels.compute_transport_velocities!(model::SerialOrShardedReactantHFSM,
                                                                   free_surface::SplitExplicitFreeSurface)
    narrows_transport_velocities(model) ||
        return invoke(compute_transport_velocities!, Tuple{Any, SplitExplicitFreeSurface}, model, free_surface)

    grid = model.grid
    arch = architecture(grid)

    # As in the default method, source and destination may alias
    u = model.transport_velocities.u
    v = model.transport_velocities.v
    ũ, ṽ, _ = model.transport_velocities
    Ũ = free_surface.filtered_state.Ũ
    Ṽ = free_surface.filtered_state.Ṽ
    U̅ = free_surface.filtered_state.U̅
    V̅ = free_surface.filtered_state.V̅

    synchronize_communication!(Ũ)
    synchronize_communication!(Ṽ)

    launch!(arch, grid, transport_U_kernel_parameters(grid), _compute_barotropic_u!, U̅, grid, u)
    launch!(arch, grid, transport_V_kernel_parameters(grid), _compute_barotropic_v!, V̅, grid, v)
    launch!(arch, grid, transport_u_kernel_parameters(grid), _compute_split_explicit_transport_u!, ũ, grid, Ũ, u, U̅)
    launch!(arch, grid, transport_v_kernel_parameters(grid), _compute_split_explicit_transport_v!, ṽ, grid, Ṽ, v, V̅)

    update_vertical_velocities!(model.transport_velocities, model.vertical_coordinate, grid, model; parameters = :xy)

    return nothing
end
