module Advection

using Adapt: Adapt
using KernelAbstractions: @index, @kernel

using ..Architectures: ShardedDistributed, device_mesh, horizontal_axes
using ..MultiRegion: pinned
using Oceananigans: Oceananigans
using Oceananigans.Advection: BoundsPreservation, HCGOrIBG, LeftBias, OnlySelfUpwinding, RightBias, StoredFluxes, VectorInvariant,
                              VectorInvariantSelfVerticalUpwinding, VelocityStencil, WENO,
                              _advective_tracer_flux_x, _advective_tracer_flux_y, _advective_tracer_flux_z,
                              biased_interpolate_xᶠᶜᶜ, biased_interpolate_yᶜᶠᶜ, biased_interpolate_zᶜᶜᶠ,
                              bounds_preserving_limiter, divergence_smoothness, explicit_velocity_scaleᶜᶜᶠ,
                              rescaled_reconstruction, u_smoothness, upwind_biased_product, upwind_stencil, v_smoothness,
                              vector_invariant_flux_Wu, vector_invariant_flux_Wv, weno_differences,
                              δx_u², δx_v², δy_u², δy_v², δˢᵁ, δˢⱽ, δᴿᵁ, δᴿⱽ
using Oceananigans.Architectures: ReactantState, architecture
using Oceananigans.BoundaryConditions: fill_bottom_and_top_halo!
using Oceananigans.Grids: Center, halo_size
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Operators: Axᶠᶜᶜ, Ayᶜᶠᶜ, Azᶜᶜᶠ, V⁻¹ᶜᶜᶜ, δxᶜᵃᵃ, δyᵃᶜᵃ, δzᵃᵃᶜ, ζ₃ᶠᶠᶜ, ℑxᶠᵃᵃ, ℑyᵃᶠᵃ
using Oceananigans.OrthogonalSphericalShellGrids: TripolarGrid
using Oceananigans.TurbulenceClosures: tracer_advecting_velocities
using Oceananigans.Utils: KernelParameters, launch!, rewrap, worksize
using Reactant: Ops, TracedRArray

#####
##### WENO advection from stored fluxes and differences, in hydrostatic models on tripolar grids
#####
##### A tendency kernel evaluates the flux through every face twice, and a WENO stencil evaluates the same differences at
##### neighboring cells. A compiler does not find these repetitions once a kernel is written as operations on shifted
##### arrays. We therefore store the fluxes of tracers, and the operands of the stencils of momentum, before the tendencies.
##### Other grids keep their kernels: their ranges, with Flat dimensions or several panels, are not tested.
#####

const ReactantUnderlyingTripolarGrid = TripolarGrid{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Union{ReactantState, ShardedDistributed}}
const ReactantTripolarGrid = Union{ReactantUnderlyingTripolarGrid,
                                   ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:ReactantUnderlyingTripolarGrid}}

@kernel function _store!(values, grid, f, args)
    i, j, k = @index(Global, NTuple)
    @inbounds values[i, j, k] = f(i, j, k, grid, args...)
end

# The values of `f(i, j, k, grid, args...)` in `ranges`, in an array like that of `field`
function stored(f, ranges, field, args...)
    arch = architecture(field.grid)
    values = rewrap(field.data, zero(parent(field)))
    launch!(arch, field.grid, KernelParameters(ranges...), _store!, values, field.grid, f, args)
    return rewrap(field.data, evaluated_once(arch, parent(values)))
end

evaluated_once(arch, values) = values

# On several devices the compiler would evaluate the values again for every shifted copy that a stencil reads.
# The barrier prevents that.
function evaluated_once(arch::ShardedDistributed, values::TracedRArray)
    x, y = horizontal_axes(arch)
    values, = Ops.optimization_barrier(pinned(values, device_mesh(arch), (x, y, nothing)))
    return values
end

#####
##### Tracers
#####

# Without a limiter of `BoundsPreservation`
const UnboundedWENO = WENO{<:Any, <:Any, <:Any, <:Any, Nothing}

struct StoredTracerFluxes{X, Y, Z}
    x :: X
    y :: Y
    z :: Z
end

Adapt.@adapt_structure StoredTracerFluxes

@inline Oceananigans.Advection.div_Uc(i, j, k, grid, F::StoredTracerFluxes, U, c) =
    V⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, F.x) + δyᵃᶜᵃ(i, j, k, grid, F.y) + δzᵃᵃᶜ(i, j, k, grid, F.z))

function Oceananigans.Models.HydrostaticFreeSurfaceModels.prepare_advection(scheme::UnboundedWENO, grid::ReactantTripolarGrid, model, val_tracer_name::Val{name}) where name
    Nx, Ny, Nz = worksize(grid)
    U, c = tracer_advecting_velocities(model, val_tracer_name), model.tracers[name]
    return StoredTracerFluxes(stored(_advective_tracer_flux_x, (1:Nx+1, 1:Ny, 1:Nz), c, scheme, U.u, c),
                              stored(_advective_tracer_flux_y, (1:Nx, 1:Ny+1, 1:Nz), c, scheme, U.v, c),
                              stored(_advective_tracer_flux_z, (1:Nx, 1:Ny, 1:Nz+1), c, scheme, U.w, c))
end

# The fluxes that `BoundsPreservation` limits, stored if the scheme asks for it. Each face reads the rescaling factor of
# the cells on its two sides, which is evaluated once too.
const StoredBoundedWENO = WENO{<:Any, <:Any, <:Any, <:Any, <:BoundsPreservation{<:Any, <:Any, StoredFluxes}}

function Oceananigans.Advection.update_bounds_preserving_limiter!(scheme::StoredBoundedWENO, grid::ReactantTripolarGrid, c)
    isnothing(c) && return nothing
    θ = scheme.bounds.limiter
    Nx, Ny, Nz = worksize(grid)
    parent(θ) .= parent(stored(bounds_preserving_limiter, (0:Nx+1, 0:Ny+1, 1:Nz), c, scheme, c))
    fill_bottom_and_top_halo!(θ.data, θ.boundary_conditions, θ.indices, (Center(), Center(), Center()), grid)
    return nothing
end

@inline function bounded_tracer_flux_x(i, j, k, grid, scheme, u, c)
    θ = scheme.bounds.limiter
    cᴸ = rescaled_reconstruction(biased_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme, LeftBias,  c), i-1, j, k, grid, θ, c)
    cᴿ = rescaled_reconstruction(biased_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme, RightBias, c), i,   j, k, grid, θ, c)
    return Axᶠᶜᶜ(i, j, k, grid) * upwind_biased_product(@inbounds(u[i, j, k]), cᴸ, cᴿ)
end

@inline function bounded_tracer_flux_y(i, j, k, grid, scheme, v, c)
    θ = scheme.bounds.limiter
    cᴸ = rescaled_reconstruction(biased_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme, LeftBias,  c), i, j-1, k, grid, θ, c)
    cᴿ = rescaled_reconstruction(biased_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme, RightBias, c), i, j,   k, grid, θ, c)
    return Ayᶜᶠᶜ(i, j, k, grid) * upwind_biased_product(@inbounds(v[i, j, k]), cᴸ, cᴿ)
end

@inline function bounded_tracer_flux_z(i, j, k, grid, scheme, w, c)
    θ = scheme.bounds.limiter
    cᴸ = rescaled_reconstruction(biased_interpolate_zᶜᶜᶠ(i, j, k, grid, scheme, LeftBias,  c), i, j, k-1, grid, θ, c)
    cᴿ = rescaled_reconstruction(biased_interpolate_zᶜᶜᶠ(i, j, k, grid, scheme, RightBias, c), i, j, k,   grid, θ, c)
    wᵉ = explicit_velocity_scaleᶜᶜᶠ(i, j, k, grid, scheme, scheme.time_discretization, w) * @inbounds(w[i, j, k])
    return Azᶜᶜᶠ(i, j, k, grid) * upwind_biased_product(wᵉ, cᴸ, cᴿ)
end

function Oceananigans.Models.HydrostaticFreeSurfaceModels.prepare_advection(scheme::StoredBoundedWENO, grid::ReactantTripolarGrid, model, val_tracer_name::Val{name}) where name
    Nx, Ny, Nz = worksize(grid)
    U, c = tracer_advecting_velocities(model, val_tracer_name), model.tracers[name]
    return StoredTracerFluxes(stored(bounded_tracer_flux_x, (1:Nx+1, 1:Ny, 1:Nz), c, scheme, U.u, c),
                              stored(bounded_tracer_flux_y, (1:Nx, 1:Ny+1, 1:Nz), c, scheme, U.v, c),
                              stored(bounded_tracer_flux_z, (1:Nx, 1:Ny, 1:Nz+1), c, scheme, U.w, c))
end

#####
##### Momentum
#####

@inline u_at_vorticity(i, j, k, grid, u, v) = ℑyᵃᶠᵃ(i, j, k, grid, u)
@inline v_at_vorticity(i, j, k, grid, u, v) = ℑxᶠᵃᵃ(i, j, k, grid, v)

const stencil_operands = (; ζ₃ᶠᶠᶜ, δᴿᵁ, δᴿⱽ, δˢᵁ, δˢⱽ, divergence_smoothness, δx_u², δy_u², δx_v², δy_v², u_smoothness, v_smoothness,
                          u_at_vorticity, v_at_vorticity)

struct StoredMomentumOperands{S, F}
    scheme :: S
    operands :: F
end

Adapt.@adapt_structure StoredMomentumOperands

# A velocity component, for which the functions in `stencil_operands` and the vertical flux return stored values
struct VelocityWithOperands{V, F}
    velocity :: V
    operands :: F
end

Base.@propagate_inbounds Base.getindex(u::VelocityWithOperands, i, j, k) = u.velocity[i, j, k]

for f in keys(stencil_operands)
    @eval @inline $(parentmodule(stencil_operands[f])).$f(i, j, k, grid, u::VelocityWithOperands, v::VelocityWithOperands) = @inbounds u.operands.$f[i, j, k]
end

@inline Oceananigans.Advection.vector_invariant_flux_Wu(i, j, k, grid, ::VectorInvariantSelfVerticalUpwinding, W, u::VelocityWithOperands) = @inbounds u.operands.Wu[i, j, k]
@inline Oceananigans.Advection.vector_invariant_flux_Wv(i, j, k, grid, ::VectorInvariantSelfVerticalUpwinding, W, v::VelocityWithOperands) = @inbounds v.operands.Wv[i, j, k]

@inline Oceananigans.Advection.smoothness_differences(i, j, k, grid, scheme, bias, dir, ℓ, ::VelocityStencil, u::VelocityWithOperands, v::VelocityWithOperands) =
    map(f -> weno_differences(scheme, upwind_stencil(i, j, k, grid, scheme, bias, dir, ℓ, f, u, v)), (u_at_vorticity, v_at_vorticity))

@inline with_operands(U, operands) = (u = VelocityWithOperands(U.u, operands), v = VelocityWithOperands(U.v, operands), w = U.w)

@inline Oceananigans.Advection.U_dot_∇u(i, j, k, grid, s::StoredMomentumOperands, U) = Oceananigans.Advection.U_dot_∇u(i, j, k, grid, s.scheme, with_operands(U, s.operands))
@inline Oceananigans.Advection.U_dot_∇v(i, j, k, grid, s::StoredMomentumOperands, U) = Oceananigans.Advection.U_dot_∇v(i, j, k, grid, s.scheme, with_operands(U, s.operands))
@inline Oceananigans.Advection.U_dot_∇u_hydrostatic_metric(i, j, k, grid::HCGOrIBG, s::StoredMomentumOperands, U, V) = Oceananigans.Advection.U_dot_∇u_hydrostatic_metric(i, j, k, grid, s.scheme, U, V)
@inline Oceananigans.Advection.U_dot_∇v_hydrostatic_metric(i, j, k, grid::HCGOrIBG, s::StoredMomentumOperands, U, V) = Oceananigans.Advection.U_dot_∇v_hydrostatic_metric(i, j, k, grid, s.scheme, U, V)

const UpwindedVectorInvariant = VectorInvariant{<:Any, <:Any, <:Any, <:WENO, <:Any, <:WENO, <:WENO, <:WENO, <:OnlySelfUpwinding}

# The operands read one neighbor, and stencils read them in the halos
with_halo(N, H) = H == 0 ? (1:N) : (2-H:N+H-1)

function Oceananigans.Models.HydrostaticFreeSurfaceModels.prepare_advection(scheme::UpwindedVectorInvariant, grid::ReactantTripolarGrid, model)
    Nx, Ny, Nz = worksize(grid)
    Hx, Hy, _ = halo_size(grid)
    (; u, v, w) = model.velocities
    horizontal_ranges = with_halo(grid.Nx, Hx), with_halo(grid.Ny, Hy)
    operands = map(f -> stored(f, (horizontal_ranges..., 1:Nz), u, u, v), stencil_operands)
    Wu = stored(vector_invariant_flux_Wu, (1:Nx, 1:Ny, 1:Nz+1), u, scheme, w, u)
    Wv = stored(vector_invariant_flux_Wv, (1:Nx, 1:Ny, 1:Nz+1), v, scheme, w, v)
    return StoredMomentumOperands(scheme, (; operands..., Wu, Wv))
end

end # module
