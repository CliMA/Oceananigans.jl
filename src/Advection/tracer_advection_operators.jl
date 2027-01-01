using Oceananigans.Fields: XFaceField, YFaceField, ZFaceField
using Oceananigans.Grids: topology
using Oceananigans.Operators: V⁻¹ᶜᶜᶜ
using Oceananigans.Utils: launch!, worksize, KernelParameters
using KernelAbstractions: @index, @kernel

@inline _advective_tracer_flux_x(i, j, k, grid, scheme, U, c) = advective_tracer_flux_x(i, j, k, grid, scheme, TimeSteppers.time_discretization(scheme), U, c)
@inline _advective_tracer_flux_y(i, j, k, grid, scheme, V, c) = advective_tracer_flux_y(i, j, k, grid, scheme, TimeSteppers.time_discretization(scheme), V, c)
@inline _advective_tracer_flux_z(i, j, k, grid, scheme, W, c) = advective_tracer_flux_z(i, j, k, grid, scheme, TimeSteppers.time_discretization(scheme), W, c)

#####
##### Fallback tracer fluxes!
#####

# Fallback for `nothing` advection
@inline _advective_tracer_flux_x(i, j, k, grid, ::Nothing, args...) = zero(grid)
@inline _advective_tracer_flux_y(i, j, k, grid, ::Nothing, args...) = zero(grid)
@inline _advective_tracer_flux_z(i, j, k, grid, ::Nothing, args...) = zero(grid)

#####
##### Tracer advection operator
#####

# Divergence of advective tracer `fluxes` computed once per face, at `ccc`
@inline function div_Uc(i, j, k, grid, advection, U, c)
    δF = (δxᶜᵃᵃ(i, j, k, grid, _advective_tracer_flux_x, advection, U.u, c) +
          δyᵃᶜᵃ(i, j, k, grid, _advective_tracer_flux_y, advection, U.v, c) +
          δzᵃᵃᶜ(i, j, k, grid, _advective_tracer_flux_z, advection, U.w, c))

    # Dividing by the volume after to avoid keeping in the registers the metrics during the flux computation
    return V⁻¹ᶜᶜᶜ(i, j, k, grid) * δF
end

# Fallbacks for zero velocities, zero tracer and `nothing` advection
@inline div_Uc(i, j, k, grid, advection, ::ZeroU, c) = zero(grid)
@inline div_Uc(i, j, k, grid, advection, U, ::ZeroField) = zero(grid)
@inline div_Uc(i, j, k, grid, advection, ::ZeroU, ::ZeroField) = zero(grid)

@inline div_Uc(i, j, k, grid, ::Nothing, U, c) = zero(grid)
@inline div_Uc(i, j, k, grid, ::Nothing, ::ZeroU, c) = zero(grid)
@inline div_Uc(i, j, k, grid, ::Nothing, U, ::ZeroField) = zero(grid)
@inline div_Uc(i, j, k, grid, ::Nothing, ::ZeroU, ::ZeroField) = zero(grid)

#####
##### Tracer advection from fluxes computed once per face
#####

# The advective flux of `c` through the face (i, j, k) in each direction, the fluxes whose differences
# `div_Uc(i, j, k, grid, advection, U, c)` takes. Schemes with their own `div_Uc` extend these with the
# fluxes that divergence is built from, so that the two paths agree.
@inline advective_tracer_face_flux_x(i, j, k, grid, advection, U, c) = _advective_tracer_flux_x(i, j, k, grid, advection, U.u, c)
@inline advective_tracer_face_flux_y(i, j, k, grid, advection, U, c) = _advective_tracer_flux_y(i, j, k, grid, advection, U.v, c)
@inline advective_tracer_face_flux_z(i, j, k, grid, advection, U, c) = _advective_tracer_flux_z(i, j, k, grid, advection, U.w, c)

# Fields at the x, y and z faces of `grid` to hold the advective fluxes of one tracer
advective_tracer_flux_fields(grid) = (x = XFaceField(grid), y = YFaceField(grid), z = ZFaceField(grid))

# The faces the interior cells' divergences read: one more than the cells in every non-Flat direction
function face_flux_kernel_parameters(grid)
    faces = worksize(grid) .+ (topology(grid) .!= Flat)
    return KernelParameters(faces, (0, 0, 0))
end

@kernel function _compute_advective_tracer_fluxes!(Fx, Fy, Fz, grid, advection, U, c)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Fx[i, j, k] = advective_tracer_face_flux_x(i, j, k, grid, advection, U, c)
        Fy[i, j, k] = advective_tracer_face_flux_y(i, j, k, grid, advection, U, c)
        Fz[i, j, k] = advective_tracer_face_flux_z(i, j, k, grid, advection, U, c)
    end
end

# Compute the advective fluxes of `c` through every face of `grid` once, into `fluxes = (; x, y, z)`.
# `div_Uc(i, j, k, grid, fluxes)` then equals `div_Uc(i, j, k, grid, advection, U, c)`, which computes
# each face twice. Bounds-preserving limiters must be updated for `c` and `U` first. With an adaptive
# vertically implicit discretization the fluxes are the explicit part, as in `div_Uc`.
function compute_advective_tracer_fluxes!(fluxes, grid, advection, U, c)
    launch!(architecture(grid), grid, face_flux_kernel_parameters(grid), _compute_advective_tracer_fluxes!,
            fluxes.x, fluxes.y, fluxes.z, grid, advection, U, c)
    return nothing
end

"""
$(TYPEDSIGNATURES)

Calculate the divergence of advective tracer `fluxes = (; x, y, z)` computed once per face, which ends up at
the location `ccc`.
"""
@inline function div_Uc(i, j, k, grid, fluxes::NamedTuple{(:x, :y, :z)})
    δF = δxᶜᵃᵃ(i, j, k, grid, fluxes.x) + δyᵃᶜᵃ(i, j, k, grid, fluxes.y) + δzᵃᵃᶜ(i, j, k, grid, fluxes.z)
    return V⁻¹ᶜᶜᶜ(i, j, k, grid) * δF
end
