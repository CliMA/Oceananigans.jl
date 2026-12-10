using Oceananigans.Operators: V⁻¹ᶜᶜᶜ
using Oceananigans.Grids: topology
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

"""
$(TYPEDSIGNATURES)

Calculate the divergence of the flux of a tracer quantity ``c`` being advected by
a velocity field, ``𝛁⋅(𝐯 c)``,

```
1/V * [δxᶜᵃᵃ(Ax * u * ℑxᶠᵃᵃ(c)) + δyᵃᶜᵃ(Ay * v * ℑyᵃᶠᵃ(c)) + δzᵃᵃᶜ(Az * w * ℑzᵃᵃᶠ(c))]
```
which ends up at the location `ccc`.
"""
@inline function div_Uc(i, j, k, grid, advection, U, c)
    ∇F = (δxᶜᵃᵃ(i, j, k, grid, _advective_tracer_flux_x, advection, U.u, c) +
          δyᵃᶜᵃ(i, j, k, grid, _advective_tracer_flux_y, advection, U.v, c) +
          δzᵃᵃᶜ(i, j, k, grid, _advective_tracer_flux_z, advection, U.w, c))

    # Dividing by the volume after to avoid keeping in the registers the metrics during the flux computation
    return V⁻¹ᶜᶜᶜ(i, j, k, grid) * ∇F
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

@kernel function _compute_advective_tracer_fluxes!(Fx, Fy, Fz, grid, advection, U, c)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Fx[i, j, k] = _advective_tracer_flux_x(i, j, k, grid, advection, U.u, c)
        Fy[i, j, k] = _advective_tracer_flux_y(i, j, k, grid, advection, U.v, c)
        Fz[i, j, k] = _advective_tracer_flux_z(i, j, k, grid, advection, U.w, c)
    end
end

"""
$(TYPEDSIGNATURES)

Compute the advective fluxes of tracer `c` by velocities `U` through every cell face of `grid`, once per face,
into `fluxes = (; x, y, z)`: fields at `(Face, Center, Center)`, `(Center, Face, Center)` and `(Center, Center, Face)`.
"""
function compute_advective_tracer_fluxes!(fluxes, grid, advection, U, c)
    faces = worksize(grid) .+ (topology(grid) .!= Flat) # the far face of the last cell included
    launch!(architecture(grid), grid, KernelParameters(faces, (0, 0, 0)), _compute_advective_tracer_fluxes!,
            fluxes.x, fluxes.y, fluxes.z, grid, advection, U, c)
    return nothing
end

"""
$(TYPEDSIGNATURES)

Calculate the divergence of advective tracer `fluxes = (; x, y, z)` computed once per face, which ends up at
the location `ccc`.
"""
@inline function div_Uc(i, j, k, grid, fluxes::NamedTuple{(:x, :y, :z)})
    ∇F = δxᶜᵃᵃ(i, j, k, grid, fluxes.x) + δyᵃᶜᵃ(i, j, k, grid, fluxes.y) + δzᵃᵃᶜ(i, j, k, grid, fluxes.z)
    return V⁻¹ᶜᶜᶜ(i, j, k, grid) * ∇F
end
