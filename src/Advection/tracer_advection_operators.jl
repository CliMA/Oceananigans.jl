using Oceananigans.Operators: V⁻¹ᶜᶜᶜ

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
##### Tracer advection relative to the cell
#####

"""
    CellRelativeTracer(c, r, i, j, k)

The tracer `c` and the residual `r` of its compensated sum, less their values in cell `(i, j, k)`.
The difference of two nearby values of `c` is exact, so the result carries no round-off from the size of `c`.
"""
struct CellRelativeTracer{C, R, T}
    c :: C
    r :: R
    cᵢ :: T
    rᵢ :: T
end

@inline CellRelativeTracer(c, r, i, j, k) = @inbounds CellRelativeTracer(c, r, c[i, j, k], r[i, j, k])

@inline Base.getindex(a::CellRelativeTracer, i, j, k) = @inbounds (a.c[i, j, k] - a.cᵢ) + (a.r[i, j, k] - a.rᵢ)

"""
$(TYPEDSIGNATURES)

Calculate the divergence of the flux of a tracer `c`, whose compensated sum has the residual `r`, relative to its
value `cᵢ` in the cell,

```
1/V * [δxᶜᵃᵃ(Ax * u * ℑxᶠᵃᵃ(c - cᵢ)) + δyᵃᶜᵃ(Ay * v * ℑyᵃᶠᵃ(c - cᵢ)) + δzᵃᵃᶜ(Az * w * ℑzᵃᵃᶠ(c - cᵢ))]
```

which is ``𝛁⋅(𝐯 c) - c 𝛁⋅𝐯``. Each flux of the flux form is a rounded product of a transport and the whole of `c`,
which leaves an error of the size of the spacing of `c` every time step where the transports do not diverge; here
the fluxes are products with differences of `c`. Whoever uses this form adds `- c 𝛁⋅𝐯` from the known change of
the cell volume. Without a residual this is the flux form.
"""
@inline div_Uc(i, j, k, grid, advection, U, c, r) = div_Uc(i, j, k, grid, advection, U, CellRelativeTracer(c, r, i, j, k))
@inline div_Uc(i, j, k, grid, advection, U, c, ::Nothing) = div_Uc(i, j, k, grid, advection, U, c)
