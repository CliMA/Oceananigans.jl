"""Upwinding treatment of Kinetic Energy Gradient and Divergence fluxes for the Vector Invariant formulation"""
abstract type AbstractUpwindingTreatment end

struct OnlySelfUpwinding{A, U, V, U2, V2} <: AbstractUpwindingTreatment
    cross_scheme    :: A  # advection scheme for cross-reconstructed terms (in both divergence flux and KE gradient)
    δU_stencil      :: U  # stencil used for assessing U-x-difference smoothness
    δV_stencil      :: V  # stencil used for assessing V-y-difference smoothness
    δu²_stencil     :: U2 # stencil used for assessing u²-x-difference smoothness
    δv²_stencil     :: V2 # stencil used for assessing v²-y-difference smoothness
end

"""
    KineticEnergyUpwinding()

Upwinding treatment for the Vector Invariant formulation in which the whole kinetic energy is upwinded and the horizontal
divergence is not. The kinetic energy has one value per cell,

```math
K = (u²ˣ + v²ʸ) / 2
```

where ``u²ˣ`` is the reconstruction of ``u²`` along ``x``, biased by the flow along ``x``, and ``v²ʸ`` that of ``v²`` along
``y``, both with the `vorticity_scheme`, which must be upwind-biased. Because the momentum equations take differences of a
single `K`, its gradient creates no vorticity. Vertical advection is ``w ∂_z u``, with `u` reconstructed by the
`vertical_advection_scheme`. The `kinetic_energy_gradient_scheme` and `divergence_scheme` are not used.

Example
=======

```jldoctest
julia> using Oceananigans

julia> using Oceananigans.Advection: KineticEnergyUpwinding

julia> WENOVectorInvariant(vorticity_order=5, upwinding=KineticEnergyUpwinding()).upwinding
KineticEnergyUpwinding()
```
"""
struct KineticEnergyUpwinding <: AbstractUpwindingTreatment end

struct CrossAndSelfUpwinding{A, D, U, V} <: AbstractUpwindingTreatment
    cross_scheme       :: A # advection scheme for cross-reconstructed terms in the kinetic energy gradient
    divergence_stencil :: D # stencil used for assessing divergence smoothness
    δu²_stencil        :: U # stencil used for assessing u²-x-difference smoothness
    δv²_stencil        :: V # stencil used for assessing v²-y-difference smoothness
end

# `cross_scheme` is used only for `_symmetric_interpolate`s (i.e., only where we do not allow upwinding of the tangetial term)
# Therefore, for `@show` purposes it is better to convert an upwind scheme to it's centered counterpart
# when it is passed as `cross_scheme`
@inline extract_centered_scheme(scheme) = scheme
extract_centered_scheme(scheme::AUAS{N, FT}) where {N, FT} = Centered(FT; order = max(2, 2N - 2), scheme.boundary_extrapolation)

"""
$(SIGNATURES)

Upwinding treatment of Kinetic Energy Gradient and Divergence fluxes in the Vector Invariant formulation, whereas only
the terms corresponding to the transporting velocity are upwinded. (i.e., terms in `u` in the zonal momentum equation and
terms in `v` in the meridional momentum equation). The terms corresponding to the tangential velocities (`v` in zonal
direction and `u` in meridional direction) are not upwinded.
This is the default upwinding treatment for the Vector Invariant formulation.

Keyword arguments
=================

- `cross_scheme`: Advection scheme used for cross-reconstructed terms (tangential velocities)
                  in the kinetic energy gradient and the divergence flux. Defaults to `Centered()`.
- `δU_stencil`: Stencil used for smoothness indicators of `δx_U` in case of a `WENO` upwind reconstruction.
                Defaults to `FunctionStencil(divergence_smoothness)`
- `δV_stencil`: Same as `δU_stencil` but for the smoothness of `δy_V`
- `δu²_stencil`: Stencil used for smoothness indicators of `δx_u²` in case of a `WENO` upwind reconstruction.
                 Defaults to `FunctionStencil(u_smoothness)`
- `δv²_stencil`: Same as `δu²_stencil` but for the smoothness of `δy_v²`
                 Defaults to `FunctionStencil(v_smoothness)`
"""
OnlySelfUpwinding(; cross_scheme = Centered(),
                    δU_stencil   = FunctionStencil(divergence_smoothness),
                    δV_stencil   = FunctionStencil(divergence_smoothness),
                    δu²_stencil  = FunctionStencil(u_smoothness),
                    δv²_stencil  = FunctionStencil(v_smoothness),
                    ) = OnlySelfUpwinding(extract_centered_scheme(cross_scheme), δU_stencil, δV_stencil, δu²_stencil, δv²_stencil)

"""
$(SIGNATURES)

Upwinding treatment of Divergence fluxes in the Vector Invariant formulation, whereas both terms corresponding to
the transporting velocity (`u` in the zonal direction and terms in `v` in the meridional direction) and the
tangential velocities (`v` in the zonal direction and terms in `u` in the meridional direction) are upwinded.
Contrarily, only the Kinetic Energy gradient term corresponding to the transporting velocity is upwinded.

Keyword arguments
=================

- `cross_scheme`: Advection scheme used for cross-reconstructed terms (tangential velocities)
                  in the kinetic energy gradient. Defaults to `Centered()`.
- `divergence_stencil`: Stencil used for smoothness indicators of `δx_U + δy_V` in case of a
                        `WENO` upwind reconstruction. Defaults to `DefaultStencil()`.
- `δu²_stencil`: Stencil used for smoothness indicators of `δx_u²` in case of a `WENO` upwind reconstruction.
                 Defaults to `FunctionStencil(u_smoothness)`
- `δv²_stencil`: Same as `δu²_stencil` but for the smoothness of `δy_v²`
                 Defaults to `FunctionStencil(v_smoothness)`
"""
CrossAndSelfUpwinding(; cross_scheme       = Centered(),
                        divergence_stencil = DefaultStencil(),
                        δu²_stencil        = FunctionStencil(u_smoothness),
                        δv²_stencil        = FunctionStencil(v_smoothness),
                        ) = CrossAndSelfUpwinding(extract_centered_scheme(cross_scheme), divergence_stencil, δu²_stencil, δv²_stencil)

Base.summary(a::OnlySelfUpwinding)     = "OnlySelfUpwinding"
Base.summary(a::CrossAndSelfUpwinding) = "CrossAndSelfUpwinding"
Base.summary(::KineticEnergyUpwinding) = "KineticEnergyUpwinding"

Base.show(io::IO, a::OnlySelfUpwinding) =
    print(io, summary(a), " \n",
            " KE gradient and Divergence flux cross terms reconstruction: ", "\n",
            " └── $(summary(a.cross_scheme))", "\n",
            " Smoothness measures: ", "\n",
            " ├── smoothness δU: $(a.δU_stencil)", "\n",
            " ├── smoothness δV: $(a.δV_stencil)", "\n",
            " ├── smoothness δu²: $(a.δu²_stencil)", "\n",
            " └── smoothness δv²: $(a.δv²_stencil)")

Adapt.adapt_structure(to, scheme::OnlySelfUpwinding) =
    OnlySelfUpwinding(Adapt.adapt(to, scheme.cross_scheme),
                      Adapt.adapt(to, scheme.δU_stencil),
                      Adapt.adapt(to, scheme.δV_stencil),
                      Adapt.adapt(to, scheme.δu²_stencil),
                      Adapt.adapt(to, scheme.δv²_stencil))

Base.show(io::IO, a::CrossAndSelfUpwinding) =
    print(io, summary(a), " \n",
            " KE gradient cross terms reconstruction: ", "\n",
            " └── $(summary(a.cross_scheme))", "\n",
            " Smoothness measures: ", "\n",
            " ├── smoothness δ: $(a.divergence_stencil)", "\n",
            " ├── smoothness δu²: $(a.δu²_stencil)", "\n",
            " └── smoothness δv²: $(a.δv²_stencil)")

Adapt.adapt_structure(to, scheme::CrossAndSelfUpwinding) =
    CrossAndSelfUpwinding(Adapt.adapt(to, scheme.cross_scheme),
                          Adapt.adapt(to, scheme.divergence_stencil),
                          Adapt.adapt(to, scheme.δu²_stencil),
                          Adapt.adapt(to, scheme.δv²_stencil))
