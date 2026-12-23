using ..TurbulenceClosures:
    depthᶜᶜᶠ,
    height_above_bottomᶜᶜᶠ,
    depthᶜᶜᶜ,
    height_above_bottomᶜᶜᶜ

"""
    struct CATKEMixingLength{FT}

Contains mixing length parameters for CATKE vertical diffusivity.

The wall-distance coefficients `Cˢ` and `Cᵇ` set the mixing length ``ℓ = Cˢ d`` near the
surface and ``ℓ = Cᵇ d`` near the bottom, where ``d`` is the distance to the boundary.
In a neutrally-stratified similarity layer, section 3.1.3 of [Wagner et al. (2025)](@cite Wagner25catke)
shows that these are equivalent to prescribing a similarity ("von Kármán") constant

```math
κ = C \\left ( \\frac{(C^{lo}_u)^3}{C^{lo}_D} \\right )^{1/4}
```

where ``C`` is either `Cˢ` or `Cᵇ`. The calibrated `Cˢ = 1.131` corresponds to ``κ = 0.47``,
slightly larger than the rigid-wall value 0.4 because the large eddy simulations used to
calibrate CATKE include surface wave effects. Because `Cᵇ` is not constrained by those
surface-forced simulations, it is instead chosen such that ``κ = 0.4`` at the bottom, which
gives `Cᵇ = 0.967`.

References
==========
* Wagner, G. L., Hillier, A., Constantinou, N. C., Silvestri, S., Souza, A., Burns, K., Hill, C.,
  Campin, J.-M., Marshall, J., & Ferrari, R. (2025). "Formulation and calibration of CATKE, a one-equation
  parameterization for microscale ocean mixing." Journal of Advances in Modeling Earth Systems, 17, e2024MS004522.
"""
Base.@kwdef struct CATKEMixingLength{FT}
    Cˢ   :: FT = 1.131  # Surface distance coefficient for shear length scale
    Cᵇ   :: FT = 0.967  # Bottom distance coefficient for shear length scale
    Cˢᵖ  :: FT = 0.505  # Sheared convective plume coefficient
    CRiᵟ :: FT = 1.02   # Stability function width
    CRi⁰ :: FT = 0.254  # Stability function lower Ri
    Cʰⁱu :: FT = 0.242  # Shear mixing length coefficient for momentum at high Ri
    Cˡᵒu :: FT = 0.361  # Shear mixing length coefficient for momentum at low Ri
    Cᵘⁿu :: FT = 0.370  # Shear mixing length coefficient for momentum at negative Ri
    Cᶜu  :: FT = 3.705  # Convective mixing length coefficient for momentum
    Cᵉu  :: FT = 0.0    # Convective penetration mixing length coefficient for momentum
    Cʰⁱc :: FT = 0.098  # Shear mixing length coefficient for tracers at high Ri
    Cˡᵒc :: FT = 0.369  # Shear mixing length coefficient for tracers at low Ri
    Cᵘⁿc :: FT = 0.572  # Shear mixing length coefficient for tracers at negative Ri
    Cᶜc  :: FT = 4.793  # Convective mixing length coefficient for tracers
    Cᵉc  :: FT = 0.112  # Convective penetration mixing length coefficient for tracers
    Cʰⁱe :: FT = 0.548  # Shear mixing length coefficient for TKE at high Ri
    Cˡᵒe :: FT = 7.863  # Shear mixing length coefficient for TKE at low Ri
    Cᵘⁿe :: FT = 1.447  # Shear mixing length coefficient for TKE at negative Ri
    Cᶜe  :: FT = 3.642  # Convective mixing length coefficient for TKE
    Cᵉe  :: FT = 0.0    # Convective penetration mixing length coefficient for TKE
    Cᵉʰ  :: FT = 0.0    # Inverse bound on the penetration length relative to the convective layer depth
end

#####
##### Mixing length
#####

@inline function stratification_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure, e, tracers, buoyancy)
    FT = eltype(grid)
    N² = ∂z_b(i, j, k, grid, buoyancy, tracers)
    N²⁺ = clip(N²)
    w★ = ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure, e)
    unstratified = N²⁺ == 0
    N²⁺ = ifelse(unstratified, one(N²⁺), N²⁺) # floatmax and the guard keep reverse-mode gradients finite
    return ifelse(unstratified, floatmax(FT), w★ / sqrt(N²⁺))
end

@inline function stratification_mixing_lengthᶜᶜᶜ(i, j, k, grid, closure, e, tracers, buoyancy)
    FT = eltype(grid)
    N² = ℑbzᵃᵃᶜ(i, j, k, grid, ∂z_b, buoyancy, tracers)
    N²⁺ = clip(N²)
    w★ = turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, e)
    unstratified = N²⁺ == 0
    N²⁺ = ifelse(unstratified, one(N²⁺), N²⁺) # floatmax and the guard keep reverse-mode gradients finite
    return ifelse(unstratified, floatmax(FT), w★ / sqrt(N²⁺))
end

@inline function stable_length_scaleᶜᶜᶠ(i, j, k, grid, closure, e, velocities, tracers, buoyancy)
    Cˢ = closure.mixing_length.Cˢ
    Cᵇ = closure.mixing_length.Cᵇ

    d_up   = Cˢ * depthᶜᶜᶠ(i, j, k, grid)
    d_down = Cᵇ * height_above_bottomᶜᶜᶠ(i, j, k, grid)
    d = min(d_up, d_down)

    ℓᴺ = stratification_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure, e, tracers, buoyancy)

    ℓ = min(d, ℓᴺ)
    ℓ = ifelse(isnan(ℓ), d, ℓ)

    return ℓ
end

@inline function stable_length_scaleᶜᶜᶜ(i, j, k, grid, closure, e, velocities, tracers, buoyancy)
    Cˢ = closure.mixing_length.Cˢ
    Cᵇ = closure.mixing_length.Cᵇ

    d_up   = Cˢ * depthᶜᶜᶜ(i, j, k, grid)
    d_down = Cᵇ * height_above_bottomᶜᶜᶜ(i, j, k, grid)
    d = min(d_up, d_down)

    ℓᴺ = stratification_mixing_lengthᶜᶜᶜ(i, j, k, grid, closure, e, tracers, buoyancy)

    ℓ = min(d, ℓᴺ)
    ℓ = ifelse(isnan(ℓ), d, ℓ)

    return ℓ
end

@inline three_halves_tkeᶜᶜᶜ(i, j, k, grid, closure, e) = turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, e)^3
@inline squared_tkeᶜᶜᶜ(i, j, k, grid, closure, e) = turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, e)^2

# The penetration (entrainment) length ℓᵉ = Cᵉ Jᵉ / (w★ N² + Jᵇᵋ) diverges as N² → 0⁺, which
# happens at the first stably stratified face above a convecting layer. Penetrative entrainment
# cannot reach farther than a fraction of the depth h of the convection that drives it, so we
# bound ℓᵉ smoothly by h / Cᵉʰ:
#
#   ℓᵉ / (1 + Cᵉʰ ℓᵉ / h)  →  ℓᵉ        for ℓᵉ ≪ h / Cᵉʰ,
#                          →  h / Cᵉʰ   for ℓᵉ ≫ h / Cᵉʰ.
#
# h = w★³ / Jᵇ is the local Deardorff depth already used by the convective length ℓᶜ = Cᶜ h.
# Cᵉʰ = 0 leaves ℓᵉ unchanged, bitwise.
#
# The denominator is at least 1, and h ≤ 0 (no convection, where ℓᵉ is unused) is replaced by 1,
# so the bound never makes NaN or Inf. That matters for reverse-mode gradients as well as values.
@inline function bounded_penetration_length(ℓᵉ, h, Cᵉʰ)
    h⁺ = ifelse(h > 0, h, one(h))
    ℓᵉ⁺ = max(zero(ℓᵉ), ℓᵉ)
    return ℓᵉ / (1 + Cᵉʰ * ℓᵉ⁺ / h⁺)
end

@inline function convective_length_scaleᶜᶜᶠ(i, j, k, grid, closure, Cᶜ::Number, Cᵉ::Number, Cˢᵖ::Number,
                                            velocities, tracers, buoyancy, closure_fields)

    u = velocities.u
    v = velocities.v

    radiation = closure.penetrative_radiation
    Jᵇᵋ      = closure.minimum_convective_buoyancy_flux
    Jᵇ       = @inbounds closure_fields.Jᵇ[i, j, 1]
    Jʳ       = @inbounds closure_fields.Jʳ[i, j, 1]
    w★       = ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure, tracers.e)
    w★³      = ℑzᵃᵃᶠ(i, j, k, grid, three_halves_tkeᶜᶜᶜ, closure, tracers.e)
    S²       = shearᶜᶜᶠ(i, j, k, grid, u, v)
    N²       = ∂z_b(i, j, k, grid, buoyancy, tracers)
    N²_above = ∂z_b(i, j, k+1, grid, buoyancy, tracers)

    # "Convective length"
    # ℓᶜ ∼ boundary layer depth according to Deardorff scaling, w★³ = W(h)
    h  = convective_layer_depth(i, j, grid, radiation, w★³, Jᵇ, Jʳ, Jᵇᵋ)
    Jᵉ = effective_buoyancy_flux(i, j, grid, radiation, h, Jᵇ, Jʳ)
    ℓᶜ = Cᶜ * h
    ℓᶜ = ifelse(isnan(ℓᶜ), zero(grid), ℓᶜ)

    # Model for shear-convection interaction
    # w★² = ℑzᵃᵃᶠ(i, j, k, grid, squared_tkeᶜᶜᶜ, closure, tracers.e)
    # Sp = sqrt(S²) * w★² / (Jᵇ + Jᵇᵋ) # Sp = "Sheared convection number"
    # ϵˢᵖ = 1 - Cˢᵖ * Sp               # ϵ = Sheared convection factor
    # ℓᶜ = clip(ϵˢᵖ * ℓᶜ)              # ensure non-negativity

    # Model for shear-convection interaction
    d = depthᶜᶜᶠ(i, j, k, grid)
    Riᶠ = d * w★ * S² / (Jᵉ + Jᵇᵋ) # Riᶠ = Flux Ri number
    ϵˢᵖ = 1 - Cˢᵖ * Riᶠ            # ϵ = Sheared convection factor
    ℓᶜ = clip(ϵˢᵖ * ℓᶜ)            # ensure non-negativity

    # "Entrainment length"
    # Ensures that w′b′ ~ Jᵇ at entrainment depth
    ℓᵉ = Cᵉ * Jᵉ / (w★ * N² + Jᵇᵋ)
    ℓᵉ = bounded_penetration_length(ℓᵉ, h, closure.mixing_length.Cᵉʰ)

    #=
    w★² = ℑzᵃᵃᶠ(i, j, k, grid, squared_tkeᶜᶜᶜ, closure, tracers.e)
    Riᶠ = w★² * S² / sqrt(N²) / (Jᵇ + Jᵇᵋ) # Riᶠ = Flux Ri number
    ϵˢᵖ = 1 - Cˢᵖ * Riᶠ                    # ϵ = Sheared convection factor
    ℓᵉ = clip(ϵˢᵖ * ℓᵉ)
    =#

    # Figure out which mixing length applies
    convecting = (Jᵇ > Jᵇᵋ) & (N² < 0)
    entraining = (Jᵇ > Jᵇᵋ) & (N² > 0) & (N²_above < 0)

    ℓ = ifelse(convecting, ℓᶜ,
        ifelse(entraining, ℓᵉ, zero(grid)))

    return ifelse(isnan(ℓ), zero(grid), ℓ)
end

@inline function convective_length_scaleᶜᶜᶜ(i, j, k, grid, closure, Cᶜ::Number, Cᵉ::Number, Cˢᵖ::Number,
                                            velocities, tracers, buoyancy, closure_fields)

    u = velocities.u
    v = velocities.v

    radiation = closure.penetrative_radiation
    Jᵇᵋ      = closure.minimum_convective_buoyancy_flux
    Jᵇ       = @inbounds closure_fields.Jᵇ[i, j, 1]
    Jʳ       = @inbounds closure_fields.Jʳ[i, j, 1]
    w★       = turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, tracers.e)
    w★³      = turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, tracers.e)^3
    S²       = shearᶜᶜᶜ(i, j, k, grid, u, v)
    N²       = ℑbzᵃᵃᶜ(i, j, k, grid, ∂z_b, buoyancy, tracers)
    N²_above = ℑbzᵃᵃᶜ(i, j, k+1, grid, ∂z_b, buoyancy, tracers)

    # "Convective length"
    # ℓᶜ ∼ boundary layer depth according to Deardorff scaling, w★³ = W(h)
    h  = convective_layer_depth(i, j, grid, radiation, w★³, Jᵇ, Jʳ, Jᵇᵋ)
    Jᵉ = effective_buoyancy_flux(i, j, grid, radiation, h, Jᵇ, Jʳ)
    ℓᶜ = Cᶜ * h
    ℓᶜ = ifelse(isnan(ℓᶜ), zero(grid), ℓᶜ)

    # Figure out which mixing length applies
    convecting = (Jᵇ > Jᵇᵋ) & (N² < 0)

    # Model for shear-convection interaction
    # w★² = turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, tracers.e)^2
    # Sp = sqrt(S²) * w★² / (Jᵇ + Jᵇᵋ) # Sp = "Sheared convection number"
    # ϵˢᵖ = 1 - Cˢᵖ * Sp        # ϵ = Sheared convection factor

    # Model for shear-convection interaction
    d = depthᶜᶜᶜ(i, j, k, grid)
    Riᶠ = d * S² * w★ / (Jᵉ + Jᵇᵋ) # Riᶠ = Flux Ri number
    ϵˢᵖ = 1 - Cˢᵖ * Riᶠ            # ϵ = Sheared convection factor
    ℓᶜ = clip(ϵˢᵖ * ℓᶜ)            # ensure non-negativity

    # "Entrainment length"
    # Ensures that w′b′ ~ Jᵇ at entrainment depth
    ℓᵉ = Cᵉ * Jᵉ / (w★ * N² + Jᵇᵋ)
    ℓᵉ = bounded_penetration_length(ℓᵉ, h, closure.mixing_length.Cᵉʰ)

    # w★² = turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, tracers.e)^2
    # Riᶠ = w★² / sqrt(N²) / (Jᵇ + Jᵇᵋ) # Riᶠ = Flux Ri number
    # ϵˢᵖ = 1 - Cˢᵖ * Riᶠ               # ϵ = Sheared convection factor
    # ℓᵉ = clip(ϵˢᵖ * ℓᵉ)

    entraining = (Jᵇ > Jᵇᵋ) & (N² > 0) & (N²_above < 0)

    ℓ = ifelse(convecting, ℓᶜ,
        ifelse(entraining, ℓᵉ, zero(grid)))

    return ifelse(isnan(ℓ), zero(grid), ℓ)
end

"""Piecewise linear function between 0 (when x < c) and 1 (when x - c > w)."""
@inline step(x, c, w) = max(zero(x), min(one(x), (x - c) / w))

@inline function scale(Ri, σ⁻, σ⁰, σ∞, c, w)
    σ⁺ = σ⁰ + (σ∞ - σ⁰) * step(Ri, c, w)
    σ = σ⁻ * (Ri < 0) + σ⁺ * (Ri ≥ 0)
    return σ
end

@inline function stability_functionᶜᶜᶠ(i, j, k, grid, closure, Cᵘⁿ, Cˡᵒ, Cʰⁱ, velocities, tracers, buoyancy)
    Ri = Riᶜᶜᶠ(i, j, k, grid, velocities, tracers, buoyancy)
    CRi⁰ = closure.mixing_length.CRi⁰
    CRiᵟ = closure.mixing_length.CRiᵟ
    return scale(Ri, Cᵘⁿ, Cˡᵒ, Cʰⁱ, CRi⁰, CRiᵟ)
end

@inline function stability_functionᶜᶜᶜ(i, j, k, grid, closure, Cᵘⁿ, Cˡᵒ, Cʰⁱ, velocities, tracers, buoyancy)
    Ri = Riᶜᶜᶜ(i, j, k, grid, velocities, tracers, buoyancy)
    CRi⁰ = closure.mixing_length.CRi⁰
    CRiᵟ = closure.mixing_length.CRiᵟ
    return scale(Ri, Cᵘⁿ, Cˡᵒ, Cʰⁱ, CRi⁰, CRiᵟ)
end

@inline function momentum_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure, velocities, tracers, buoyancy, closure_fields)
    Cᶜ  = closure.mixing_length.Cᶜu
    Cᵉ  = closure.mixing_length.Cᵉu
    Cˢᵖ = closure.mixing_length.Cˢᵖ
    ℓʰ = convective_length_scaleᶜᶜᶠ(i, j, k, grid, closure, Cᶜ, Cᵉ, Cˢᵖ, velocities, tracers, buoyancy, closure_fields)

    Cᵘⁿ = closure.mixing_length.Cᵘⁿu
    Cˡᵒ = closure.mixing_length.Cˡᵒu
    Cʰⁱ = closure.mixing_length.Cʰⁱu
    σ = stability_functionᶜᶜᶠ(i, j, k, grid, closure, Cᵘⁿ, Cˡᵒ, Cʰⁱ, velocities, tracers, buoyancy)

    ℓ★ = σ * stable_length_scaleᶜᶜᶠ(i, j, k, grid, closure, tracers.e, velocities, tracers, buoyancy)

    ℓʰ = ifelse(isnan(ℓʰ), zero(grid), ℓʰ)
    ℓ★ = ifelse(isnan(ℓ★), zero(grid), ℓ★)
    ℓu = max(ℓ★, ℓʰ)

    H = static_column_depthᶜᶜᵃ(i, j, grid)
    return min(H, ℓu)
end

@inline function tracer_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure, velocities, tracers, buoyancy, closure_fields)
    Cᶜ  = closure.mixing_length.Cᶜc
    Cᵉ  = closure.mixing_length.Cᵉc
    Cˢᵖ = closure.mixing_length.Cˢᵖ
    ℓʰ = convective_length_scaleᶜᶜᶠ(i, j, k, grid, closure, Cᶜ, Cᵉ, Cˢᵖ, velocities, tracers, buoyancy, closure_fields)

    Cᵘⁿ = closure.mixing_length.Cᵘⁿc
    Cˡᵒ = closure.mixing_length.Cˡᵒc
    Cʰⁱ = closure.mixing_length.Cʰⁱc
    σ = stability_functionᶜᶜᶠ(i, j, k, grid, closure, Cᵘⁿ, Cˡᵒ, Cʰⁱ, velocities, tracers, buoyancy)
    ℓ★ = σ * stable_length_scaleᶜᶜᶠ(i, j, k, grid, closure, tracers.e, velocities, tracers, buoyancy)

    ℓʰ = ifelse(isnan(ℓʰ), zero(grid), ℓʰ)
    ℓ★ = ifelse(isnan(ℓ★), zero(grid), ℓ★)
    ℓc = max(ℓ★, ℓʰ)

    H = static_column_depthᶜᶜᵃ(i, j, grid)
    return min(H, ℓc)
end

@inline function TKE_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure, velocities, tracers, buoyancy, closure_fields)
    Cᶜ  = closure.mixing_length.Cᶜe
    Cᵉ  = closure.mixing_length.Cᵉe
    Cˢᵖ = closure.mixing_length.Cˢᵖ
    ℓʰ  = convective_length_scaleᶜᶜᶠ(i, j, k, grid, closure, Cᶜ, Cᵉ, Cˢᵖ, velocities, tracers, buoyancy, closure_fields)

    Cᵘⁿ = closure.mixing_length.Cᵘⁿe
    Cˡᵒ = closure.mixing_length.Cˡᵒe
    Cʰⁱ = closure.mixing_length.Cʰⁱe
    σ = stability_functionᶜᶜᶠ(i, j, k, grid, closure, Cᵘⁿ, Cˡᵒ, Cʰⁱ, velocities, tracers, buoyancy)
    ℓ★ = σ * stable_length_scaleᶜᶜᶠ(i, j, k, grid, closure, tracers.e, velocities, tracers, buoyancy)

    ℓʰ = ifelse(isnan(ℓʰ), zero(grid), ℓʰ)
    ℓ★ = ifelse(isnan(ℓ★), zero(grid), ℓ★)
    ℓe = max(ℓ★, ℓʰ)

    H = static_column_depthᶜᶜᵃ(i, j, grid)
    return min(H, ℓe)
end

Base.summary(::CATKEMixingLength) = "TKEBasedVerticalDiffusivities.CATKEMixingLength"

Base.show(io::IO, ml::CATKEMixingLength) =
    print(io, "TKEBasedVerticalDiffusivities.CATKEMixingLength parameters:\n",
              " ├── Surface distance coefficient for shear length scale:           Cˢ   = $(ml.Cˢ)\n",
              " ├── Bottom distance coefficient for shear length scale:            Cᵇ   = $(ml.Cᵇ)\n",
              " ├── Shear mixing length coefficient for momentum at high Ri:       Cʰⁱu = $(ml.Cʰⁱu)\n",
              " ├── Shear mixing length coefficient for tracers at high Ri:        Cʰⁱc = $(ml.Cʰⁱc)\n",
              " ├── Shear mixing length coefficient for TKE at high Ri:            Cʰⁱe = $(ml.Cʰⁱe)\n",
              " ├── Shear mixing length coefficient for momentum at low Ri:        Cˡᵒu = $(ml.Cˡᵒu)\n",
              " ├── Shear mixing length coefficient for tracers at low Ri:         Cˡᵒc = $(ml.Cˡᵒc)\n",
              " ├── Shear mixing length coefficient for TKE at low Ri:             Cˡᵒe = $(ml.Cˡᵒe)\n",
              " ├── Shear mixing length coefficient for momentum at negative Ri:   Cᵘⁿu = $(ml.Cᵘⁿu)\n",
              " ├── Shear mixing length coefficient for tracers at negative Ri:    Cᵘⁿc = $(ml.Cᵘⁿc)\n",
              " ├── Shear mixing length coefficient for TKE at negative Ri:        Cᵘⁿe = $(ml.Cᵘⁿe)\n",
              " ├── Convective mixing length coefficient for momentum:             Cᶜu  = $(ml.Cᶜu)\n",
              " ├── Convective mixing length coefficient for tracers:              Cᶜc  = $(ml.Cᶜc)\n",
              " ├── Convective mixing length coefficient for TKE:                  Cᶜe  = $(ml.Cᶜe)\n",
              " ├── Convective penetration mixing length coefficient for momentum: Cᵉu  = $(ml.Cᵉu)\n",
              " ├── Convective penetration mixing length coefficient for tracers:  Cᵉc  = $(ml.Cᵉc)\n",
              " ├── Convective penetration mixing length coefficient for TKE:      Cᵉe  = $(ml.Cᵉe)\n",
              " ├── Inverse penetration length bound (relative to layer depth):    Cᵉʰ  = $(ml.Cᵉʰ)\n",
              " ├── Sheared convective plume coefficient:                          Cˢᵖ  = $(ml.Cˢᵖ)\n",
              " ├── Stability function width:                                      CRiᵟ = $(ml.CRiᵟ)\n",
              " └── Stability function lower Ri:                                   CRi⁰ = $(ml.CRi⁰)")
