"""
    SimpleStabilityFunctions{FT}

Stability functions for `TKEDissipationVerticalDiffusivity` that keep stratification and shear as arguments
without a quadratic denominator. With ``α^+ = \\max(α_N, 0)`` and ``α^- = \\max(-α_N, 0)``,

```math
S_u = C^0_u \\frac{1 + C^- α^- / (1 + α^-)}{1 + C^N_u α^+ + C^M α_M}, \\qquad
S_c = C^0_c \\frac{1 + C^- α^- / (1 + α^-)}{1 + C^N_c α^+ + C^M α_M},
```

and ``S_e = S_u / C^σ_e``, ``S_ϵ = S_u / C^σ_ϵ``. The denominators are positive for nonnegative coefficients. A neutral
wall layer has the equilibrium ``α_M = 1 / (C^0_u - C^M)``, ``S_u = C^0_u - C^M`` when ``0 ≤ C^M < C^0_u``, which sets
the boundary normalization ``𝕊u₀ = (C^0_u - C^M)^{1/4}``. With `square_root_denominator = true` each
denominator ``1 + X`` becomes ``\\sqrt{1 + 2X}``, so that the diffusivity grows with ``τ = e/ϵ`` on the stable branch;
the neutral equilibrium is then ``S_u = \\sqrt{(C^M)^2 + (C^0_u)^2} - C^M`` and ``𝕊u₀ = S_u^{1/4}`` must be passed.
"""
Base.@kwdef struct SimpleStabilityFunctions{FT} <: AbstractConstantSchmidtStabilityFunctions
    Cσe :: FT = 1.0
    Cσϵ :: FT = 1.2
    C⁰u :: FT = 0.1067
    C⁰c :: FT = 0.1120
    C⁻  :: FT = 20.0  # with 1, convection barely mixes a cooled column
    Cᴺu :: FT = 0.08
    Cᴺc :: FT = 0.2
    Cᴹ  :: FT = 0.0167
    𝕊u₀ :: FT = (C⁰u - Cᴹ)^(1/4)
    square_root_denominator :: Bool = false   # 1 + X → √(1 + 2X): keeps ∂κ/∂τ > 0 on the stable branch
end

Adapt.@adapt_structure SimpleStabilityFunctions

Base.summary(s::SimpleStabilityFunctions{FT}) where FT = "SimpleStabilityFunctions{$FT}"

summarize_stability_functions(s::SimpleStabilityFunctions, prefix="", sep="") =
    string(prefix, summary(s), ":", join(["\n    ├── $n: $(prettysummary(getfield(s, n)))" for n in fieldnames(SimpleStabilityFunctions)]))

const SimpleStabilityTDVD = TKEDissipationVerticalDiffusivity{<:Any, <:Any, <:SimpleStabilityFunctions}

@inline function simple_stability_function(C⁰, Cᴺ, s, αᴺ, αᴹ)
    α⁺ = max(αᴺ, zero(αᴺ))
    α⁻ = max(-αᴺ, zero(αᴺ))
    X = Cᴺ * α⁺ + s.Cᴹ * αᴹ
    D = ifelse(s.square_root_denominator, sqrt(1 + 2X), 1 + X)
    return C⁰ * (1 + s.C⁻ * α⁻ / (1 + α⁻)) / D
end

@inline function momentum_stability_functionᶜᶜᶠ(i, j, k, grid, closure::SimpleStabilityTDVD, velocities, tracers, buoyancy)
    s = closure.stability_functions
    αᴺ = stratification_numberᶜᶜᶠ(i, j, k, grid, closure, tracers, buoyancy)
    αᴹ = shear_numberᶜᶜᶠ(i, j, k, grid, closure, velocities, tracers, buoyancy)
    return simple_stability_function(s.C⁰u, s.Cᴺu, s, αᴺ, αᴹ)
end

@inline function tracer_stability_functionᶜᶜᶠ(i, j, k, grid, closure::SimpleStabilityTDVD, velocities, tracers, buoyancy)
    s = closure.stability_functions
    αᴺ = stratification_numberᶜᶜᶠ(i, j, k, grid, closure, tracers, buoyancy)
    αᴹ = shear_numberᶜᶜᶠ(i, j, k, grid, closure, velocities, tracers, buoyancy)
    return simple_stability_function(s.C⁰c, s.Cᴺc, s, αᴺ, αᴹ)
end
