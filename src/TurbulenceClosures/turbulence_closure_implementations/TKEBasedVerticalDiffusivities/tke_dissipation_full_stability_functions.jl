#####
##### A stability function of the stratification and shear numbers, the building block of
##### FullStabilityFunctions and StabilityDependentDissipationEquations
#####

"""
    StabilityFunction{FT}(; C⁰, C⁻ = 0, Cᴺ = 0, Cᴹ = 0)

A function of the stratification number ``α_N = τ² N²`` and the shear number ``α_M = τ² S²``,
where ``τ = e / ϵ``, with the form of `SimpleStabilityFunctions`:

```math
𝕊(α_N, α_M) = C^0 \\frac{1 + C^- α^- / (1 + α^-)}{D(C^N α^+ + C^M α_M)},
```

where ``α^+ = \\max(α_N, 0)``, ``α^- = \\max(-α_N, 0)``, and ``D(X) = 1 + X``, or ``D(X) = \\sqrt{1 + 2X}``
when the square-root denominator is chosen. ``C^0`` and ``C^-`` may take either sign: in strong
convection ``𝕊 → C^0 (1 + C^-) / D``, so ``C^- < -1`` makes ``𝕊`` change sign between stable and
convective conditions. ``C^N`` and ``C^M`` must be nonnegative so that the denominator stays positive.
"""
Base.@kwdef struct StabilityFunction{FT}
    C⁰ :: FT
    C⁻ :: FT = zero(C⁰)
    Cᴺ :: FT = zero(C⁰)
    Cᴹ :: FT = zero(C⁰)
end

StabilityFunction(C⁰::Number) = StabilityFunction(; C⁰)

Adapt.@adapt_structure StabilityFunction

@inline function evaluate_stability_function(s::StabilityFunction, αᴺ, αᴹ, square_root_denominator)
    α⁺ = max(αᴺ, zero(αᴺ))
    α⁻ = max(-αᴺ, zero(αᴺ))
    X = s.Cᴺ * α⁺ + s.Cᴹ * αᴹ
    D = ifelse(square_root_denominator, sqrt(1 + 2X), 1 + X)
    return s.C⁰ * (1 + s.C⁻ * α⁻ / (1 + α⁻)) / D
end

summarize_stability_function(s::StabilityFunction) =
    string("C⁰ = ", prettysummary(s.C⁰), ", C⁻ = ", prettysummary(s.C⁻),
           ", Cᴺ = ", prettysummary(s.Cᴺ), ", Cᴹ = ", prettysummary(s.Cᴹ))

# Shear number of the neutral wall equilibrium, where production balances dissipation: 𝕊(0, α_M) α_M = 1
function neutral_shear_number(s::StabilityFunction, square_root_denominator)
    C⁰, Cᴹ = s.C⁰, s.Cᴹ
    # 1 + X: C⁰ αᴹ = 1 + Cᴹ αᴹ.  √(1 + 2X): C⁰² αᴹ² - 2Cᴹ αᴹ - 1 = 0.
    return square_root_denominator ? (Cᴹ + sqrt(Cᴹ^2 + C⁰^2)) / C⁰^2 : 1 / (C⁰ - Cᴹ)
end

#####
##### FullStabilityFunctions: separate stability functions for momentum, tracers, TKE and dissipation
#####

"""
    FullStabilityFunctions(FT = Oceananigans.defaults.FloatType;
                           𝕊u = StabilityFunction(C⁰ = 0.1067, C⁻ = 20, Cᴺ = 0.08, Cᴹ = 0.0167),
                           𝕊c = StabilityFunction(C⁰ = 0.1120, C⁻ = 20, Cᴺ = 0.2,  Cᴹ = 0.0167),
                           𝕊e = 𝕊u,
                           𝕊ϵ = StabilityFunction(C⁰ = 0.1067 / 1.2, C⁻ = 20, Cᴺ = 0.08, Cᴹ = 0.0167),
                           square_root_denominator = false)

Stability functions for `TKEDissipationVerticalDiffusivity` in which the viscosity ``κ_u = 𝕊_u e² / ϵ``,
the tracer diffusivity ``κ_c = 𝕊_c e² / ϵ``, the TKE diffusivity ``κ_e = 𝕊_e e² / ϵ`` and the dissipation
diffusivity ``κ_ϵ = 𝕊_ϵ e² / ϵ`` each have their own [`StabilityFunction`](@ref). Unlike
`SimpleStabilityFunctions`, the Schmidt numbers ``𝕊_u / 𝕊_e`` and ``𝕊_u / 𝕊_ϵ`` may vary with stratification
and shear. The defaults reproduce `SimpleStabilityFunctions()`.

The boundary normalization ``𝕊u₀ = 𝕊_u^{1/4}`` is evaluated at the neutral wall equilibrium ``𝕊_u α_M = 1``.
"""
struct FullStabilityFunctions{FT}
    𝕊u :: StabilityFunction{FT}
    𝕊c :: StabilityFunction{FT}
    𝕊e :: StabilityFunction{FT}
    𝕊ϵ :: StabilityFunction{FT}
    square_root_denominator :: Bool
    𝕊u₀ :: FT
end

function FullStabilityFunctions(FT = Oceananigans.defaults.FloatType;
                                𝕊u = StabilityFunction(C⁰ = 0.1067, C⁻ = 20.0, Cᴺ = 0.08, Cᴹ = 0.0167),
                                𝕊c = StabilityFunction(C⁰ = 0.1120, C⁻ = 20.0, Cᴺ = 0.2,  Cᴹ = 0.0167),
                                𝕊e = 𝕊u,
                                𝕊ϵ = StabilityFunction(C⁰ = 0.1067 / 1.2, C⁻ = 20.0, Cᴺ = 0.08, Cᴹ = 0.0167),
                                square_root_denominator = false)

    𝕊u, 𝕊c, 𝕊e, 𝕊ϵ = (convert_eltype(FT, s) for s in (𝕊u, 𝕊c, 𝕊e, 𝕊ϵ))
    αᴹ₀ = neutral_shear_number(𝕊u, square_root_denominator)
    𝕊u₀ = convert(FT, evaluate_stability_function(𝕊u, 0, αᴹ₀, square_root_denominator)^(1/4))

    return FullStabilityFunctions{FT}(𝕊u, 𝕊c, 𝕊e, 𝕊ϵ, square_root_denominator, 𝕊u₀)
end

convert_eltype(::Type{FT}, s::StabilityFunction) where FT =
    StabilityFunction{FT}(convert(FT, s.C⁰), convert(FT, s.C⁻), convert(FT, s.Cᴺ), convert(FT, s.Cᴹ))

convert_eltype(::Type{FT}, s::FullStabilityFunctions{FT}) where FT = s
convert_eltype(::Type{FT}, s::FullStabilityFunctions) where FT =
    FullStabilityFunctions(FT; 𝕊u = s.𝕊u, 𝕊c = s.𝕊c, 𝕊e = s.𝕊e, 𝕊ϵ = s.𝕊ϵ,
                           square_root_denominator = s.square_root_denominator)

Adapt.adapt_structure(to, s::FullStabilityFunctions{FT}) where FT =
    FullStabilityFunctions{FT}(adapt(to, s.𝕊u), adapt(to, s.𝕊c), adapt(to, s.𝕊e), adapt(to, s.𝕊ϵ),
                               s.square_root_denominator, adapt(to, s.𝕊u₀))

Base.summary(::FullStabilityFunctions{FT}) where FT = "FullStabilityFunctions{$FT}"

summarize_stability_functions(s::FullStabilityFunctions, prefix="", sep="") =
    string(prefix, summary(s), ":",
           "\n    ├── 𝕊u: ", summarize_stability_function(s.𝕊u),
           "\n    ├── 𝕊c: ", summarize_stability_function(s.𝕊c),
           "\n    ├── 𝕊e: ", summarize_stability_function(s.𝕊e),
           "\n    ├── 𝕊ϵ: ", summarize_stability_function(s.𝕊ϵ),
           "\n    ├── square_root_denominator: ", s.square_root_denominator,
           "\n    └── 𝕊u₀: ", prettysummary(s.𝕊u₀))

const FullStabilityTDVD = TKEDissipationVerticalDiffusivity{<:Any, <:Any, <:FullStabilityFunctions}

@inline function full_stability_functionᶜᶜᶠ(i, j, k, grid, closure, 𝕊, velocities, tracers, buoyancy)
    αᴺ = stratification_numberᶜᶜᶠ(i, j, k, grid, closure, tracers, buoyancy)
    αᴹ = shear_numberᶜᶜᶠ(i, j, k, grid, closure, velocities, tracers, buoyancy)
    return evaluate_stability_function(𝕊, αᴺ, αᴹ, closure.stability_functions.square_root_denominator)
end

@inline momentum_stability_functionᶜᶜᶠ(i, j, k, grid, closure::FullStabilityTDVD, velocities, tracers, buoyancy) =
    full_stability_functionᶜᶜᶠ(i, j, k, grid, closure, closure.stability_functions.𝕊u, velocities, tracers, buoyancy)

@inline tracer_stability_functionᶜᶜᶠ(i, j, k, grid, closure::FullStabilityTDVD, velocities, tracers, buoyancy) =
    full_stability_functionᶜᶜᶠ(i, j, k, grid, closure, closure.stability_functions.𝕊c, velocities, tracers, buoyancy)

@inline tke_stability_functionᶜᶜᶠ(i, j, k, grid, closure::FullStabilityTDVD, velocities, tracers, buoyancy) =
    full_stability_functionᶜᶜᶠ(i, j, k, grid, closure, closure.stability_functions.𝕊e, velocities, tracers, buoyancy)

@inline dissipation_stability_functionᶜᶜᶠ(i, j, k, grid, closure::FullStabilityTDVD, velocities, tracers, buoyancy) =
    full_stability_functionᶜᶜᶠ(i, j, k, grid, closure, closure.stability_functions.𝕊ϵ, velocities, tracers, buoyancy)

# 𝕊ϵ at the neutral wall equilibrium, which sets the surface dissipation flux (𝕊u₀⁴ / Cσϵ with a constant Schmidt number)
function neutral_dissipation_stability_function(s::FullStabilityFunctions)
    αᴹ₀ = neutral_shear_number(s.𝕊u, s.square_root_denominator)
    return evaluate_stability_function(s.𝕊ϵ, 0, αᴹ₀, s.square_root_denominator)
end

"""
    SigmoidStabilityFunction{FT}(; C⁰, C¹ = 0, αˢ = 1, Cᴺ = 0, Cᴹ = 0)

A stability function that varies smoothly across neutral stratification and may change sign,

```math
𝕊(α_N, α_M) = \\frac{C^0 + C^1 σ(α_N / α^s)}{D(C^N α^+ + C^M α_M)}, \\qquad σ(x) = \\frac{x}{\\sqrt{1 + x²}},
```

where ``σ`` is a cheap sigmoid that rises smoothly from ``-1`` in strong convection to ``+1`` in strong
stratification, and ``D`` is the denominator of [`StabilityFunction`](@ref). ``C^0`` is the neutral value,
``C^0 - C^1`` the convective limit and ``C^0 + C^1`` the stable limit. ``C^0`` and ``C^1`` may take either sign,
so ``𝕊`` crosses zero at ``σ = -C^0 / C^1`` when ``|C^0| < |C^1|``. The transition scale ``α^s`` is positive,
and ``C^N`` and ``C^M`` are nonnegative.
"""
Base.@kwdef struct SigmoidStabilityFunction{FT}
    C⁰ :: FT
    C¹ :: FT = zero(C⁰)
    αˢ :: FT = one(C⁰)
    Cᴺ :: FT = zero(C⁰)
    Cᴹ :: FT = zero(C⁰)
end

Adapt.@adapt_structure SigmoidStabilityFunction

@inline function evaluate_stability_function(s::SigmoidStabilityFunction, αᴺ, αᴹ, square_root_denominator)
    α⁺ = max(αᴺ, zero(αᴺ))
    x = αᴺ / s.αˢ
    σ = x / sqrt(1 + x^2)
    X = s.Cᴺ * α⁺ + s.Cᴹ * αᴹ
    D = ifelse(square_root_denominator, sqrt(1 + 2X), 1 + X)
    return (s.C⁰ + s.C¹ * σ) / D
end

summarize_stability_function(s::SigmoidStabilityFunction) =
    string("SigmoidStabilityFunction: C⁰ = ", prettysummary(s.C⁰), ", C¹ = ", prettysummary(s.C¹),
           ", αˢ = ", prettysummary(s.αˢ), ", Cᴺ = ", prettysummary(s.Cᴺ), ", Cᴹ = ", prettysummary(s.Cᴹ))

convert_eltype(::Type{FT}, s::SigmoidStabilityFunction) where FT =
    SigmoidStabilityFunction{FT}(convert(FT, s.C⁰), convert(FT, s.C¹), convert(FT, s.αˢ),
                                 convert(FT, s.Cᴺ), convert(FT, s.Cᴹ))

#####
##### StabilityDependentDissipationEquations: the dissipation equation's coefficients as stability functions
#####

"""
    StabilityDependentDissipationEquations(FT = Oceananigans.defaults.FloatType;
                                           Cᴾϵ = StabilityFunction(1.44),
                                           Cᵋϵ = StabilityFunction(1.92),
                                           Cᵇϵ = StabilityFunction(-0.65),
                                           square_root_denominator = false,
                                           Cᵂu★ = 0, CᵂwΔ = 0, Cᵂα = 0.11,
                                           gravitational_acceleration = 9.8065,
                                           minimum_roughness_length = 1e-4)

Dissipation equation for `TKEDissipationVerticalDiffusivity`,

```math
∂_t ϵ = ∂_z (κ_ϵ ∂_z ϵ) + \\frac{ϵ}{e} (C^P_ϵ P + C^b_ϵ \\overline{w b} - C^ϵ_ϵ ϵ),
```

in which the production, buoyancy and destruction coefficients are [`StabilityFunction`](@ref)s of
the stratification and shear numbers, instead of the constants of `TKEDissipationEquations`. ``C^b_ϵ`` may also be a [`SigmoidStabilityFunction`](@ref), which varies smoothly
across neutral stratification and may change sign. The defaults reproduce `TKEDissipationEquations()` with
``C^{b+}_ϵ = C^{b-}_ϵ``.
"""
struct StabilityDependentDissipationEquations{FT, B}
    Cᴾϵ :: StabilityFunction{FT}
    Cᵋϵ :: StabilityFunction{FT}
    Cᵇϵ :: B
    square_root_denominator :: Bool
    Cᵂu★ :: FT
    CᵂwΔ :: FT
    Cᵂα  :: FT
    gravitational_acceleration :: FT
    minimum_roughness_length :: FT
end

function StabilityDependentDissipationEquations(FT = Oceananigans.defaults.FloatType;
                                                Cᴾϵ = StabilityFunction(1.44),
                                                Cᵋϵ = StabilityFunction(1.92),
                                                Cᵇϵ = StabilityFunction(-0.65),
                                                square_root_denominator = false,
                                                Cᵂu★ = 0,
                                                CᵂwΔ = 0,
                                                Cᵂα = 0.11,
                                                gravitational_acceleration = 9.8065,
                                                minimum_roughness_length = 1e-4)

    Cᴾϵ, Cᵋϵ, Cᵇϵ = (convert_eltype(FT, s) for s in (Cᴾϵ, Cᵋϵ, Cᵇϵ))

    return StabilityDependentDissipationEquations{FT, typeof(Cᵇϵ)}(Cᴾϵ, Cᵋϵ, Cᵇϵ, square_root_denominator,
                                                      convert(FT, Cᵂu★), convert(FT, CᵂwΔ), convert(FT, Cᵂα),
                                                      convert(FT, gravitational_acceleration),
                                                      convert(FT, minimum_roughness_length))
end

Adapt.adapt_structure(to, eq::StabilityDependentDissipationEquations{FT}) where FT =
    StabilityDependentDissipationEquations{FT, typeof(eq.Cᵇϵ)}(adapt(to, eq.Cᴾϵ), adapt(to, eq.Cᵋϵ), adapt(to, eq.Cᵇϵ),
                                               eq.square_root_denominator,
                                               adapt(to, eq.Cᵂu★), adapt(to, eq.CᵂwΔ), adapt(to, eq.Cᵂα),
                                               adapt(to, eq.gravitational_acceleration),
                                               adapt(to, eq.minimum_roughness_length))

Base.summary(::StabilityDependentDissipationEquations{FT}) where FT = "StabilityDependentDissipationEquations{$FT}"

summarize_dissipation_equations(eq::StabilityDependentDissipationEquations) =
    string(summary(eq), '\n',
           "│   ├── Cᴾϵ: ", summarize_stability_function(eq.Cᴾϵ), '\n',
           "│   ├── Cᵋϵ: ", summarize_stability_function(eq.Cᵋϵ), '\n',
           "│   ├── Cᵇϵ: ", summarize_stability_function(eq.Cᵇϵ), '\n',
           "│   ├── square_root_denominator: ", eq.square_root_denominator, '\n',
           "│   ├── Cᵂu★: ", prettysummary(eq.Cᵂu★), '\n',
           "│   └── CᵂwΔ: ", prettysummary(eq.CᵂwΔ), '\n')

# Coefficients of the dissipation equation at cell centers
@inline function dissipation_equation_coefficientsᶜᶜᶜ(i, j, k, grid, eq::StabilityDependentDissipationEquations,
                                                      closure, velocities, tracers, buoyancy)

    αᴺ = ℑzᵃᵃᶜ(i, j, k, grid, stratification_numberᶜᶜᶠ, closure, tracers, buoyancy)
    αᴹ = ℑzᵃᵃᶜ(i, j, k, grid, shear_numberᶜᶜᶠ, closure, velocities, tracers, buoyancy)
    r = eq.square_root_denominator

    Cᴾϵ = evaluate_stability_function(eq.Cᴾϵ, αᴺ, αᴹ, r)
    Cᵋϵ = evaluate_stability_function(eq.Cᵋϵ, αᴺ, αᴹ, r)
    Cᵇϵ = evaluate_stability_function(eq.Cᵇϵ, αᴺ, αᴹ, r)

    return Cᴾϵ, Cᵋϵ, Cᵇϵ
end
