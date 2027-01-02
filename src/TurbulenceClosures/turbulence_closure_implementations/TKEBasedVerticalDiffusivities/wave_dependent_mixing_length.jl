"""
    struct WaveDependentMixingLength{FT}

Mixing length parameters for a version of CATKE with turbulence-augmented stability functions and
an optional dependence on surface waves.

The shear branch keeps CATKE's geometric length, the minimum of the boundary distance length and the
buoyancy length, `ℓᵍ = min(Cˢ d, Cᵇ h, √e / N)`. The stability functions depend on stratification and
shear measured against the time scale `τ = ℓᵍ / √e`, through the turbulence-augmented Richardson number

    Riₜ = |αN| / (CRi± αM + Cα±),    αN = τ² N²,    αM = τ² |∂z U|²,

with `ξ = Riₜ / (1 + Riₜ)` and `Sⱼ = C⁰ⱼ + (C±ⱼ - C⁰ⱼ)(3ξ² - 2ξ³)` for `j ∈ {u, c, e, D}`.
The sign `±` follows the sign of `N²`. The shear lengths are `Sⱼ ℓᵍ` for `j ∈ {u, c, e}`,
and `ℓᵍ / S_D` for dissipation, where the wall distance of the dissipation length is multiplied by `CʷD`.

The convective branch is CATKE's, with the penetration length bounded by `h / Cᶜᵃᵖ` when `Cᶜᵃᵖ > 0`.

Surface waves enter through the column Langmuir parameter `χ = |uˢ(-zˢ)| / u★`, which CATKE computes
from the model's `stokes_drift` and the surface momentum flux. `uˢ(-zˢ)` integrates the Stokes shear
upward from the bottom of the column, and `χ = 0` without a Stokes drift or without surface stress.
With `Lⱼ = 1 + Cᴸⱼ χ / (χ + Cχ)`:

- the surface wall distance of the momentum and TKE lengths is multiplied by `Lᵤ`, and that of the tracer length by `L_c`;
- the dissipation length is multiplied by `L_D`, so waves suppress dissipation;
- the TKE length is multiplied by `1 + Cᴸe χ`.

The time scale in `Riₜ`, the buoyancy length and the convective branch do not depend on waves,
so fluxes stay down-gradient.
"""
Base.@kwdef struct WaveDependentMixingLength{FT}
    Cˢ   :: FT = 1.131  # Surface distance coefficient
    Cᵇ   :: FT = 0.967  # Bottom distance coefficient
    C⁰u  :: FT = 0.361  # Neutral stability function for momentum
    C⁺u  :: FT = 0.242  # Stable limit of the stability function for momentum
    C⁻u  :: FT = 0.370  # Unstable limit of the stability function for momentum
    C⁰c  :: FT = 0.369  # Neutral stability function for tracers
    C⁺c  :: FT = 0.098  # Stable limit of the stability function for tracers
    C⁻c  :: FT = 0.572  # Unstable limit of the stability function for tracers
    C⁰e  :: FT = 7.863  # Neutral stability function for TKE
    C⁺e  :: FT = 0.548  # Stable limit of the stability function for TKE
    C⁻e  :: FT = 1.447  # Unstable limit of the stability function for TKE
    C⁰D  :: FT = 1.604  # Neutral stability function for dissipation
    C⁺D  :: FT = 0.579  # Stable limit of the stability function for dissipation
    C⁻D  :: FT = 0.923  # Unstable limit of the stability function for dissipation
    CRi⁺ :: FT = 0.5    # Shear weight in the stable turbulence-augmented Richardson number
    CRi⁻ :: FT = 0.5    # Shear weight in the unstable turbulence-augmented Richardson number
    Cα⁺  :: FT = 0.1    # Turbulence weight in the stable turbulence-augmented Richardson number
    Cα⁻  :: FT = 0.1    # Turbulence weight in the unstable turbulence-augmented Richardson number
    Cˢᵖ  :: FT = 0.505  # Sheared convective plume coefficient
    Cᶜu  :: FT = 3.705  # Convective mixing length coefficient for momentum
    Cᶜc  :: FT = 4.793  # Convective mixing length coefficient for tracers
    Cᶜe  :: FT = 3.642  # Convective mixing length coefficient for TKE
    CᶜD  :: FT = 3.254  # Convective dissipation length coefficient
    Cᵉu  :: FT = 0.0    # Convective penetration coefficient for momentum
    Cᵉc  :: FT = 0.112  # Convective penetration coefficient for tracers
    Cᵉe  :: FT = 0.0    # Convective penetration coefficient for TKE
    CᵉD  :: FT = 0.0    # Convective penetration coefficient for dissipation
    Cᶜᵃᵖ :: FT = 0.0    # Bound on the convective penetration length
    CʷD  :: FT = 1.0    # Ratio of the dissipation wall distance to the mixing wall distance
    Cᴸu  :: FT = 0.0    # Langmuir enhancement of the wall distance for momentum and TKE
    Cᴸc  :: FT = 0.0    # Langmuir enhancement of the wall distance for tracers
    CᴸD  :: FT = 0.0    # Langmuir enhancement of the dissipation length
    Cᴸe  :: FT = 0.0    # Linear Langmuir enhancement of the TKE length, 1 + Cᴸe χ
    Cχ   :: FT = 1.0    # Langmuir parameter at half the maximum enhancement
    zˢ   :: FT = 4.0    # Depth (m) of the Stokes drift in the Langmuir parameter
end

const WaveDependentCATKE = CATKEVerticalDiffusivity{<:Any, <:WaveDependentMixingLength}

langmuir_parameter_field(grid, ::WaveDependentCATKE) = Field{Center, Center, Nothing}(grid)
langmuir_parameter_field(grid, ::AbstractArray{<:WaveDependentCATKE}) = Field{Center, Center, Nothing}(grid) # by type, never reading a GPU array on the host

@inline langmuir_parameter(i, j, grid, ::Nothing) = zero(grid)
@inline langmuir_parameter(i, j, grid, χ) = @inbounds χ[i, j, 1]
@inline langmuir_enhancement(χ, Cᴸ, Cχ) = 1 + Cᴸ * χ / (χ + Cχ)

#####
##### Langmuir parameter χ = |uˢ(-zˢ)| / u★ from the model's Stokes drift
#####

model_stokes_drift(model) = hasproperty(model, :stokes_drift) ? model.stokes_drift : nothing

compute_langmuir_parameter!(::Nothing, closure, model) = nothing

function compute_langmuir_parameter!(χ, closure, model)
    grid = model.grid
    velocities = model.velocities
    top_velocity_bcs = (u = velocities.u.boundary_conditions.top,
                        v = velocities.v.boundary_conditions.top)
    fields = merge(velocities, model.tracers)
    launch!(model.architecture, grid, :xy, _compute_langmuir_parameter!, χ, grid, closure,
            model_stokes_drift(model), top_velocity_bcs, model.clock, fields)
    return nothing
end

@kernel function _compute_langmuir_parameter!(χ, grid, closure, stokes_drift, top_velocity_bcs, clock, fields)
    i, j = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    zᴿ = - closure_ij.mixing_length.zˢ
    time = clock.time

    # Integrate the Stokes shear from the bottom up to z = zᴿ
    uˢ = zero(grid)
    vˢ = zero(grid)
    for k in 1:grid.Nz
        z⁻ = znode(i, j, k, grid, Center(), Center(), Face())
        z⁺ = znode(i, j, k+1, grid, Center(), Center(), Face())
        Δz = z⁺ - z⁻
        fraction = clamp((min(z⁺, zᴿ) - z⁻) / Δz, zero(grid), one(grid))
        ∂z_uˢ = (∂z_uˢ_ccf(i, j, k, grid, stokes_drift, time) + ∂z_uˢ_ccf(i, j, k+1, grid, stokes_drift, time)) / 2
        ∂z_vˢ = (∂z_vˢ_ccf(i, j, k, grid, stokes_drift, time) + ∂z_vˢ_ccf(i, j, k+1, grid, stokes_drift, time)) / 2
        uˢ += fraction * Δz * ∂z_uˢ
        vˢ += fraction * Δz * ∂z_vˢ
    end

    u★ = friction_velocity(i, j, grid, clock, fields, top_velocity_bcs)
    χᵢⱼ = ifelse(u★ > 0, sqrt(uˢ^2 + vˢ^2) / u★, zero(grid))
    @inbounds χ[i, j, 1] = χᵢⱼ
end

#####
##### Stability functions
#####

@inline function turbulence_augmented_stability_function(N², S², ℓ, w★, C⁰, C⁺, C⁻, ml)
    τ² = (ℓ / w★)^2
    αN = τ² * N²
    αM = τ² * S²
    stable = N² ≥ 0
    CRi = ifelse(stable, ml.CRi⁺, ml.CRi⁻)
    Cα  = ifelse(stable, ml.Cα⁺, ml.Cα⁻)
    Riₜ = abs(αN) / (CRi * αM + Cα)
    ξ = Riₜ / (1 + Riₜ)
    C∞ = ifelse(stable, C⁺, C⁻)
    return C⁰ + (C∞ - C⁰) * (3ξ^2 - 2ξ^3)
end

# Geometric length min(L Cˢ d, Cᵇ h, √e/N): waves lengthen only the surface wall distance
@inline function wave_stable_lengthᶜᶜᶠ(i, j, k, grid, closure, L, tracers, buoyancy)
    ml = closure.mixing_length
    d = min(L * ml.Cˢ * depthᶜᶜᶠ(i, j, k, grid), ml.Cᵇ * height_above_bottomᶜᶜᶠ(i, j, k, grid))
    ℓᴺ = stratification_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure, tracers.e, tracers, buoyancy)
    ℓ = min(d, ℓᴺ)
    return ifelse(isnan(ℓ), d, ℓ)
end

@inline function shear_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure, C⁰, C⁺, C⁻, velocities, tracers, buoyancy, L)
    ℓ = stable_length_scaleᶜᶜᶠ(i, j, k, grid, closure, tracers.e, velocities, tracers, buoyancy)
    ℓᴸ = wave_stable_lengthᶜᶜᶠ(i, j, k, grid, closure, L, tracers, buoyancy)
    w★ = ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure, tracers.e)
    N² = ∂z_b(i, j, k, grid, buoyancy, tracers)
    S² = shearᶜᶜᶠ(i, j, k, grid, velocities.u, velocities.v)
    S = turbulence_augmented_stability_function(N², S², ℓ, w★, C⁰, C⁺, C⁻, closure.mixing_length) # τ without waves
    return S * ℓᴸ
end

# Dissipation geometry min(CʷD ℓʷ, ℓᴺ), with ℓʷ the wall distance of the mixing lengths.
# The stability function (and so its time scale) uses the mixing geometry.
@inline function dissipation_stable_lengthᶜᶜᶜ(i, j, k, grid, closure, tracers, buoyancy)
    ml = closure.mixing_length
    ℓʷ = min(ml.Cˢ * depthᶜᶜᶜ(i, j, k, grid), ml.Cᵇ * height_above_bottomᶜᶜᶜ(i, j, k, grid))
    ℓʷ = ml.CʷD * ℓʷ
    ℓᴺ = stratification_mixing_lengthᶜᶜᶜ(i, j, k, grid, closure, tracers.e, tracers, buoyancy)
    ℓ = min(ℓʷ, ℓᴺ)
    return ifelse(isnan(ℓ), ℓʷ, ℓ)
end

@inline function dissipation_stability_functionᶜᶜᶜ(i, j, k, grid, closure, velocities, tracers, buoyancy)
    ml = closure.mixing_length
    ℓ = stable_length_scaleᶜᶜᶜ(i, j, k, grid, closure, tracers.e, velocities, tracers, buoyancy)
    w★ = turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, tracers.e)
    N² = ℑbzᵃᵃᶜ(i, j, k, grid, ∂z_b, buoyancy, tracers)
    S² = shearᶜᶜᶜ(i, j, k, grid, velocities.u, velocities.v)
    return turbulence_augmented_stability_function(N², S², ℓ, w★, ml.C⁰D, ml.C⁺D, ml.C⁻D, ml)
end

# Choose the larger of the convective and shear lengths, multiply by F, then cap by the column depth
@inline function combined_length(i, j, grid, ℓʰ, ℓ★, F = one(grid))
    ℓʰ = ifelse(isnan(ℓʰ), zero(grid), ℓʰ)
    ℓ★ = ifelse(isnan(ℓ★), zero(grid), ℓ★)
    ℓ = max(ℓ★, ℓʰ) * F
    H = static_column_depthᶜᶜᵃ(i, j, grid)
    return min(H, ℓ)
end

@inline function face_length(i, j, k, grid, closure::WaveDependentCATKE, C⁰, C⁺, C⁻, Cᶜ, Cᵉ, Cᴸ,
                             velocities, tracers, buoyancy, closure_fields, Cᴸˡ = zero(grid))
    ml = closure.mixing_length
    ℓʰ = convective_length_scaleᶜᶜᶠ(i, j, k, grid, closure, Cᶜ, Cᵉ, ml.Cˢᵖ,
                                    velocities, tracers, buoyancy, closure_fields, ml.Cᶜᵃᵖ)
    χ = langmuir_parameter(i, j, grid, closure_fields.langmuir_parameter)
    L = langmuir_enhancement(χ, Cᴸ, ml.Cχ)
    ℓ★ = shear_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure, C⁰, C⁺, C⁻, velocities, tracers, buoyancy, L)
    F = 1 + Cᴸˡ * χ
    return combined_length(i, j, grid, ℓʰ, ℓ★, F)
end

@inline function momentum_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure::WaveDependentCATKE, velocities, tracers, buoyancy, closure_fields)
    ml = closure.mixing_length
    return face_length(i, j, k, grid, closure, ml.C⁰u, ml.C⁺u, ml.C⁻u, ml.Cᶜu, ml.Cᵉu, ml.Cᴸu,
                       velocities, tracers, buoyancy, closure_fields)
end

@inline function tracer_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure::WaveDependentCATKE, velocities, tracers, buoyancy, closure_fields)
    ml = closure.mixing_length
    return face_length(i, j, k, grid, closure, ml.C⁰c, ml.C⁺c, ml.C⁻c, ml.Cᶜc, ml.Cᵉc, ml.Cᴸc,
                       velocities, tracers, buoyancy, closure_fields)
end

@inline function TKE_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure::WaveDependentCATKE, velocities, tracers, buoyancy, closure_fields)
    ml = closure.mixing_length
    return face_length(i, j, k, grid, closure, ml.C⁰e, ml.C⁺e, ml.C⁻e, ml.Cᶜe, ml.Cᵉe, ml.Cᴸu,
                       velocities, tracers, buoyancy, closure_fields, ml.Cᴸe)
end

@inline function dissipation_length_scaleᶜᶜᶜ(i, j, k, grid, closure::WaveDependentCATKE, velocities, tracers, buoyancy, closure_fields)
    ml = closure.mixing_length
    ℓʰ = convective_length_scaleᶜᶜᶜ(i, j, k, grid, closure, ml.CᶜD, ml.CᵉD, ml.Cˢᵖ,
                                    velocities, tracers, buoyancy, closure_fields, ml.Cᶜᵃᵖ)
    S = dissipation_stability_functionᶜᶜᶜ(i, j, k, grid, closure, velocities, tracers, buoyancy)
    ℓᵍ = dissipation_stable_lengthᶜᶜᶜ(i, j, k, grid, closure, tracers, buoyancy)
    χ = langmuir_parameter(i, j, grid, closure_fields.langmuir_parameter)
    L = langmuir_enhancement(χ, ml.CᴸD, ml.Cχ) # waves lengthen the dissipation length
    return combined_length(i, j, grid, ℓʰ, L * ℓᵍ / S)
end

Base.summary(::WaveDependentMixingLength) = "TKEBasedVerticalDiffusivities.WaveDependentMixingLength"

function Base.show(io::IO, ml::WaveDependentMixingLength)
    print(io, summary(ml), " parameters:")
    for name in fieldnames(WaveDependentMixingLength)
        print(io, "\n ├── ", name, " = ", getfield(ml, name))
    end
    return nothing
end

function Base.show(io::IO, closure::WaveDependentCATKE)
    print(io, summary(closure), '\n')
    show(io, closure.mixing_length)
    print(io, '\n')
    show(io, closure.turbulent_kinetic_energy_equation)
    return nothing
end
