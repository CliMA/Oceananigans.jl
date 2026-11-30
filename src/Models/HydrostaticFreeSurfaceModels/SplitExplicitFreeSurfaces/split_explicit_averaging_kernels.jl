####
#### Averaging kernels for the SplitExplicitFreeSurface
####
#
# An averaging kernel is a function of τ, the barotropic substep normalized by the baroclinic step.
# The moments of the resulting weights wₘ set the order of the filtered barotropic mode:
#
#   μ₀ = ∑ wₘ = 1 and μ₁ = ∑ wₘ τₘ = 1 (conservation and consistency, always enforced)
#   μ₂ = ∑ wₘ (τₘ - 1)²                (diffusion)
#   μ₃ = ∑ wₘ (τₘ - 1)³                (dispersion)
#
# μ₂ = 0 gives second order and μ₂ = μ₃ = 0 third order, realized only if the barotropic substep is at
# least as accurate (`RungeKutta3Scheme`). Kernels with μ₂ = 0 are less stable at strong stratification.
#
# - `nothing`: no averaging, only for simple tests
# - `ConstantAveragingKernel()`:            μ₂ ≫ 0
# - `CosineAveragingKernel()`:              μ₂ > 0, μ₃ = 0
# - `averaging_shape_function`:             μ₂ > 0, Shchepetkin and McWilliams (2005), the default
# - `LowDissipationAveragingKernel()`:      μ₂ = 0, the same shape with `r` retuned
# - `OptimizedAsymmetricAveragingKernel()`: μ₂ = μ₃ = 0, minimax shape

struct ConstantAveragingKernel            <: Function end
struct CosineAveragingKernel              <: Function end
struct LowDissipationAveragingKernel      <: Function end
struct OptimizedAsymmetricAveragingKernel <: Function end

#####
##### From a shape function to the substep weights
#####

# Sample `shape` on the substep grid, keep the leading weights that `retain` accepts, normalize them, and
# rescale the substep so that μ₁ = 1.
function trimmed_weights(FT, substeps, shape, retain = !=(0))
    τᶠ  = range(FT(0), FT(2), length = substeps+1)
    raw = map(shape, τᶠ[2:end])
    M★  = something(findlast(retain, raw), firstindex(raw))

    w = collect(raw[1:M★])
    w ./= sum(w)

    Δτ = τᶠ[2] - τᶠ[1]
    return FT(Δτ / (sum(w .* (1:M★)) * Δτ)), w
end

@inline kernel_moment(Δτ, w, p) = sum(w[m] * (m * Δτ - 1)^p for m in eachindex(w))

# The transport weights are the reversed cumulative sum of the averaging weights.
function weights_from_shape(FT, substeps, shape, retain = !=(0))
    Δτ, w = trimmed_weights(FT, substeps, shape, retain)
    t = [Δτ * sum(@view w[m:end]) for m in eachindex(w)]
    return Δτ, FT.(w), FT.(t)
end

# A user-supplied kernel is trimmed where it turns negative, rather than at the end of its support.
weights_from_substeps(FT, substeps, averaging_kernel) = weights_from_shape(FT, substeps, averaging_kernel, >(0))

# Without an averaging kernel we take the endpoint.
@inline function weights_from_substeps(FT, substeps, ::Nothing)
    fractional_step   = one(FT) / substeps
    averaging_weights = FT[m == substeps ? one(FT) : zero(FT) for m in 1:substeps]
    transport_weights = FT[one(FT) / substeps for _ in 1:substeps]
    return fractional_step, averaging_weights, transport_weights
end

#####
##### Shchepetkin and McWilliams (2005), and its μ₂ = 0 retuning
#####

@inline (::CosineAveragingKernel)(τ::FT) where FT = τ ≥ 0.5 && τ ≤ 1.5 ? convert(FT, 1 + cos(2π * (τ - 1))) : zero(FT)
@inline (::ConstantAveragingKernel)(τ::FT) where FT = convert(FT, 1)

# (p = 2, q = 4) minimize dispersion error from Shchepetkin and McWilliams (2005): https://doi.org/10.1016/j.ocemod.2004.08.002
@inline function averaging_shape_function(τ::FT; p = 2, q = 4, r = FT(0.18927)) where FT
    τ₀ = (p + 2) * (p + q + 2) / (p + 1) / (p + q + 1)
    return (τ / τ₀)^p * (1 - (τ / τ₀)^q) - r * (τ / τ₀)
end

# `r` is bisected for μ₂ = 0, or set to 0.285 when μ₂ keeps its sign over [rₗ, rₕ].
function weights_from_substeps(FT, substeps, ::LowDissipationAveragingKernel)
    shape(r) = τ -> averaging_shape_function(τ; r = convert(FT, r))
    μ₂(r) = kernel_moment(trimmed_weights(FT, substeps, shape(r), >(0))..., 2)

    rₗ, rₕ = FT(0.18927), FT(0.9)
    μ₂ₗ = μ₂(rₗ)
    μ₂ₗ * μ₂(rₕ) > 0 && return weights_from_shape(FT, substeps, shape(FT(0.285)), >(0))

    for _ in 1:80
        r   = (rₗ + rₕ) / 2
        μ₂ᵣ = μ₂(r)
        if μ₂ₗ * μ₂ᵣ ≤ 0
            rₕ = r
        else
            rₗ, μ₂ₗ = r, μ₂ᵣ
        end
    end

    return weights_from_shape(FT, substeps, shape((rₗ + rₕ) / 2), >(0))
end

#####
##### Minimax-optimized μ₂ = μ₃ = 0 kernel
#####

# v(τ) = (1 - u²)^p ∑_{k=0}^{4} bₖ uᵏ with u = (τ - c)/R. The moments are linear in b, so μ₀ = 1 and
# μ₁ = μ₂ = μ₃ = 0 are four equations on the five bₖ, solved on the substep grid itself: the moments are
# exact for every `substeps`.
const optimized_asymmetric_radius = 0.864972
const optimized_asymmetric_center = 0.909165
const optimized_asymmetric_power  = 0.595115

function weights_from_substeps(FT, substeps, ::OptimizedAsymmetricAveragingKernel)
    R, c, p = FT(optimized_asymmetric_radius), FT(optimized_asymmetric_center), FT(optimized_asymmetric_power)
    basis(τ, k) = (u = (τ - c) / R; abs(u) ≤ 1 ? (1 - u^2)^p * u^k : zero(FT))

    τᶠ = collect(range(FT(0), FT(2), length = substeps+1)[2:end])
    A  = FT[sum(basis.(τᶠ, k) .* (τᶠ .- 1).^(j-1)) for j in 1:4, k in 0:4]
    b  = A \ FT[1, 0, 0, 0]

    return weights_from_shape(FT, substeps, τ -> sum(b[k+1] * basis(τ, k) for k in 0:4))
end
