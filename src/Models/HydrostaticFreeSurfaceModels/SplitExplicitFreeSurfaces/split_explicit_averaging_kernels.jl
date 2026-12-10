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
# - `ConstantAveragingKernel()`:                  μ₂ ≫ 0
# - `CosineAveragingKernel()`:                    μ₂ > 0, μ₃ = 0
# - `LowDissipationAveragingKernel()`:            μ₂ > 0, Shchepetkin and McWilliams (2005), the default
# - `LowDissipationAveragingKernel(r = 0.28453)`: μ₂ → 0 as the substeps increase
# - `OptimizedAsymmetricAveragingKernel()`:       μ₂ = μ₃ = 0, minimax shape

struct ConstantAveragingKernel end
struct CosineAveragingKernel end
struct OptimizedAsymmetricAveragingKernel end

struct LowDissipationAveragingKernel{FT}
    r :: FT
end

"""
$(SIGNATURES)

The averaging kernel `(τ / τ₀)ᵖ (1 - (τ / τ₀)^q) - r τ / τ₀` of Shchepetkin and McWilliams (2005), with `p = 2`
and `q = 4`, which minimize the dispersion error, and `τ₀ = (p + 2) (p + q + 2) / (p + 1) / (p + q + 1)`.
With `r = 0.28453` the second moment μ₂ of the weights tends to zero as the number of substeps increases.
"""
LowDissipationAveragingKernel(; r = 0.18927) = LowDissipationAveragingKernel(r)

(::ConstantAveragingKernel)(τ::FT) where FT = convert(FT, 1)
(::CosineAveragingKernel)(τ::FT)   where FT = τ ≥ 1//2 && τ ≤ 3//2 ? convert(FT, 1 + cos(2π * (τ - 1))) : zero(FT)

# https://doi.org/10.1016/j.ocemod.2004.08.002
function (kernel::LowDissipationAveragingKernel)(τ::FT) where FT
    p  = 2
    q  = 4
    r  = convert(FT, kernel.r)
    τ₀ = (p + 2) * (p + q + 2) / (p + 1) / (p + q + 1)
    return (τ / τ₀)^p * (1 - (τ / τ₀)^q) - r * (τ / τ₀)
end

#####
##### From the samples of a kernel to the substep weights
#####

# The averaging weights wₘ are the samples of the kernel at the substep times τₘ = m Δτ, normalized to ∑ wₘ = 1.
# Dividing the substep Δτ by the first moment μ₁ = ∑ wₘ m Δτ sets μ₁ = 1.
# The transport weights are the reversed cumulative sums ∑ₙ₌ₘ wₙ times the fractional step.
function weights_from_samples(FT, Δτ, samples)
    M★ = length(samples)
    w  = samples ./ sum(samples)
    μ₁ = sum(w .* (1:M★)) * Δτ
    fractional_step   = FT(Δτ / μ₁)
    transport_weights = [fractional_step * sum(w[m:M★]) for m in 1:M★]
    return fractional_step, FT.(w), FT.(transport_weights)
end

# The kernel is sampled up to its last positive sample.
function weights_from_substeps(FT, substeps, averaging_kernel)
    τ = range(FT(0), FT(2), length = substeps+1)
    samples = map(averaging_kernel, τ[2:end])

    M★ = findlast(sample -> sample > 0, samples)
    M★ = isnothing(M★) ? 1 : M★

    Δτ = τ[2] - τ[1]

    return weights_from_samples(FT, Δτ, samples[1:M★])
end

# Without an averaging kernel we take the endpoint.
function weights_from_substeps(FT, substeps, ::Nothing)
    fractional_step   = one(FT) / substeps
    averaging_weights = FT[m == substeps ? one(FT) : zero(FT) for m in 1:substeps]
    transport_weights = FT[one(FT) / substeps for _ in 1:substeps]
    return fractional_step, averaging_weights, transport_weights
end

#####
##### Minimax-optimized μ₂ = μ₃ = 0 kernel
#####

# v(τ) = ∑_{k=0}^{4} bₖ φₖ(τ) with φₖ = (1 - u²)ᵖ uᵏ and u = (τ - c)/R. The moments are linear in b, so μ₀ = 1
# and μ₁ = μ₂ = μ₃ = 0 are four equations on the five bₖ, solved on the substep grid itself: the moments are
# exact for every `substeps`.
const optimized_asymmetric_radius = 0.864972
const optimized_asymmetric_center = 0.909165
const optimized_asymmetric_power  = 0.595115

function weights_from_substeps(FT, substeps, ::OptimizedAsymmetricAveragingKernel)
    R = FT(optimized_asymmetric_radius)
    c = FT(optimized_asymmetric_center)
    p = FT(optimized_asymmetric_power)

    function φ(τ, k)
        u = (τ - c) / R
        return abs(u) ≤ 1 ? (1 - u^2)^p * u^k : zero(FT)
    end

    τ = range(FT(0), FT(2), length = substeps+1)
    substep_times = collect(τ[2:end])

    A = zeros(FT, 4, 5)
    for j in 1:4, k in 0:4
        A[j, k+1] = sum(φ.(substep_times, k) .* (substep_times .- 1).^(j-1))
    end
    b = A \ FT[1, 0, 0, 0]

    # v changes sign inside its support, so the samples are kept up to the last nonzero one.
    samples = [sum(b[k+1] * φ(τₘ, k) for k in 0:4) for τₘ in substep_times]

    M★ = findlast(sample -> sample != 0, samples)
    M★ = isnothing(M★) ? 1 : M★

    Δτ = τ[2] - τ[1]

    return weights_from_samples(FT, Δτ, samples[1:M★])
end
