include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans: fully_supported_float_types
using Oceananigans.Advection: BFloat16, beta_loop, biased_weno_weights, global_smoothness_indicator, weno_reconstruction,
                              zweno_regularization, zweno_alpha_loop, weight_normalization, unnormalized_weno_weights, C★,
                              biased_interpolate_xᶠᶜᶜ, RightBias, materialize_advection
using Oceananigans.Utils: NormalDivision, BackendOptimizedDivision, ConvertingDivision

# ZWENO weights evaluated in BigFloat from the smoothness indicators of `scheme`, so that only the α computation
# is compared and not the precision of β, which carries 8 significant bits in BFloat16. The regularization ϵ★
# defaults to that of `scheme`.
function reference_weno_weights(scheme, β, τ, ϵ★ = zweno_regularization(scheme, β))
    α = ntuple(r -> big(C★(scheme, Val(r - 1))) * (1 + (big(τ) / (big(β[r]) + big(ϵ★)))^2), length(β))
    return α ./ sum(α)
end

# A ramp of slope `jump` from the anchor over a linear background of slope `slope`
jump_stencil(FT, buffer, slope, jump) = ntuple(i -> FT(slope * (i - 1) + jump * max(0, i - buffer)), 2buffer - 1)

# A smooth profile with a large mean, ρθ ≈ 300 with O(0.1) perturbations, which rounds to a constant in BFloat16
smooth_stencil(FT, buffer) = ntuple(i -> FT(300 + 0.1 * sinpi((i - 1) / buffer)), 2buffer - 1)

@testset "WENO weights beside a jump and on a smooth profile [$FT]" for FT in fully_supported_float_types
    # Beside a flat stencil β = 0, and on a background slope the jumps take τ / β up to 2⁹⁶, whose square
    # overflows every 8-exponent-bit format.
    # Third order matters because it is the fallback near immersed boundaries.
    for order in (3, 5, 7, 9)
        buffer = (order + 1) ÷ 2
        stencils = [jump_stencil(FT, buffer, slope, jump) for slope in (0, 1000) for jump in exp2.(8:8:56)]
        push!(stencils, smooth_stencil(FT, buffer))

        for S in stencils, weight_computation in (NormalDivision, BackendOptimizedDivision)
            δ = ntuple(i -> S[i+1] - S[i], Val(2buffer - 2))
            scheme = WENO(FT; order, weight_computation)
            ω = biased_weno_weights(δ, nothing, scheme)

            β = beta_loop(scheme, δ)
            τ = global_smoothness_indicator(Val(buffer), β)
            reference = reference_weno_weights(scheme, β, τ)

            @test all(>=(0), β)
            @test all(isfinite, ω)
            @test sum(ω) ≈ 1
            # subnormal weights are imprecise, and cannot influence the reconstruction
            @test all(isapprox.(ω, reference; rtol=20eps(eltype(ω)), atol=floatmin(eltype(ω))))

            # the whole chain against its BigFloat counterpart with the same regularization: the FT-rounded
            # smoothness coefficients move the weights by O(eps(FT)), about 10 ulps in practice
            big_scheme = WENO(BigFloat; order, weight_computation)
            βᵇ = beta_loop(big_scheme, big.(δ))
            τᵇ = global_smoothness_indicator(Val(buffer), βᵇ)
            reference = reference_weno_weights(big_scheme, βᵇ, τᵇ, zweno_regularization(scheme, FT.(βᵇ)))
            @test all(isapprox.(ω, reference; rtol=30eps(FT), atol=floatmin(eltype(ω))))

            # The reconstruction agrees with the BigFloat one to the precision of FT, relative to the magnitude
            # of the stencil values. The regularization depends on FT, so the BigFloat weights use that of `scheme`.
            ψ̂ = weno_reconstruction(scheme, S[buffer], δ, ω)
            ψ̂ᵇ = weno_reconstruction(big_scheme, big(S[buffer]), big.(δ), reference)
            @test abs(ψ̂ - ψ̂ᵇ) ≤ 10eps(FT) * maximum(abs, big.(S))
        end
    end
end

@testset "WENO weights where the flow is smooth [$FT]" for FT in fully_supported_float_types
    for order in (3, 5, 7, 9)
        buffer = (order + 1) ÷ 2
        δ = ntuple(_ -> one(FT), Val(2buffer - 2)) # linear field ⇒ every β equal ⇒ τ = 0

        for weight_computation in (NormalDivision, BackendOptimizedDivision)
            scheme = WENO(FT; order, weight_computation)
            ω = biased_weno_weights(δ, nothing, scheme)
            optimal = ntuple(r -> big(C★(scheme, Val(r - 1))), buffer)
            optimal = optimal ./ sum(optimal) # the FT-rounded C★ do not sum exactly to one

            β = beta_loop(scheme, δ)
            τ = global_smoothness_indicator(Val(buffer), β)

            @test all(isfinite, ω)
            @test sum(ω) ≈ 1
            @test all(isapprox.(ω, reference_weno_weights(scheme, β, τ); rtol=100eps(eltype(ω))))
            # the β agree only to FT rounding, so τ ≠ 0 moves the weights off the optimal ones by O((τ / β)²)
            @test all(isapprox.(ω, optimal; rtol=4eps(eltype(ω)) + (τ / minimum(β))^2))
        end
    end
end

# BFloat16 weights are Float32, which has a fast approximate reciprocal
@testset "WENO weight type [$FT]" for FT in fully_supported_float_types
    weight_type = FT === BFloat16 ? Float32 : FT
    for order in (3, 5, 7, 9), weight_computation in (NormalDivision, BackendOptimizedDivision)
        buffer = (order + 1) ÷ 2
        S = jump_stencil(FT, buffer, 1, 256)
        δ = ntuple(i -> S[i+1] - S[i], Val(2buffer - 2))
        ω = biased_weno_weights(δ, nothing, WENO(FT; order, weight_computation))
        @test eltype(ω) === weight_type
    end
end

@testset "WENO weights do not depend on the amplitude of the stencil [$FT]" for FT in fully_supported_float_types
    for order in (3, 5, 7, 9), weight_computation in (NormalDivision, BackendOptimizedDivision, ConvertingDivision{Float32})
        buffer = (order + 1) ÷ 2
        scheme = WENO(FT; order, weight_computation)
        flat = ntuple(_ -> zero(FT), 2buffer - 1)

        for S in (jump_stencil(FT, buffer, 0, 1), jump_stencil(FT, buffer, 1, 4), smooth_stencil(FT, buffer), flat)
            δ = ntuple(i -> S[i+1] - S[i], Val(2buffer - 2))
            ω = biased_weno_weights(δ, nothing, scheme)
            @test all(isfinite, ω)

            # powers of two scale the stencil exactly, so the weights must not change at all
            for A in exp2.((-26, -13, 13))
                @test biased_weno_weights(FT(A) .* δ, nothing, scheme) == ω
            end
        end
    end
end

# [0, a, …, a, 0]: the first and last stencils mirror each other, and the inner ones are flat
symmetric_stencil(FT, buffer) = ntuple(i -> FT(1 < i < 2buffer - 1), 2buffer - 1)

@testset "WENO weights are continuous where τ = 0 [$FT]" for FT in fully_supported_float_types
    for order in (3, 5, 7, 9), weight_computation in (NormalDivision, BackendOptimizedDivision)
        buffer = (order + 1) ÷ 2
        scheme = WENO(FT; order, weight_computation)
        S = symmetric_stencil(FT, buffer)
        δ = ntuple(i -> S[i+1] - S[i], Val(2buffer - 2))
        β = beta_loop(scheme, δ)

        weights(τ) = (α = zweno_alpha_loop(scheme, β, τ); α .* weight_normalization(scheme, α))
        ω = weights(zero(β[1]))
        # a τ of k ulps of ∑β, as rounding in the smoothness indicators makes it where the exact τ is 0, moves the
        # weights by O(k² eps), even towards a flat stencil, β = 0
        k = 8
        τ = FT(k * eps(FT) * sum(β))
        @test all(isapprox.(weights(τ), ω; rtol=2k^2 * eps(FT) + 10eps(eltype(ω))))
    end
end

@testset "WENO face values at a symmetric stencil do not depend on the last bit of the data" begin
    # The right-biased reconstruction at face i reads cells i-N+1:i+N-1, here [0, a, …, a, 0]. τ is 0 there in exact
    # arithmetic for every order but 9, whose τ is symmetric in the stencils.
    for order in (3, 5, 7, 11)
        N = (order + 1) ÷ 2
        grid = RectilinearGrid(size=16, x=(0, 16), topology=(Periodic, Flat, Flat))
        weno = materialize_advection(WENO(; order), grid)
        upwind = materialize_advection(UpwindBiased(; order), grid)
        c = CenterField(grid)
        i = 9
        a = 1 / 12
        for δ in (0, eps(a), -eps(a))
            data = zeros(16)
            data[i-N+2:i+N-2] .= a
            data[i+N-2] += δ
            set!(c, data)
            # the linear weights, so the upwind-biased reconstruction of the same order
            @test biased_interpolate_xᶠᶜᶜ(i, 1, 1, grid, weno, RightBias, c) ≈
                  biased_interpolate_xᶠᶜᶜ(i, 1, 1, grid, upwind, RightBias, c) rtol=100eps(a)
        end
    end
end

@testset "WENO reconstruction from unnormalized weights [$FT]" for FT in fully_supported_float_types
    for order in (3, 5, 7, 9), weight_computation in (NormalDivision, BackendOptimizedDivision)
        buffer = (order + 1) ÷ 2
        scheme = WENO(FT; order, weight_computation)
        for S in (jump_stencil(FT, buffer, 1, 4), smooth_stencil(FT, buffer))
            δ = ntuple(i -> S[i+1] - S[i], Val(2buffer - 2))
            α = unnormalized_weno_weights(δ, scheme)
            Σα⁻¹ = weight_normalization(scheme, α)
            ψ̂ = weno_reconstruction(scheme, S[buffer], δ, α, Σα⁻¹)
            @test ψ̂ ≈ weno_reconstruction(scheme, S[buffer], δ, biased_weno_weights(δ, nothing, scheme)) rtol=10eps(FT)
        end
    end
end
