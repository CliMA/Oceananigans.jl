using Adapt: Adapt
using StaticArrays: SMatrix
using Oceananigans.Grids: Face, Center
using Oceananigans.Operators: ∂xᶠᶜᶜ, ∂yᶜᶠᶜ
using Oceananigans.TimeSteppers: SplitRungeKuttaTimeStepper, SSPRungeKutta3TimeStepper,
                                 MultiStageTimeStepper, number_of_stages, ssp_stage_fractions

#####
##### Time reconstruction of the slow forcing across the barotropic sub-cycle
#####

"""
    FrozenSlowForcing()

Hold the slow forcing fixed across the barotropic sub-cycle [Shchepetkin and McWilliams (2005)](@cite Shchepetkin2005).
"""
struct FrozenSlowForcing end

# Selects the depth-integrated hydrostatic pressure gradient, -∫ ∇ₕ p′ dz, as the only reconstructed part of the slow forcing
struct HydrostaticPressureGradient{U, V}
    Pᵁ :: U   # the pressure gradient of the last stage
    Pⱽ :: V
end

HydrostaticPressureGradient() = HydrostaticPressureGradient(nothing, nothing)

Adapt.adapt_structure(to, pg::HydrostaticPressureGradient) = HydrostaticPressureGradient(Adapt.adapt(to, pg.Pᵁ), Adapt.adapt(to, pg.Pⱽ))

"""
    ProgressiveSlowForcing(timestepper = SplitRungeKuttaTimeStepper(stages = 3); reconstructed_terms = :pressure_gradient)

Reconstruct the slow forcing across the barotropic sub-cycle [Silvestri et al. (2026)](@cite Silvestri2026RK3) with a
polynomial in time through the forcings of the stages computed so far: constant at the first stage, linear at the
second, quadratic from the third on (least squares past three stages). `timestepper` must be the one that steps the
model.

`reconstructed_terms` is `:pressure_gradient`, the depth-integrated hydrostatic pressure gradient only, with the rest of
the forcing held at its value at the current stage, or `:all`, the whole depth-integrated slow forcing.
"""
struct ProgressiveSlowForcing{U, V, P, W, T}
    Gᵁ :: U                 # the forcings of the stages before the last one
    Gⱽ :: V
    pressure_gradient :: P  # `nothing` when the whole forcing is reconstructed
    weights :: W            # per stage, the weights of each stage forcing in (F₀, F₁, F₂)
    nodes :: T              # cₘ, the fraction of Δt at which stage m samples the forcing
end

function ProgressiveSlowForcing(timestepper = SplitRungeKuttaTimeStepper(stages = 3); reconstructed_terms = :pressure_gradient)
    if reconstructed_terms === :all
        pressure_gradient = nothing
    elseif reconstructed_terms === :pressure_gradient
        pressure_gradient = HydrostaticPressureGradient()
    else
        throw(ArgumentError("reconstructed_terms must be :all or :pressure_gradient, got $reconstructed_terms."))
    end

    M = number_of_stages(timestepper)
    M > 1 || throw(ArgumentError("A slow-forcing reconstruction needs at least two stages, got $M."))

    N = M - 1
    c = runge_kutta_nodes(timestepper)
    weights = Tuple(stage_weights(c, m, N) for m in 1:M)

    return ProgressiveSlowForcing(Tuple(nothing for n in 1:N), Tuple(nothing for n in 1:N), pressure_gradient, weights, c)
end

materialize_slow_forcing(::FrozenSlowForcing, grid, args...) = FrozenSlowForcing()

function materialize_slow_forcing(sf::ProgressiveSlowForcing, grid, u_bcs, v_bcs)
    N  = length(sf.Gᵁ)
    Gᵁ = ntuple(n -> Field{Face, Center, Nothing}(grid, boundary_conditions = u_bcs), N)
    Gⱽ = ntuple(n -> Field{Center, Face, Nothing}(grid, boundary_conditions = v_bcs), N)
    pressure_gradient = materialize_pressure_gradient(sf.pressure_gradient, grid, u_bcs, v_bcs)
    return ProgressiveSlowForcing(Gᵁ, Gⱽ, pressure_gradient, sf.weights, sf.nodes)
end

materialize_pressure_gradient(::Nothing, args...) = nothing

materialize_pressure_gradient(::HydrostaticPressureGradient, grid, u_bcs, v_bcs) =
    HydrostaticPressureGradient(Field{Face, Center, Nothing}(grid, boundary_conditions = u_bcs),
                                Field{Center, Face, Nothing}(grid, boundary_conditions = v_bcs))

Adapt.adapt_structure(to, sf::ProgressiveSlowForcing) =
    ProgressiveSlowForcing(Adapt.adapt(to, sf.Gᵁ),
                           Adapt.adapt(to, sf.Gⱽ),
                           Adapt.adapt(to, sf.pressure_gradient),
                           Adapt.adapt(to, sf.weights),
                           Adapt.adapt(to, sf.nodes))

# The stage values are rebuilt within every time step.
Oceananigans.prognostic_state(::FrozenSlowForcing) = nothing
Oceananigans.prognostic_state(::ProgressiveSlowForcing) = nothing

#####
##### The weights of the stage forcings, built once on the host
#####

# cₘ, the fraction of Δt at which stage m samples the slow forcing: the state entering stage m approximates tⁿ + cₘ Δt
runge_kutta_nodes(ts::SplitRungeKuttaTimeStepper) = (0.0, ntuple(m -> 1 / ts.β[m], number_of_stages(ts) - 1)...)
runge_kutta_nodes(::SSPRungeKutta3TimeStepper)    = (0.0, 1.0, 1/2)

# Weights of F(σ) = F₀ + F₁ σ + F₂ σ², with σ = s / Δt, fitted to the forcings of stages 1 to m. Row k holds the weights
# of Fₖ₋₁: column j < m weighs the stored forcing of stage j, column N + 1 the forcing of stage m.
function stage_weights(c, m, N)
    D = min(m, 3)
    V = SMatrix{m, D}([c[j]^(k - 1) for j in 1:m, k in 1:D])
    X = m == D ? inv(V) : inv(V' * V) * V'  # least squares past three stages

    w = zeros(3, N + 1)
    w[1:D, 1:m-1] .= X[:, 1:m-1]
    w[1:D, N+1]   .= X[:, m]

    return ntuple(k -> Tuple(w[k, :]), 3)
end

#####
##### The reconstruction of the current stage
#####

# The step each stage passes in, Δt / βₘ for split Runge-Kutta and Δt for SSP, back to Δt
@inline reconstruction_timestep(ts::SSPRungeKutta3TimeStepper,  stage, Δτ) = Δτ
@inline reconstruction_timestep(ts::SplitRungeKuttaTimeStepper, stage, Δτ) = @inbounds Δτ * ts.β[stage]

# Where stage m stores its forcing: cache slot m, or the pressure-gradient fields for the last stage, which has no slot
stage_storage(sf, stage) = stage ≤ length(sf.Gᵁ) ? (sf.Gᵁ[stage], sf.Gⱽ[stage]) : (sf.pressure_gradient.Pᵁ, sf.pressure_gradient.Pⱽ)

stage_reconstruction(slow_forcing, timestepper, stage, Δτ) = (nothing, nothing, nothing)

function stage_reconstruction(sf::ProgressiveSlowForcing, timestepper::MultiStageTimeStepper, stage, Δτ)
    w₀, w₁, w₂ = sf.weights[stage]
    Δt = reconstruction_timestep(timestepper, stage, Δτ)
    w = (w₀, w₁ ./ Δt, w₂ ./ Δt^2)

    if isnothing(sf.pressure_gradient)
        return sf.Gᵁ, sf.Gⱽ, w
    else
        Pᵁ, Pⱽ = stage_storage(sf, stage)
        return PressureGradientStages(sf.Gᵁ, Pᵁ), PressureGradientStages(sf.Gⱽ, Pⱽ), w
    end
end

#####
##### Evaluation inside the substep kernel
#####

# `s` is the midpoint of the current barotropic substep, measured from tⁿ
@inline slow_forcing(i, j, Gᴴ, ::Nothing, w, s) = @inbounds Gᴴ[i, j, 1]
@inline slow_forcing(i, j, Gᴴ, Gᶜ::NTuple, w, s) = @inbounds reconstruction_polynomial(i, j, Gᴴ[i, j, 1], Gᶜ, w, s)

# The stored pressure gradients and the one of the current stage
struct PressureGradientStages{S, C}
    stages  :: S
    current :: C
end

Adapt.adapt_structure(to, p::PressureGradientStages) = PressureGradientStages(Adapt.adapt(to, p.stages), Adapt.adapt(to, p.current))

@inline function slow_forcing(i, j, Gᴴ, Pᶜ::PressureGradientStages, w, s)
    @inbounds Pᴹ = Pᶜ.current[i, j, 1]
    @inbounds Gᴹ = Gᴴ[i, j, 1]
    return Gᴹ - Pᴹ + reconstruction_polynomial(i, j, Pᴹ, Pᶜ.stages, w, s)
end

# F(s) = F₀ + F₁ s + F₂ s², each coefficient a weighted sum of the stored stage forcings and the current one, Gᴹ
@inline function reconstruction_polynomial(i, j, Gᴹ, Gᶜ, w, s)
    G = (map(Gⁿ -> @inbounds(Gⁿ[i, j, 1]), Gᶜ)..., Gᴹ)
    w₀, w₁, w₂ = w
    F₀ = sum(w₀ .* G)
    F₁ = sum(w₁ .* G)
    F₂ = sum(w₂ .* G)
    return F₀ + F₁ * s + F₂ * s^2
end

#####
##### Storing the stage forcings
#####

@inline stage_forcingᶠᶜ(i, j, grid, Gᵁ, ::Nothing) = @inbounds Gᵁ[i, j, 1]
@inline stage_forcingᶜᶠ(i, j, grid, Gⱽ, ::Nothing) = @inbounds Gⱽ[i, j, 1]

# The depth-integrated hydrostatic pressure gradient, -∫ ∇ₕ p′ dz
@inline function stage_forcingᶠᶜ(i, j, grid, Gᵁ, p′)
    Pˣ = zero(grid)
    for k in 1:grid.Nz
        @inbounds Pˣ -= Δzᶠᶜᶜ(i, j, k, grid) * ∂xᶠᶜᶜ(i, j, k, grid, p′) * !peripheral_node(i, j, k, grid, Face(), Center(), Center())
    end
    return Pˣ
end

@inline function stage_forcingᶜᶠ(i, j, grid, Gⱽ, p′)
    Pʸ = zero(grid)
    for k in 1:grid.Nz
        @inbounds Pʸ -= Δzᶜᶠᶜ(i, j, k, grid) * ∂yᶜᶠᶜ(i, j, k, grid, p′) * !peripheral_node(i, j, k, grid, Center(), Face(), Center())
    end
    return Pʸ
end

@kernel function _store_stage_slow_forcing!(Fᵁ, Fⱽ, grid, Gᵁ, Gⱽ, p′)
    i, j = @index(Global, NTuple)
    @inbounds Fᵁ[i, j, 1] = stage_forcingᶠᶜ(i, j, grid, Gᵁ, p′)
    @inbounds Fⱽ[i, j, 1] = stage_forcingᶜᶠ(i, j, grid, Gⱽ, p′)
end

store_stage_slow_forcing!(::FrozenSlowForcing, args...) = nothing

function store_stage_slow_forcing!(sf::ProgressiveSlowForcing, grid, Gᵁ, Gⱽ, p′, stage)
    reconstruct_all = isnothing(sf.pressure_gradient)

    # The last stage reads its forcing live, so it stores only its pressure gradient
    reconstruct_all && stage > length(sf.Gᵁ) && return nothing

    Fᵁ, Fⱽ = stage_storage(sf, stage)
    p = reconstruct_all ? nothing : p′
    launch!(architecture(grid), grid, :xy, _store_stage_slow_forcing!, Fᵁ, Fⱽ, grid, Gᵁ, Gⱽ, p)
    fill_halo_regions!((Fᵁ, Fⱽ))

    return nothing
end
