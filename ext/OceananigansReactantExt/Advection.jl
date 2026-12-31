module Advection

using Oceananigans: Oceananigans
using Oceananigans.Advection: LinearExtrapolation, MinmodExtrapolation, has_data, limited_slope, shifted_indices
using Oceananigans.Architectures: ReactantState
using Oceananigans.DistributedComputations: Distributed
using Oceananigans.Grids: AbstractUnderlyingGrid, Face, left_domain_halo, right_domain_halo, topology
using Oceananigans.Utils: getvalue

# `extrapolation` with the slope read at the index of the wall, which Reactant raises to an operation on a slice of the domain
struct WallExtrapolation{E}
    extrapolation :: E
end

Base.summary(e::WallExtrapolation) = summary(e.extrapolation)

Oceananigans.Architectures.on_architecture(::Union{ReactantState, Distributed{<:ReactantState}},
                                           extrapolation::Union{MinmodExtrapolation, LinearExtrapolation}) = WallExtrapolation(extrapolation)

@inline Oceananigans.Advection.limited_slope(e::WallExtrapolation, a, b) = limited_slope(e.extrapolation, a, b)

# The slope at the last node with data, (i, j, k), with the domain on the side of o = ±1
@inline function wall_slope(extrapolation, i, j, k, grid, dir, ℓ, o, ψ, args...)
    ψ₁ = getvalue(ψ, i, j, k, grid, args...)
    ψ₂ = getvalue(ψ, shifted_indices(i, j, k, dir,  o)..., grid, args...)
    ψ₃ = getvalue(ψ, shifted_indices(i, j, k, dir, 2o)..., grid, args...)
    δ = ψ₁ - ψ₂
    return limited_slope(extrapolation, δ, ifelse(has_data(i, j, k, grid, dir, ℓ, 2o), ψ₂ - ψ₃, δ))
end

@inline function Oceananigans.Advection.extrapolated_value(e::WallExtrapolation, E, d, s, i, j, k, grid::AbstractUnderlyingGrid, dir::Val{D}, ℓ, ψ, args...) where D
    TD = topology(grid, D)
    n  = (i, j, k)[D]
    n⁻ = 1 - left_domain_halo(TD)
    n⁺ = size(grid, D) + right_domain_halo(TD) + (ℓ[D] isa Face)
    s⁻ = wall_slope(e.extrapolation, Base.setindex((i, j, k), n⁻, D)..., grid, dir, ℓ, +1, ψ, args...)
    s⁺ = wall_slope(e.extrapolation, Base.setindex((i, j, k), n⁺, D)..., grid, dir, ℓ, -1, ψ, args...)
    return ifelse(n < n⁻, E + d * s⁻, ifelse(n > n⁺, E + d * s⁺, E))
end

end # module
