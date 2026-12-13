using Oceananigans.BoundaryConditions: fill_bottom_and_top_halo!
using Oceananigans.Fields: CenterField
using Oceananigans.Grids: AbstractGrid
using Oceananigans.Utils: launch!
using KernelAbstractions: @index, @kernel

"""
    BoundsPreservation(minimum_value, maximum_value, maximum_courant_number, limiter)

The interval a tracer is restricted to, the Courant number ``ω̂₁`` up to which the bound holds, and the field
`limiter` holding the cell-wise rescaling factor ``θ``. `limiter` is `nothing` until the scheme is materialized
on a grid.
"""
struct BoundsPreservation{FT, L}
    minimum_value :: FT
    maximum_value :: FT
    maximum_courant_number :: FT
    limiter :: L
end

Base.show(io::IO, bounds::BoundsPreservation) = print(io, "(", bounds.minimum_value, ", ", bounds.maximum_value, ")")

Adapt.adapt_structure(to, bounds::BoundsPreservation) =
    BoundsPreservation(Adapt.adapt(to, bounds.minimum_value),
                       Adapt.adapt(to, bounds.maximum_value),
                       Adapt.adapt(to, bounds.maximum_courant_number),
                       Adapt.adapt(to, bounds.limiter))

Architectures.on_architecture(to, bounds::BoundsPreservation) =
    BoundsPreservation(on_architecture(to, bounds.minimum_value),
                       on_architecture(to, bounds.maximum_value),
                       on_architecture(to, bounds.maximum_courant_number),
                       on_architecture(to, bounds.limiter))

const _ε₂ = 1e-20

# Note: this can probably be generalized to include UpwindBiased
const BoundsPreservingWENO = WENO{<:Any, <:Any, <:Any, <:Any, <:BoundsPreservation}

# The limiter is also computed in the first horizontal halo layer, whose reconstructions reach one cell further
@inline Grids.required_halo_size_x(::WENO{N, <:Any, <:Any, <:Any, <:BoundsPreservation}) where N = N + 1
@inline Grids.required_halo_size_y(::WENO{N, <:Any, <:Any, <:Any, <:BoundsPreservation}) where N = N + 1

#####
##### Cell-wise rescaling factor, from cᵢ = ω̂₁ c⁻ + ω̂₁ c⁺ + (1 - 2ω̂₁) p̃ in each direction
#####

@inline function reconstruction_extrema_x(i, j, k, grid, scheme, c, m, M, ω̂₁)
    c⁻ = biased_interpolate_xᶠᶜᶜ(i,   j, k, grid, scheme, RightBias, c)
    c⁺ = biased_interpolate_xᶠᶜᶜ(i+1, j, k, grid, scheme, LeftBias,  c)
    cᵢ = @inbounds c[i, j, k]
    p̃  = (cᵢ - ω̂₁ * (c⁻ + c⁺)) / (1 - 2ω̂₁)

    return min(m, p̃, c⁻, c⁺), max(M, p̃, c⁻, c⁺)
end

@inline function reconstruction_extrema_y(i, j, k, grid, scheme, c, m, M, ω̂₁)
    c⁻ = biased_interpolate_yᶜᶠᶜ(i, j,   k, grid, scheme, RightBias, c)
    c⁺ = biased_interpolate_yᶜᶠᶜ(i, j+1, k, grid, scheme, LeftBias,  c)
    cᵢ = @inbounds c[i, j, k]
    p̃  = (cᵢ - ω̂₁ * (c⁻ + c⁺)) / (1 - 2ω̂₁)

    return min(m, p̃, c⁻, c⁺), max(M, p̃, c⁻, c⁺)
end

@inline function reconstruction_extrema_z(i, j, k, grid, scheme, c, m, M, ω̂₁)
    c⁻ = biased_interpolate_zᶜᶜᶠ(i, j, k,   grid, scheme, RightBias, c)
    c⁺ = biased_interpolate_zᶜᶜᶠ(i, j, k+1, grid, scheme, LeftBias,  c)
    cᵢ = @inbounds c[i, j, k]
    p̃  = (cᵢ - ω̂₁ * (c⁻ + c⁺)) / (1 - 2ω̂₁)

    return min(m, p̃, c⁻, c⁺), max(M, p̃, c⁻, c⁺)
end

# Support for Flat directions
@inline reconstruction_extrema_x(i, j, k, ::AbstractGrid{FT, Flat, TY, TZ}, scheme, c, m, M, ω̂₁) where {FT, TY, TZ} = (m, M)
@inline reconstruction_extrema_y(i, j, k, ::AbstractGrid{FT, TX, Flat, TZ}, scheme, c, m, M, ω̂₁) where {FT, TX, TZ} = (m, M)
@inline reconstruction_extrema_z(i, j, k, ::AbstractGrid{FT, TX, TY, Flat}, scheme, c, m, M, ω̂₁) where {FT, TX, TY} = (m, M)

@inline function bounds_preserving_limiter(i, j, k, grid, scheme::BoundsPreservingWENO, c)
    FT = eltype(c)
    ε₂ = convert(FT, _ε₂)

    cᵐⁱⁿ = scheme.bounds.minimum_value
    cᵐᵃˣ = scheme.bounds.maximum_value
    ω̂₁ = scheme.bounds.maximum_courant_number

    cᵢ = @inbounds c[i, j, k]

    m, M = cᵢ, cᵢ
    m, M = reconstruction_extrema_x(i, j, k, grid, scheme, c, m, M, ω̂₁)
    m, M = reconstruction_extrema_y(i, j, k, grid, scheme, c, m, M, ω̂₁)
    m, M = reconstruction_extrema_z(i, j, k, grid, scheme, c, m, M, ω̂₁)

    θᵐᵃˣ = abs((cᵐᵃˣ - cᵢ) / (M - cᵢ + ε₂))
    θᵐⁱⁿ = abs((cᵐⁱⁿ - cᵢ) / (m - cᵢ - ε₂))

    return min(θᵐᵃˣ, θᵐⁱⁿ, one(FT))
end

@kernel function _compute_bounds_preserving_limiter!(θ, grid, scheme, c)
    i, j, k = @index(Global, NTuple)
    @inbounds θ[i, j, k] = bounds_preserving_limiter(i, j, k, grid, scheme, c)
end

update_bounds_preserving_limiter!(scheme, grid, c) = nothing

update_bounds_preserving_limiter!(scheme::FluxFormAdvection, grid, c) = foreach(s -> update_bounds_preserving_limiter!(s, grid, c), (scheme.x, scheme.y, scheme.z))

"""
$(TYPEDSIGNATURES)

Fill the rescaling factor ``θ`` carried by a bounds-preserving `scheme` from the tracer `c`.
``θ`` is computed in the first horizontal halo layer too, from the halos of `c`, so that
only its bottom and top halos are filled afterwards and no halo is communicated.
"""
function update_bounds_preserving_limiter!(scheme::BoundsPreservingWENO, grid, c)
    isnothing(c) && return nothing # the `momentum` entry has no tracer to limit
    θ = scheme.bounds.limiter
    parameters = horizontally_extended_interior_kernel_parameters(grid)
    launch!(architecture(grid), grid, parameters, _compute_bounds_preserving_limiter!, θ, grid, scheme, c)
    fill_bottom_and_top_halo!(θ.data, θ.boundary_conditions, θ.indices, (Center(), Center(), Center()), grid)
    return nothing
end

@inline function rescaled_reconstruction(ĉ, i, j, k, grid, θ, c)
    cᵢ = @inbounds c[i, j, k]
    θᵢ = @inbounds θ[i, j, k]
    return θᵢ * (ĉ - cᵢ) + cᵢ
end

#####
##### Face fluxes
#####

@inline function advective_tracer_flux_x(i, j, k, grid, scheme::BoundsPreservingWENO, ::ETD, U, c)
    θ = scheme.bounds.limiter

    cᴸ = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme, LeftBias,  c)
    cᴿ = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme, RightBias, c)

    cᴸ = rescaled_reconstruction(cᴸ, i-1, j, k, grid, θ, c)
    cᴿ = rescaled_reconstruction(cᴿ, i,   j, k, grid, θ, c)

    ũ = @inbounds U[i, j, k]

    return Axᶠᶜᶜ(i, j, k, grid) * upwind_biased_product(ũ, cᴸ, cᴿ)
end

@inline function advective_tracer_flux_y(i, j, k, grid, scheme::BoundsPreservingWENO, ::ETD, V, c)
    θ = scheme.bounds.limiter

    cᴸ = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme, LeftBias,  c)
    cᴿ = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme, RightBias, c)

    cᴸ = rescaled_reconstruction(cᴸ, i, j-1, k, grid, θ, c)
    cᴿ = rescaled_reconstruction(cᴿ, i, j,   k, grid, θ, c)

    ṽ = @inbounds V[i, j, k]

    return Ayᶜᶠᶜ(i, j, k, grid) * upwind_biased_product(ṽ, cᴸ, cᴿ)
end

@inline function advective_tracer_flux_z(i, j, k, grid, scheme::BoundsPreservingWENO, ::ETD, W, c)
    θ = scheme.bounds.limiter

    cᴸ = biased_interpolate_zᶜᶜᶠ(i, j, k, grid, scheme, LeftBias,  c)
    cᴿ = biased_interpolate_zᶜᶜᶠ(i, j, k, grid, scheme, RightBias, c)

    cᴸ = rescaled_reconstruction(cᴸ, i, j, k-1, grid, θ, c)
    cᴿ = rescaled_reconstruction(cᴿ, i, j, k,   grid, θ, c)

    w̃ = @inbounds W[i, j, k]

    return Azᶜᶜᶠ(i, j, k, grid) * upwind_biased_product(w̃, cᴸ, cᴿ)
end

# Support for Flat directions
@inline advective_tracer_flux_x(i, j, k, grid::XFG, ::BoundsPreservingWENO, ::ETD, U, c) = zero(grid)
@inline advective_tracer_flux_y(i, j, k, grid::YFG, ::BoundsPreservingWENO, ::ETD, V, c) = zero(grid)
@inline advective_tracer_flux_z(i, j, k, grid::ZFG, ::BoundsPreservingWENO, ::ETD, W, c) = zero(grid)
