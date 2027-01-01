using Oceananigans.Grids: inactive_node

#####
##### Stencils of 2B nodes along one direction, with values extrapolated beyond the data
#####

# The indices o nodes from (i, j, k) along `dir`
@inline shifted_indices(i, j, k, ::Val{1}, o) = (i + o, j, k)
@inline shifted_indices(i, j, k, ::Val{2}, o) = (i, j + o, k)
@inline shifted_indices(i, j, k, ::Val{3}, o) = (i, j, k + o)

# The node o places from (i, j, k) along `dir` has data when its cell is active, or at a Face location the cell towards (i, j, k)
@inline function has_data(i, j, k, grid, dir::Val{d}, ℓ, o) where d
    c = o - ((ℓ[d] isa Face) & (o ≥ 0))
    return !inactive_node(shifted_indices(i, j, k, dir, c)..., grid, Base.setindex(ℓ, Center(), d)...)
end

# Every node along a Periodic direction has data when the grid is not immersed
@inline has_data(i, j, k, grid::AbstractUnderlyingGrid{<:Any, Periodic, <:Any, <:Any}, ::Val{1}, ℓ, o) = true
@inline has_data(i, j, k, grid::AbstractUnderlyingGrid{<:Any, <:Any, Periodic, <:Any}, ::Val{2}, ℓ, o) = true
@inline has_data(i, j, k, grid::AbstractUnderlyingGrid{<:Any, <:Any, <:Any, Periodic}, ::Val{3}, ℓ, o) = true

"""
    MinmodExtrapolation()

Extrapolate beyond the boundary with the minmod of the last two differences of the data.
"""
struct MinmodExtrapolation end

"""
    LinearExtrapolation()

Extrapolate beyond the boundary with its last difference.
"""
struct LinearExtrapolation end

"""
    ContinuedExtrapolation()

Extrapolate beyond the boundary with the last value of the data.
"""
struct ContinuedExtrapolation end

"""
    BottomExtrapolation()

Extrapolate below an immersed bottom with the value of the bottom cell of the node's own column, and elsewhere with the last value of the data.
"""
struct BottomExtrapolation end

"""
    WholeStencils()

No extrapolation: every node of every stencil has data. For a kernel that is launched only over
indices whose stencils lie in the data, which then carries no code for boundaries.
"""
struct WholeStencils end

Base.summary(::MinmodExtrapolation)    = "MinmodExtrapolation()"
Base.summary(::LinearExtrapolation)    = "LinearExtrapolation()"
Base.summary(::ContinuedExtrapolation) = "ContinuedExtrapolation()"
Base.summary(::BottomExtrapolation)    = "BottomExtrapolation()"
Base.summary(::WholeStencils)          = "WholeStencils()"

@inline limited_slope(::MinmodExtrapolation,    a, b) = ifelse(a * b > 0, ifelse(abs(a) < abs(b), a, b), zero(a))
@inline limited_slope(::LinearExtrapolation,    a, b) = a
@inline limited_slope(::ContinuedExtrapolation, a, b) = zero(a)
@inline limited_slope(::BottomExtrapolation,    a, b) = zero(a)

@inline extrapolated_value(boundary_extrapolation,                               E, d, s, i, j, k, grid, ℓ, ψ, args...) = E + d * s
@inline extrapolated_value(::Union{ContinuedExtrapolation, BottomExtrapolation}, E, d, s, i, j, k, grid, ℓ, ψ, args...) = E

@inline function extrapolated_value(::BottomExtrapolation, E, d, s, i, j, k, grid::AGFBIBG, ::Tuple{Center, Center, Center}, ψ, args...)
    kᵇ = bottom_cell(i, j, grid.underlying_grid, grid.immersed_boundary)
    Nz = size(grid, 3)
    ψᵇ = getvalue(ψ, i, j, min(kᵇ, Nz), grid, args...)
    return ifelse((d > 0) & (k < kᵇ) & (kᵇ ≤ Nz), ψᵇ, E)
end

@inline continued_values(ψₛ, active, no_data, χ, ψ₀, m, ψ₁, ψ₂, ::Tuple{}) = (ψ₀,), m, ψ₁, ψ₂

@inline function continued_values(ψₛ, active, no_data, χ, ψ₀, m, ψ₁, ψ₂, nodes)
    n = first(nodes)
    χ &= active[n]
    ψ₁, ψ₂ = ifelse(χ, (ψₛ[n + 1], ψₛ[n + 2]), (ψ₁, ψ₂))
    ψc, m, ψ₁, ψ₂ = continued_values(ψₛ, active, no_data, χ, ifelse(χ | no_data, ψₛ[n], ψ₀), m + χ, ψ₁, ψ₂, Base.tail(nodes))
    return (ψ₀, ψc...), m, ψ₁, ψ₂
end

@inline function half_stencil(extrapolation, ψₛ, active, ::Val{B}) where B
    two_sided, no_data = active[B] & active[B + 1], !(active[B] | active[B + 1])
    ψ₀ = ifelse(active[B] | no_data, ψₛ[B], ψₛ[B + 1])
    ψc, m, ψ₁, ψ₂ = continued_values(ψₛ, active, no_data, two_sided, ψ₀, Int32(0), ψₛ[B + 1], ψₛ[B + 2], ntuple(@inline(n -> B - n), Val(B - 1)))
    δ = last(ψc) - ψ₁
    s = limited_slope(extrapolation, δ, ifelse(active[B - 1] | active[B + 2], ψ₁ - ψ₂, δ))
    nᵈ = ifelse(two_sided, Int32(B) - m, Int32(1))
    return reverse(ψc), ntuple(@inline(n -> max(nᵈ - Int32(n), Int32(0))), Val(B)), s
end

@inline every_node_has_data(i, j, k, grid::AbstractUnderlyingGrid, ::AbstractAdvectionScheme{B}, dir, ℓ) where B = has_data(i, j, k, grid, dir, ℓ, -B) & has_data(i, j, k, grid, dir, ℓ, B - 1)
@inline every_node_has_data(i, j, k, grid, scheme, dir, ℓ) = false

# The values at the 2B nodes along `dir`, node B + 1 at (i, j, k), about the location x between nodes B and B + 1 where the flux is
# reconstructed. Each half of the stencil comes from `half_stencil`, walking outwards from x (the right half on the reversed stencil).
# For B = 3, with data on nodes 3, 4 and 5 only:
#
#   n                              1          2          3          x  4          5          6
#   ψₛ       getvalue              a          b          c          |  d          e          f
#   active   has_data              0          0          1          |  1          1          0
#   ψc       continued_values      c          c          c          |  d          e          e
#   d        nodes past the data   2          1          0          |  0          0          1
#   s        limited_slope         s⁻ = limited_slope(c - d, d - e) |  s⁺ = limited_slope(e - d, d - c)
#   extrapolated_value             c + 2s⁻    c + s⁻     c          |  d          e          e + s⁺
#
# With data on one side of x only, every node takes the value of the node next to x with data (d = 0): active = 0 0 1 | 0 0 0 gives
# c c c | c c c. With no data next to x the values are ψₛ.
@inline function stencil_values(i, j, k, grid, scheme::AbstractAdvectionScheme{B}, dir, ℓ, ψ, args...) where B
    ψₛ = ntuple(@inline(n -> getvalue(ψ, shifted_indices(i, j, k, dir, n - B - 1)..., grid, args...)), Val(2B))

    # Bypass the case in which the data is already available
    if scheme.boundary_extrapolation isa WholeStencils || every_node_has_data(i, j, k, grid, scheme, dir, ℓ)
        return ψₛ
    end
    active = ntuple(@inline(n -> has_data(i, j, k, grid, dir, ℓ, n - B - 1)), Val(2B))

    extrapolation = scheme.boundary_extrapolation
    ψc⁻, d⁻, s⁻ = half_stencil(extrapolation, ψₛ,          active,          Val(B))
    ψc⁺, d⁺, s⁺ = half_stencil(extrapolation, reverse(ψₛ), reverse(active), Val(B))
    ψc,  d = (ψc⁻..., reverse(ψc⁺)...), (d⁻..., reverse(d⁺)...)

    return ntuple(Val(2B)) do n
        @inline
        s = ifelse(n ≤ B, s⁻, s⁺)
        extrapolated_value(extrapolation, ψc[n], d[n], s, shifted_indices(i, j, k, dir, n - B - 1)..., grid, ℓ, ψ, args...)
    end
end

@inline stencil_values(i, j, k, grid, ::AbstractAdvectionScheme{1}, dir, ℓ, ψ, args...) = (getvalue(ψ, shifted_indices(i, j, k, dir, -1)..., grid, args...), getvalue(ψ, i, j, k, grid, args...))

@generated function linear_reconstruction(ψₛ::NTuple{M}, ::Type{FT}, ::Val{shift}) where {M, FT, shift}
    reconstruction = calc_reconstruction_stencil(FT, M ÷ 2, shift, :stencil)
    return quote
        $(Expr(:meta, :inline))
        @inbounds @muladd $reconstruction
    end
end

#####
##### Interpolations named by the location they reconstruct at
#####

const XFG = Union{<:XFlatGrid, <:ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:XFlatGrid}}
const YFG = Union{<:YFlatGrid, <:ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:YFlatGrid}}
const ZFG = Union{<:ZFlatGrid, <:ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:ZFlatGrid}}

for (d, ξ, FlatGrid) in zip(1:3, (:x, :y, :z), (:XFG, :YFG, :ZFG))
    for ℓ in Iterators.product((Center(), Face()), (Center(), Face()), (Center(), Face()))
        target       = Base.setindex(ℓ, ℓ[d] isa Center ? Face() : Center(), d)
        superscripts = map(L -> L isa Center ? :ᶜ : :ᶠ, target)
        biased       = Symbol(:biased_interpolate_,    ξ, superscripts...)
        symmetric    = Symbol(:symmetric_interpolate_, ξ, superscripts...)
        shift        = ℓ[d] isa Face ? 1 : 0
        indices      = Base.setindex((:i, :j, :k), :($((:i, :j, :k)[d]) + $shift), d)

        @eval begin
            @inline $biased(i, j, k, grid, scheme, bias, ψ, args...) =    biased_interpolate($(indices...), grid, scheme, bias, $(Val(d)), $ℓ, ψ, args...)
            @inline $symmetric(i, j, k, grid, scheme, ψ, args...)    = symmetric_interpolate($(indices...), grid, scheme,       $(Val(d)), $ℓ, ψ, args...)

            # A Flat direction has a single node
            @inline $biased(i, j, k, grid::$FlatGrid, scheme, bias, ψ, args...) = getvalue(ψ, i, j, k, grid, args...)
            @inline $symmetric(i, j, k, grid::$FlatGrid, scheme, ψ, args...)    = getvalue(ψ, i, j, k, grid, args...)
        end
    end
end
