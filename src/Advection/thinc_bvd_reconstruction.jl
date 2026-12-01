#####
##### WENO-THINC-BVD: per cell, WENO or THINC face values, whichever jumps less across the cell's faces
#####

using Oceananigans.Utils: newton_div, BackendOptimizedDivision, launch!, KernelParameters
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: CenterField
using Oceananigans.Grids: topology
using Oceananigans.Operators: V⁻¹ᶜᶜᶜ
using KernelAbstractions: @index, @kernel

struct THINCBVD{N, FT, TD, W, S, E, R, X} <: AbstractUpwindBiasedAdvectionScheme{N, FT, TD}
    weno :: W
    steepnesses :: S             # (Val(n), β, tanh β, 1 / tanh β, 1 / cosh β) of each steepness β = nβ₀
    base_steepness :: FT         # β₀
    edges :: E                   # (left, right) WENO face values of every cell along x, y and z, nothing along a Flat direction
    antidiffusive_fractions :: R # (R⁺, R⁻), the fractions of the antidiffusive fluxes that raise and that lower each cell
    extrema :: X                 # the range of the tracer at the first time step

    function THINCBVD{N, FT, TD}(weno::W, steepnesses::S, base_steepness, edges::E, antidiffusive_fractions::R, extrema::X) where {N, FT, TD, W, S, E, R, X}
        return new{N, FT, TD, W, S, E, R, X}(weno, steepnesses, base_steepness, edges, antidiffusive_fractions, extrema)
    end
end

"""
$(SIGNATURES)

Construct a WENO-THINC-BVD tracer advection scheme (Deng et al., 2018, 2019). A cell lying between its neighbours reconstructs its
two face values with `WENO(FT; order)` and with a THINC tanh step of each of the `steepnesses`, and takes the candidate with the
smallest jump across its faces. The other cells take WENO's face values. Each face flux is the upwind flux plus the largest fraction
of the antidiffusive flux that keeps both cells of the face within the range of the tracer at the first time step (Zalesak, 1979).

Keyword arguments
=================

- `order`: order of the WENO reconstruction. Default: 7.
- `steepnesses`: steepnesses β of the THINC steps; with `()` every cell takes WENO's face values. Default: `(1.6, 2.5)`.
- `boundary_extrapolation`: how stencils continue past the data, as in `WENO`. Default: `MinmodExtrapolation()`.
- `time_discretization`: with `AdaptiveVerticallyImplicitDiscretization()`, the vertical transport beyond its `cfl` is implicit
  and first-order upwind. Default: `ExplicitTimeDiscretization()`.

```jldoctest
julia> using Oceananigans

julia> THINCBVD()
THINCBVD{5, Float64}(order=7, steepnesses=(1.6, 2.5))
```

References
==========
* Deng, X., Inaba, S., Xie, B., Shyue, K.-M., & Xiao, F. (2018). "High fidelity discontinuity-resolving reconstruction for
  compressible multiphase flows with moving interfaces." Journal of Computational Physics, 371, 945-966.
* Deng, X., Shimizu, Y., & Xiao, F. (2019). "A fifth-order shock capturing scheme with two-stage boundary variation
  diminishing algorithm." Journal of Computational Physics, 386, 323-349.
* Zalesak, S. T. (1979). "Fully multidimensional flux-corrected transport algorithms for fluids." Journal of Computational
  Physics, 31(3), 335-362.
"""
function THINCBVD(FT::DataType=Oceananigans.defaults.FloatType; 
                  order=7, 
                  steepnesses=(1.6, 2.5),
                  boundary_extrapolation=MinmodExtrapolation(),
                  time_discretization=ExplicitTimeDiscretization())

    weno = WENO(FT; order, boundary_extrapolation, time_discretization)
    N  = required_halo_size_x(weno) + 1
    β₀ = reduce(gcd, map(rationalize, steepnesses); init=0//1)
    thinc = map(steepnesses) do steepness
        n = Int(rationalize(steepness) // β₀)
        β = convert(FT, n * β₀)
        return Val(n), β, tanh(β), 1 / tanh(β), 1 / cosh(β)
    end
    return THINCBVD{N, FT, typeof(weno.time_discretization)}(weno, thinc, convert(FT, β₀), nothing, nothing, nothing)
end

Adapt.adapt_structure(to, s::THINCBVD{N, FT, TD}) where {N, FT, TD} = THINCBVD{N, FT, TD}(Adapt.adapt(to, s.weno), s.steepnesses, s.base_steepness,
                                                                                          Adapt.adapt(to, s.edges), Adapt.adapt(to, s.antidiffusive_fractions), nothing)

@inline TimeSteppers.time_discretization(s::THINCBVD) = TimeSteppers.time_discretization(s.weno)

Base.summary(s::THINCBVD{N, FT}) where {N, FT} = string("THINCBVD{$N, $FT}(order=", weno_order(s.weno), ", steepnesses=", map(t -> t[2], s.steepnesses), ")")
Base.show(io::IO, s::THINCBVD) = print(io, summary(s))

# The tanh step of a cell of value c from min(c₋, c₊) to max(c₋, c₊): base, height, direction σ and the cell's place in it, ξ ∈ [-1, 1]
@inline function thinc_step(c₋, c, c₊)
    low = min(c₋, c₊)
    Δ = max(c₋, c₊) - low
    return low, Δ, sign(c₊ - c₋), 2 * newton_div(BackendOptimizedDivision, c - low, Δ) - 1
end

# Eⁿ by repeated squaring, unrolled at compile time
@inline integer_power(E, ::Val{1}) = E
@inline integer_power(E, ::Val{n}) where n = (P = integer_power(E * E, Val(n ÷ 2)); ifelse(isodd(n), P * E, P))

# Face values (left, right) of the step whose cell mean is c, with Eⁿ = exp(σβξ); T = tanh β, T⁻¹ = 1 / tanh β, K⁻¹ = 1 / cosh β
@inline function thinc_face_values((low, Δ, σ, ξ), Eⁿ, (n, β, T, T⁻¹, K⁻¹))
    A = (Eⁿ * K⁻¹ - 1) * T⁻¹
    return low + Δ * (1 + σ * A) / 2, low + Δ * (1 + σ * newton_div(BackendOptimizedDivision, T + A, 1 + A * T)) / 2
end

# Face values (left, right) of c₀ in c = (c₋₂, c₋₁, c₀, c₊₁, c₊₂). THINC replaces WENO in every cell lying between its neighbours:
#
#   cell                         c₋₁       |         c₀          |       c₊₁
#   WENO face values                  ψᴿ₋  |  ψᴸ₀           ψᴿ₀  |  ψᴸ₊
#   THINC face values, each β          r₋  |  l₀             r₀  |  l₊
#   boundary variation                     |r₋ - l₀|  +  |r₀ - l₊|
#
# c₀ takes the face values of the candidate, WENO or THINC of one steepness, with the smallest boundary variation.
@inline function bvd_face_values(c, ψᴿ₋, ψᴸ₀, ψᴿ₀, ψᴸ₊, scheme)
    between(n) = (c[n+1] - c[n]) * (c[n] - c[n-1]) > 0
    steps = (thinc_step(c[1], c[2], c[3]), thinc_step(c[2], c[3], c[4]), thinc_step(c[3], c[4], c[5]))
    # exp(σβξ) = Eⁿ for every steepness β = nβ₀; a Float32 E keeps the face values within ~1e-6 of the jump Δ
    E = map(((low, Δ, σ, ξ),) -> convert(typeof(ξ), @fastmath exp(Float32(σ * scheme.base_steepness * ξ))), steps)

    function thinc_candidate(steepness)
        Eⁿ = map(e -> integer_power(e, first(steepness)), E)
        r₋ = ifelse(between(2), last(thinc_face_values(steps[1], Eⁿ[1], steepness)), ψᴿ₋)
        l₀, r₀ = thinc_face_values(steps[2], Eⁿ[2], steepness)
        l₀ = ifelse(between(3), l₀, ψᴸ₀)
        r₀ = ifelse(between(3), r₀, ψᴿ₀)
        l₊ = ifelse(between(4), first(thinc_face_values(steps[3], Eⁿ[3], steepness)), ψᴸ₊)
        return abs(r₋ - l₀) + abs(r₀ - l₊), l₀, r₀
    end

    weno_candidate = (abs(ψᴿ₋ - ψᴸ₀) + abs(ψᴿ₀ - ψᴸ₊), ψᴸ₀, ψᴿ₀)
    _, l, r = foldl((a, b) -> ifelse(b[1] < a[1], b, a), map(thinc_candidate, scheme.steepnesses); init=weno_candidate)
    return l, r
end

# THINC-BVD's face value from the five cells about the upwind cell m and the WENO face values about m
@inline function biased_interpolate(i, j, k, grid, scheme::THINCBVD, bias, dir::Val{d}, ℓ, c) where d
    ψₛ = stencil_values(i, j, k, grid, scheme.weno, dir, ℓ, c)
    B = length(ψₛ) ÷ 2
    left = bias == LeftBias
    cₘ = ifelse(left, (ψₛ[B-2], ψₛ[B-1], ψₛ[B], ψₛ[B+1], ψₛ[B+2]), (ψₛ[B-1], ψₛ[B], ψₛ[B+1], ψₛ[B+2], ψₛ[B+3]))
    ψᴸ, ψᴿ = scheme.edges[d]
    m = ifelse(left, shifted_indices(i, j, k, dir, -1), (i, j, k))
    l, r = @inbounds bvd_face_values(cₘ, ψᴿ[shifted_indices(m..., dir, -1)...], ψᴸ[m...], ψᴿ[m...], ψᴸ[shifted_indices(m..., dir, 1)...], scheme)
    return ifelse(left, r, l)
end

# Face i gives the right face value of the cell behind it and the left face value of the cell ahead of it
@kernel function _compute_weno_edges!(edges, grid, weno, c, dir)
    i, j, k = @index(Global, NTuple)
    ψᴸ, ψᴿ = edges
    ℓ = (Center(), Center(), Center())
    @inbounds ψᴸ[i, j, k] = biased_interpolate(i, j, k, grid, weno, RightBias, dir, ℓ, c)
    @inbounds ψᴿ[shifted_indices(i, j, k, dir, -1)...] = biased_interpolate(i, j, k, grid, weno, LeftBias, dir, ℓ, c)
end

"""
$(TYPEDSIGNATURES)

Fill the WENO face values of the cells of `c` and the antidiffusive fractions that a materialized THINC-BVD `scheme` reads, from `c`
and the velocities and next stage time step of `model`. The first update with a finite time step sets the range of `c`.
"""
function update_tracer_advection!(scheme::THINCBVD, model, c)
    grid, weno = model.grid, scheme.weno
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    ψˣ, ψʸ, ψᶻ = scheme.edges

    # Faces 0 to N + 2 give the face values that the fluxes through faces 1 to N + 1 read
    isnothing(ψˣ) || launch!(arch, grid, KernelParameters(0:Nx+2, 1:Ny, 1:Nz), _compute_weno_edges!, ψˣ, grid, weno, c, Val(1))
    isnothing(ψʸ) || launch!(arch, grid, KernelParameters(1:Nx, 0:Ny+2, 1:Nz), _compute_weno_edges!, ψʸ, grid, weno, c, Val(2))
    isnothing(ψᶻ) || launch!(arch, grid, KernelParameters(1:Nx, 1:Ny, 0:Nz+2), _compute_weno_edges!, ψᶻ, grid, weno, c, Val(3))

    Δτ = adaptive_advection_timestep(model.timestepper, model.clock)
    isfinite(Δτ) || return nothing

    if first(scheme.extrema[]) > last(scheme.extrema[])
        scheme.extrema[] = (minimum(c), maximum(c))
    end

    R⁺, R⁻ = scheme.antidiffusive_fractions
    launch!(arch, grid, :xyz, _compute_antidiffusive_fractions!, R⁺, R⁻, grid, scheme, model.velocities, c, convert(eltype(grid), Δτ), scheme.extrema[])
    fill_halo_regions!((R⁺, R⁻))
    return nothing
end

#####
##### Flux limiter (Zalesak, 1979): a face carries the upwind flux q cᵘ plus θ A, the fraction θ of the antidiffusive flux A that
##### keeps the stage update of both cells of the face within their bounds
#####

@inline positive_part(x) = ifelse(signbit(x), zero(x), x)

# Explicit volume transport through the face at (i, j, k)
@inline transport(i, j, k, grid, scheme, u, ::Val{1}) = Ax_qᶠᶜᶜ(i, j, k, grid, u)
@inline transport(i, j, k, grid, scheme, v, ::Val{2}) = Ay_qᶜᶠᶜ(i, j, k, grid, v)
@inline transport(i, j, k, grid, scheme, w, ::Val{3}) = Az_qᶜᶜᶠ(i, j, k, grid, w) * explicit_velocity_scaleᶜᶜᶠ(i, j, k, grid, scheme, TimeSteppers.time_discretization(scheme), w)

# Explicit transport q, upwind value cᵘ and antidiffusive flux A = q (ψ - cᵘ) through the face at (i, j, k)
@inline function flux_parts(i, j, k, grid, scheme, u, c, dir)
    ũ  = @inbounds u[i, j, k]
    q  = transport(i, j, k, grid, scheme, u, dir)
    ψ  = biased_interpolate(i, j, k, grid, scheme, bias(ũ), dir, (Center(), Center(), Center()), c)
    cᵘ = @inbounds ifelse(ũ > 0, c[shifted_indices(i, j, k, dir, -1)...], c[i, j, k])
    return q, cᵘ, q * (ψ - cᵘ)
end

@inline flux_parts(i, j, k, grid::XFlatGrid, scheme, u, c, ::Val{1}) = (zero(grid), zero(grid), zero(grid))
@inline flux_parts(i, j, k, grid::YFlatGrid, scheme, v, c, ::Val{2}) = (zero(grid), zero(grid), zero(grid))
@inline flux_parts(i, j, k, grid::ZFlatGrid, scheme, w, c, ::Val{3}) = (zero(grid), zero(grid), zero(grid))

@inline function limited_flux(i, j, k, grid, scheme, u, c, dir)
    q, cᵘ, A = flux_parts(i, j, k, grid, scheme, u, c, dir)
    R⁺, R⁻ = scheme.antidiffusive_fractions
    i⁻, j⁻, k⁻ = shifted_indices(i, j, k, dir, -1)
    θ = @inbounds ifelse(A > 0, min(R⁺[i, j, k], R⁻[i⁻, j⁻, k⁻]), min(R⁺[i⁻, j⁻, k⁻], R⁻[i, j, k]))
    return q * cᵘ + θ * A
end

@inline _advective_tracer_flux_x(i, j, k, grid, scheme::THINCBVD, u, c) = limited_flux(i, j, k, grid, scheme, u, c, Val(1))
@inline _advective_tracer_flux_y(i, j, k, grid, scheme::THINCBVD, v, c) = limited_flux(i, j, k, grid, scheme, v, c, Val(2))
@inline _advective_tracer_flux_z(i, j, k, grid, scheme::THINCBVD, w, c) = limited_flux(i, j, k, grid, scheme, w, c, Val(3))

# R± = min(1, Q± / P±): P± is the stage change that the antidiffusive fluxes into or out of a cell would make, Q± the room between the
# upwind update cᵗᵈ and the bounds, the range (m, M) widened by the cell and the values that flow into it. Vᵗᵈ is the cell volume, in
# units of V, after the explicit transport, which differs from 1 by the implicit vertical transport
@kernel function _compute_antidiffusive_fractions!(R⁺, R⁻, grid, scheme, U, c, Δτ, (m, M))
    i, j, k = @index(Global, NTuple)
    c₀ = @inbounds c[i, j, k]

    qʷ, cʷ, Aʷ = flux_parts(i,     j,     k,     grid, scheme, U.u, c, Val(1))
    qᵉ, cᵉ, Aᵉ = flux_parts(i + 1, j,     k,     grid, scheme, U.u, c, Val(1))
    qˢ, cˢ, Aˢ = flux_parts(i,     j,     k,     grid, scheme, U.v, c, Val(2))
    qⁿ, cⁿ, Aⁿ = flux_parts(i,     j + 1, k,     grid, scheme, U.v, c, Val(2))
    qᵇ, cᵇ, Aᵇ = flux_parts(i,     j,     k,     grid, scheme, U.w, c, Val(3))
    qᵗ, cᵗ, Aᵗ = flux_parts(i,     j,     k + 1, grid, scheme, U.w, c, Val(3))

    κ   = Δτ * V⁻¹ᶜᶜᶜ(i, j, k, grid)
    Vᵗᵈ = 1 + κ * (qʷ - qᵉ + qˢ - qⁿ + qᵇ - qᵗ)
    cᵗᵈ = (c₀ + κ * (qʷ * cʷ - qᵉ * cᵉ + qˢ * cˢ - qⁿ * cⁿ + qᵇ * cᵇ - qᵗ * cᵗ)) / Vᵗᵈ
    P⁺  = κ * (positive_part(Aʷ) + positive_part(-Aᵉ) + positive_part(Aˢ) + positive_part(-Aⁿ) + positive_part(Aᵇ) + positive_part(-Aᵗ))
    P⁻  = κ * (positive_part(-Aʷ) + positive_part(Aᵉ) + positive_part(-Aˢ) + positive_part(Aⁿ) + positive_part(-Aᵇ) + positive_part(Aᵗ))

    inflows = (ifelse(qʷ > 0, cʷ, c₀), ifelse(qᵉ < 0, cᵉ, c₀), ifelse(qˢ > 0, cˢ, c₀), ifelse(qⁿ < 0, cⁿ, c₀), ifelse(qᵇ > 0, cᵇ, c₀), ifelse(qᵗ < 0, cᵗ, c₀))
    Q⁺ = Vᵗᵈ * positive_part(max(M, c₀, inflows...) - cᵗᵈ)
    Q⁻ = Vᵗᵈ * positive_part(cᵗᵈ - min(m, c₀, inflows...))

    @inbounds R⁺[i, j, k] = ifelse(P⁺ ≤ Q⁺, one(c₀), Q⁺ / P⁺)
    @inbounds R⁻[i, j, k] = ifelse(P⁻ ≤ Q⁻, one(c₀), Q⁻ / P⁻)
end
