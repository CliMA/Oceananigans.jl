#####
##### WENO-THINC-BVD: per cell, WENO or THINC face values, whichever jumps less across the cell's faces
#####

using Oceananigans.Utils: newton_div, BackendOptimizedDivision, launch!, KernelParameters
using Oceananigans.Fields: CenterField
using Oceananigans.Grids: topology
using Oceananigans.ImmersedBoundaries: ImmersedTopIBG
using Oceananigans.Operators: V⁻¹ᶜᶜᶜ
using KernelAbstractions: @index, @kernel

struct THINCBVD{FT, TD, W, EX, S, E, R, X} <: AbstractUpwindBiasedAdvectionScheme{3, FT, TD}
    weno :: W
    boundary_extrapolation :: EX # how the six-node stencils of the THINC steps continue past the data
    steepnesses :: S             # (Val(n), β, tanh β, 1 / tanh β, 1 / cosh β) of each steepness β = nβ₀
    base_steepness :: FT         # β₀
    edges :: E                   # (left, right) WENO face values of every cell along x, y and z, nothing along a Flat direction
    antidiffusive_fractions :: R # (R⁺, R⁻), the fractions of the antidiffusive fluxes that raise and that lower each cell
    extrema :: X                 # the range of the tracer at the first time step

    function THINCBVD{FT, TD}(weno::W, boundary_extrapolation::EX, steepnesses::S, base_steepness, edges::E, antidiffusive_fractions::R, extrema::X) where {FT, TD, W, EX, S, E, R, X}
        return new{FT, TD, W, EX, S, E, R, X}(weno, boundary_extrapolation, steepnesses, base_steepness, edges, antidiffusive_fractions, extrema)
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
THINCBVD{Float64}(order=7, steepnesses=(1.6, 2.5))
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
    β₀ = reduce(gcd, map(rationalize, steepnesses); init=0//1)
    thinc = map(steepnesses) do steepness
        n = Int(rationalize(steepness) // β₀)
        β = convert(FT, n * β₀)
        return Val(n), β, tanh(β), 1 / tanh(β), 1 / cosh(β)
    end
    return THINCBVD{FT, typeof(weno.time_discretization)}(weno, boundary_extrapolation, thinc, convert(FT, β₀), nothing, nothing, nothing)
end

Adapt.adapt_structure(to, s::THINCBVD{FT, TD}) where {FT, TD} = THINCBVD{FT, TD}(Adapt.adapt(to, s.weno), s.boundary_extrapolation, s.steepnesses, s.base_steepness,
                                                                                 Adapt.adapt(to, s.edges), Adapt.adapt(to, s.antidiffusive_fractions), nothing)

function materialize_advection(s::THINCBVD{FT, TD}, grid) where {FT, TD}
    edges = map(d -> topology(grid, d) === Flat ? nothing : (CenterField(grid), CenterField(grid)), (1, 2, 3))
    R⁺, R⁻ = CenterField(grid), CenterField(grid)
    fill!(R⁺, 1)
    fill!(R⁻, 1)
    empty_range = Ref((convert(FT, Inf), convert(FT, -Inf)))
    return THINCBVD{FT, TD}(materialize_advection(s.weno, grid), s.boundary_extrapolation, s.steepnesses, s.base_steepness, edges, (R⁺, R⁻), empty_range)
end

# R± in the first halo cell reads the WENO face values two faces beyond the domain
@inline Grids.required_halo_size_x(s::THINCBVD) = required_halo_size_x(s.weno) + 2
@inline Grids.required_halo_size_y(s::THINCBVD) = required_halo_size_y(s.weno) + 2
@inline Grids.required_halo_size_z(s::THINCBVD) = required_halo_size_z(s.weno) + 2

@inline TimeSteppers.time_discretization(s::THINCBVD) = TimeSteppers.time_discretization(s.weno)

Base.summary(s::THINCBVD{FT}) where FT = string("THINCBVD{$FT}(order=", weno_order(s.weno), ", steepnesses=", map(t -> t[2], s.steepnesses), ")")
Base.show(io::IO, s::THINCBVD) = print(io, summary(s))

# The tanh step of a cell of value c from min(c₋, c₊) to max(c₋, c₊): base, height, direction σ, E = exp(σβ₀ξ) at the cell's place
# ξ ∈ [-1, 1] in it, and whether c lies between c₋ and c₊. A Float32 E keeps the face values within ~1e-6 of the height Δ.
@inline function thinc_step(c₋, c, c₊, β₀)
    low = min(c₋, c₊)
    Δ = max(c₋, c₊) - low
    σ = sign(c₊ - c₋)
    ξ = 2 * newton_div(BackendOptimizedDivision, c - low, Δ) - 1
    E = convert(typeof(ξ), @fastmath exp(Float32(σ * β₀ * ξ)))
    return (; low, Δ, σ, E, between = (c₊ - c) * (c - c₋) > 0)
end

# Eⁿ by repeated squaring, unrolled at compile time
@inline integer_power(E, ::Val{1}) = E
@inline integer_power(E, ::Val{n}) where n = (P = integer_power(E * E, Val(n ÷ 2)); ifelse(isodd(n), P * E, P))

# Face values (left, right) of the step with exp(σβξ) = Eⁿ for the steepness β = nβ₀; T = tanh β, T⁻¹ = 1 / tanh β, K⁻¹ = 1 / cosh β
@inline function thinc_face_values((; low, Δ, σ, E), (n, β, T, T⁻¹, K⁻¹))
    A = (integer_power(E, n) * K⁻¹ - 1) * T⁻¹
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
    β₀ = scheme.base_steepness
    s₋, s₀, s₊ = thinc_step(c[1], c[2], c[3], β₀), thinc_step(c[2], c[3], c[4], β₀), thinc_step(c[3], c[4], c[5], β₀)

    function thinc_candidate(steepness)
        r₋ = ifelse(s₋.between, last(thinc_face_values(s₋, steepness)), ψᴿ₋)
        l₀, r₀ = ifelse(s₀.between, thinc_face_values(s₀, steepness), (ψᴸ₀, ψᴿ₀))
        l₊ = ifelse(s₊.between, first(thinc_face_values(s₊, steepness)), ψᴸ₊)
        return abs(r₋ - l₀) + abs(r₀ - l₊), l₀, r₀
    end

    weno_candidate = (abs(ψᴿ₋ - ψᴸ₀) + abs(ψᴿ₀ - ψᴸ₊), ψᴸ₀, ψᴿ₀)
    _, l, r = foldl((a, b) -> ifelse(b[1] < a[1], b, a), map(thinc_candidate, scheme.steepnesses); init=weno_candidate)
    return l, r
end

# On an immersed grid a stencil of the THINC steps skips the extrapolation when each of its six nodes has data
@inline every_node_has_data(i, j, k, grid::ImmersedBoundaryGrid, ::THINCBVD, dir, ℓ) = all(ntuple(n -> has_data(i, j, k, grid, dir, ℓ, n - 4), Val(6)))

# THINC-BVD's face value from the five cells about the upwind cell m and the WENO face values about m
@inline function biased_interpolate(i, j, k, grid, scheme::THINCBVD, bias, dir::Val{d}, ℓ, c) where d
    ψₛ = stencil_values(i, j, k, grid, scheme, dir, ℓ, c)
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
    Tx, Ty, _ = topology(grid)
    ψˣ, ψʸ, ψᶻ = scheme.edges

    # R± fills cells 0 to N + 1 across x and y, whose fluxes read the face values through faces -1 to N + 3
    i = ifelse(Tx == Flat, 1:Nx, 0:Nx+1)
    j = ifelse(Ty == Flat, 1:Ny, 0:Ny+1)
    isnothing(ψˣ) || launch!(arch, grid, KernelParameters(-1:Nx+3, j, 1:Nz), _compute_weno_edges!, ψˣ, grid, weno, c, Val(1))
    isnothing(ψʸ) || launch!(arch, grid, KernelParameters(i, -1:Ny+3, 1:Nz), _compute_weno_edges!, ψʸ, grid, weno, c, Val(2))
    isnothing(ψᶻ) || launch!(arch, grid, KernelParameters(i, j, 0:Nz+2), _compute_weno_edges!, ψᶻ, grid, weno, c, Val(3))

    Δτ = adaptive_advection_timestep(model.timestepper, model.clock)
    isfinite(Δτ) || return nothing

    if first(scheme.extrema[]) > last(scheme.extrema[])
        scheme.extrema[] = (minimum(c), maximum(c))
    end

    R⁺, R⁻ = scheme.antidiffusive_fractions
    parameters = horizontally_extended_interior_kernel_parameters(grid)
    launch!(arch, grid, parameters, _compute_antidiffusive_fractions!, R⁺, R⁻, grid, scheme, model.velocities, c, convert(eltype(grid), Δτ), scheme.extrema[])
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
@inline _advective_tracer_flux_z(i, j, k, ibg::ImmersedTopIBG, scheme::THINCBVD, w, c) = conditional_flux_ccf(i, j, k, ibg, zero(ibg), limited_flux(i, j, k, ibg, scheme, w, c, Val(3)))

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
