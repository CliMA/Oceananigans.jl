#####
##### Vector-invariant momentum advection with a vortex operator and a kinetic energy operator
#####

using Oceananigans.Advection: AbstractAdvectionScheme, VectorInvariant, WENOVectorInvariant
using Oceananigans.Coriolis: fᶠᶠᵃ
using Oceananigans.Grids: OrthogonalSphericalShellGrid
using Oceananigans.Operators: δxᶠᶜᶜ, δyᶜᶠᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ
using Oceananigans.TimeSteppers: TimeSteppers

export CubedSphereVectorInvariant, StockVorticity, StockKineticEnergy

"""The wrapped scheme's own vorticity term (and its own `q`), unchanged. The default."""
struct StockVorticity end

"""The wrapped scheme's own Bernoulli head, unchanged. The default."""
struct StockKineticEnergy end

# `q = ζ + f`, with the arguments `(u, v)` of the transports
struct AbsoluteVorticity{C} <: Function
    coriolis :: C
end

@inline (q::AbsoluteVorticity)(i, j, k, grid, u, v) = ζ₃ᶠᶠᶜ(i, j, k, grid, u, v) + fᶠᶠᵃ(i, j, k, grid, q.coriolis)
Adapt.adapt_structure(to, q::AbsoluteVorticity) = AbsoluteVorticity(adapt(to, q.coriolis))

"""
    CubedSphereVectorInvariant(vector_invariant = WENOVectorInvariant();
                               vortex_weights = StockVorticity(),
                               kinetic_weights = StockKineticEnergy(),
                               planetary_vorticity = nothing)

Vector-invariant momentum advection for the cubed sphere with a swappable vorticity term and kinetic energy.
The defaults are intended to be exactly `vector_invariant`: its own horizontal, Bernoulli and vertical terms are
called. `CellPairing` with `LinearExactFit` (scheme C) is **rejected as unstable**. No option here has a
stability result showing it is safe.

**Known defect:** with the default `vortex_weights = StockVorticity()` and no `planetary_vorticity`,
`update_momentum_advection!` throws an ambiguity `MethodError`, so the default does not run yet.

- `vortex_weights`: `StockVorticity()`, or a provider of a [`CubedSphereVortexOperator`](@ref) (`StockPairing`,
  `CornerLocal`, `CellPairing`, ...). The operator replaces the whole vorticity term. `StockPairing` and
  `CornerLocal` use the shared-vertex `q`, centred; the others average two face values, reconstructed by the
  vorticity scheme of `vector_invariant`.
- `kinetic_weights`: `StockKineticEnergy()`, or a provider of a [`CubedSphereKineticEnergy`](@ref)
  (`FaceMeanSquare`, `LinearExactFit`); the two-point gradient of that energy, not upwinded.
- `planetary_vorticity`: a spherical Coriolis object, to act on `ζ + f` with a vortex operator; the model's
  `coriolis` must then be `nothing`.
"""
struct CubedSphereVectorInvariant{N, FT, TD, V, C, P, Z, E, F} <: AbstractAdvectionScheme{N, FT, TD}
    vector_invariant :: V
    planetary_vorticity :: C
    weights :: P                   # the providers, `(; vortex, kinetic)`
    vortex_operator :: Z           # `nothing` until materialized on a grid
    kinetic_energy_operator :: E
    kinetic_energy :: F

    CubedSphereVectorInvariant{N, FT, TD}(vi::V, f::C, w::P, z::Z, e::E, K::F) where {N, FT, TD, V, C, P, Z, E, F} =
        new{N, FT, TD, V, C, P, Z, E, F}(vi, f, w, z, e, K)
end

function CubedSphereVectorInvariant(vi::VectorInvariant{N, FT, TD} = WENOVectorInvariant();
                                    vortex_weights = StockVorticity(), kinetic_weights = StockKineticEnergy(),
                                    planetary_vorticity = nothing) where {N, FT, TD}
    weights = (; vortex = vortex_weights, kinetic = kinetic_weights)
    return CubedSphereVectorInvariant{N, FT, TD}(vi, planetary_vorticity, weights, nothing, nothing, nothing)
end

const CSVI = CubedSphereVectorInvariant

Base.summary(s::CSVI) = string("CubedSphereVectorInvariant(", summary(s.vector_invariant.vorticity_scheme), ")")
Base.show(io::IO, s::CSVI) = print(io, summary(s))

Grids.required_halo_size_x(s::CSVI) = max(2, Grids.required_halo_size_x(s.vector_invariant))
Grids.required_halo_size_y(s::CSVI) = max(2, Grids.required_halo_size_y(s.vector_invariant))
Grids.required_halo_size_z(s::CSVI) = Grids.required_halo_size_z(s.vector_invariant)

TimeSteppers.time_discretization(s::CSVI) = TimeSteppers.time_discretization(s.vector_invariant)
Advection.vertical_scheme(s::CSVI) = Advection.vertical_scheme(s.vector_invariant)
Advection.adapt_advection_order(s::CSVI, grid::AbstractGrid) = s

#####
##### Materialization needs the six panels together
#####

reconstruction_of(scheme::AbstractUpwindBiasedAdvectionScheme) = scheme
reconstruction_of(scheme) = nothing

function Advection.materialize_advection(s::CSVI{N, FT, TD}, grid::MultiRegionGrids) where {N, FT, TD}
    isnothing(s.vortex_operator) || return s
    vi = materialize_advection(s.vector_invariant, grid)
    stock_vorticity = s.weights.vortex isa StockVorticity
    stock_kinetic = s.weights.kinetic isa StockKineticEnergy

    stock_vorticity && !isnothing(s.planetary_vorticity) &&
        throw(ArgumentError("planetary_vorticity needs vortex_weights other than StockVorticity()"))

    mesh = stock_vorticity && stock_kinetic ? nothing : CubedSphereKineticMesh(underlying_multiregion(grid))
    vortex = stock_vorticity ? StockVorticity() : materialize_vortex_operator(s, grid, mesh)

    operator = stock_kinetic ? StockKineticEnergy() :
               CubedSphereKineticEnergy(underlying_multiregion(grid); mesh, weights = s.weights.kinetic)
    K = stock_kinetic ? StockKineticEnergy() : CenterField(grid)

    return CubedSphereVectorInvariant{N, FT, TD}(vi, s.planetary_vorticity, s.weights, vortex, operator, K)
end

function materialize_vortex_operator(s, grid, mesh)
    weights = s.weights.vortex
    q_location = default_q_location(weights)

    if q_location isa SharedVertexQ
        q = isnothing(s.planetary_vorticity) ? relative_vorticity : AbsoluteVorticity(s.planetary_vorticity)
        return CubedSphereVortexOperator(grid; mesh, weights, q_location = SharedVertexQ(q))
    end

    return CubedSphereVortexOperator(grid; mesh, weights,
                                     scheme = reconstruction_of(s.vector_invariant.vorticity_scheme),
                                     stencil = s.vector_invariant.vorticity_stencil)
end

Advection.materialize_advection(s::CSVI, grid) =
    throw(ArgumentError("CubedSphereVectorInvariant needs a ConformalCubedSphereGrid with one region per panel"))

# A model may first have split the scheme into regional copies
Advection.materialize_advection(s::MultiRegionObject{<:Tuple{Vararg{CubedSphereVectorInvariant}}}, grid::MultiRegionGrids) =
    materialize_advection(first(s.regional_objects), grid)

HydrostaticFreeSurfaceModels.validate_momentum_advection(s::CSVI, grid::OrthogonalSphericalShellGrid) = s

# The regional copy that tendency kernels read
function regional_scheme(s::CubedSphereVectorInvariant{N, FT, TD}, r) where {N, FT, TD}
    isnothing(s.vortex_operator) && return s
    return CubedSphereVectorInvariant{N, FT, TD}(getregion(s.vector_invariant, r), nothing, nothing,
                                                 getregion(s.vortex_operator, r), nothing,
                                                 getregion(s.kinetic_energy, r))
end

Utils.getregion(s::CSVI, r) = regional_scheme(s, r)
Utils._getregion(s::CSVI, r) = regional_scheme(s, r)

Adapt.adapt_structure(to, s::CSVI{N, FT, TD}) where {N, FT, TD} =
    CubedSphereVectorInvariant{N, FT, TD}(adapt(to, s.vector_invariant), nothing, nothing,
                                          adapt(to, s.vortex_operator), nothing, adapt(to, s.kinetic_energy))

Oceananigans.Architectures.on_architecture(to, s::CSVI{N, FT, TD}) where {N, FT, TD} =
    CubedSphereVectorInvariant{N, FT, TD}(on_architecture(to, s.vector_invariant), s.planetary_vorticity, s.weights,
                                          s.vortex_operator, s.kinetic_energy_operator, s.kinetic_energy)

"""
$(TYPEDSIGNATURES)

Compute the kinetic energy and the face vorticity that the tendencies of `scheme` read.
`scheme` is the materialized (multi-region) scheme and the velocity halos must be filled.
"""
function Advection.update_momentum_advection!(s::CSVI, velocities)
    u, v = velocities.u, velocities.v
    update_kinetic_energy!(s.kinetic_energy, s.kinetic_energy_operator, u, v)
    update_vorticity!(s.vortex_operator, s.planetary_vorticity, u, v)
    return nothing
end

update_kinetic_energy!(::StockKineticEnergy, operator, u, v) = nothing
update_kinetic_energy!(K, operator, u, v) = compute_kinetic_energy!(K, operator, u, v)

update_vorticity!(::StockVorticity, planetary_vorticity, u, v) = nothing
update_vorticity!(operator, ::Nothing, u, v) = compute_face_vorticity!(operator, u, v)
# (a no-op for a shared-vertex operator, which reads `AbsoluteVorticity` in the kernel)
update_vorticity!(operator, coriolis, u, v) =
    compute_face_vorticity!(operator, u, v; q = AbsoluteVorticity(coriolis))

#####
##### Tendency terms (u·∇u sign). `update_momentum_advection!` must have been called for these `u`, `v`.
#####

@inline Advection.horizontal_advection_U(i, j, k, grid, s::CSVI, u, v) = vorticity_term_U(i, j, k, grid, s.vortex_operator, s, u, v)
@inline Advection.horizontal_advection_V(i, j, k, grid, s::CSVI, u, v) = vorticity_term_V(i, j, k, grid, s.vortex_operator, s, u, v)

@inline vorticity_term_U(i, j, k, grid, ::StockVorticity, s, u, v) =
    Advection.horizontal_advection_U(i, j, k, grid, s.vector_invariant, u, v)

@inline vorticity_term_V(i, j, k, grid, ::StockVorticity, s, u, v) =
    Advection.horizontal_advection_V(i, j, k, grid, s.vector_invariant, u, v)

@inline vorticity_term_U(i, j, k, grid, operator, s, u, v) =
    - vortex_force_uᶠᶜᶜ(i, j, k, grid, operator, x_transport, y_transport, u, v) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)

@inline vorticity_term_V(i, j, k, grid, operator, s, u, v) =
    - vortex_force_vᶜᶠᶜ(i, j, k, grid, operator, x_transport, y_transport, u, v) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)

@inline Advection.bernoulli_head_U(i, j, k, grid, s::CSVI, u, v) = energy_term_U(i, j, k, grid, s.kinetic_energy, s, u, v)
@inline Advection.bernoulli_head_V(i, j, k, grid, s::CSVI, u, v) = energy_term_V(i, j, k, grid, s.kinetic_energy, s, u, v)

@inline energy_term_U(i, j, k, grid, ::StockKineticEnergy, s, u, v) =
    Advection.bernoulli_head_U(i, j, k, grid, s.vector_invariant, u, v)

@inline energy_term_V(i, j, k, grid, ::StockKineticEnergy, s, u, v) =
    Advection.bernoulli_head_V(i, j, k, grid, s.vector_invariant, u, v)

@inline energy_term_U(i, j, k, grid, K, s, u, v) = δxᶠᶜᶜ(i, j, k, grid, K) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline energy_term_V(i, j, k, grid, K, s, u, v) = δyᶜᶠᶜ(i, j, k, grid, K) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)

@inline Advection.vertical_advection_U(i, j, k, grid, s::CSVI, U) =
    Advection.vertical_advection_U(i, j, k, grid, s.vector_invariant, U)

@inline Advection.vertical_advection_V(i, j, k, grid, s::CSVI, U) =
    Advection.vertical_advection_V(i, j, k, grid, s.vector_invariant, U)

@inline Advection.U_dot_∇u(i, j, k, grid, s::CSVI, U) =
    Advection.horizontal_advection_U(i, j, k, grid, s, U.u, U.v) +
    Advection.vertical_advection_U(i, j, k, grid, s, U) +
    Advection.bernoulli_head_U(i, j, k, grid, s, U.u, U.v)

@inline Advection.U_dot_∇v(i, j, k, grid, s::CSVI, U) =
    Advection.horizontal_advection_V(i, j, k, grid, s, U.u, U.v) +
    Advection.vertical_advection_V(i, j, k, grid, s, U) +
    Advection.bernoulli_head_V(i, j, k, grid, s, U.u, U.v)

# Curvature terms are those of the vector-invariant form
for name in (:U_dot_∇u_hydrostatic_metric, :U_dot_∇v_hydrostatic_metric, :U_dot_∇u_metric, :U_dot_∇v_metric, :U_dot_∇w_metric)
    @eval @inline Advection.$name(i, j, k, grid::Advection.HCGOrIBG, s::CSVI, U, V) =
        Advection.$name(i, j, k, grid, s.vector_invariant, U, V)
end
