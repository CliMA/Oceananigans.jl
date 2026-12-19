#####
##### Tidal harmonics
#####

struct TidalHarmonics{N, FT, C}
    constituents :: C
    frequencies :: NTuple{N, FT}
    phases :: NTuple{N, FT}
    nodal_factors :: NTuple{N, FT}
    equilibrium_amplitudes :: NTuple{N, FT}
    species :: NTuple{N, Int}
    ramp_time :: FT
end

"""
$(TYPEDSIGNATURES)

A set of tidal constituents, each an oscillation of frequency ``ω`` [rad s⁻¹] holding phase ``V + u``
[rad] at ``t = 0``, so that a constituent of amplitude ``A`` and phase lag ``G`` contributes
``f A \\cos(ω t + V + u - G)`` for a nodal factor ``f``. Model time is seconds from the epoch the
phases were computed for.

`constituents` are the labels `tidal_boundary_conditions` passes to `tidal_atlas_constants` to look
up harmonic constants. `equilibrium_amplitudes` [m] and `species` set the equilibrium tide that
`tidal_forcing` differentiates: species 2 is semidiurnal, with latitude structure ``\\cos^2 φ``;
1 is diurnal, ``\\sin 2φ``; and 0 is long-period, ``\\frac{1}{2} - \\frac{3}{2} \\sin^2 φ``. These are
the degree-2 components of the tidal potential of a distant body.

`nodal_factors` default to one: no slow modulation of amplitude. `ramp_time` eases the tide in from
rest as ``\\tanh(t / T)``, which a basin started impulsively needs to avoid ringing its gravest
gravity mode.

A single `TidalHarmonics` feeds both `tidal_forcing` and `tidal_boundary_conditions`, which keeps
the equilibrium tide and the boundary tide in phase with each other.

```jldoctest
using Oceananigans

TidalHarmonics(constituents = (:M2,),
               frequencies = (1.405189e-4,),
               phases = (1.7,),
               equilibrium_amplitudes = (0.168,),
               species = (2,))

# output
TidalHarmonics with M2
```
"""
function TidalHarmonics(; constituents,
                          frequencies,
                          phases,
                          equilibrium_amplitudes,
                          species,
                          nodal_factors = map(one, Tuple(frequencies)),
                          ramp_time = 0)

    FT = Oceananigans.defaults.FloatType

    return TidalHarmonics(Tuple(constituents),
                          map(FT, Tuple(frequencies)),
                          map(FT, Tuple(phases)),
                          map(FT, Tuple(nodal_factors)),
                          map(FT, Tuple(equilibrium_amplitudes)),
                          map(Int, Tuple(species)),
                          FT(ramp_time))
end

Adapt.adapt_structure(to, harmonics::TidalHarmonics) =
    TidalHarmonics(nothing,
                   harmonics.frequencies,
                   harmonics.phases,
                   harmonics.nodal_factors,
                   harmonics.equilibrium_amplitudes,
                   harmonics.species,
                   harmonics.ramp_time)

Base.summary(harmonics::TidalHarmonics) = string("TidalHarmonics with ", join(harmonics.constituents, ", "))
Base.show(io::IO, harmonics::TidalHarmonics) = print(io, summary(harmonics))

@inline tidal_ramp(harmonics, t) = ifelse(harmonics.ramp_time > 0, tanh(t / harmonics.ramp_time), one(t))

#####
##### The equilibrium tide
#####

# Elevation [m] of the equilibrium tide at a cell center. The latitude structure of a constituent
# follows from its species: cos²φ semidiurnal, sin2φ diurnal, and ½ - 3/2 sin²φ long-period.
@inline function equilibrium_tide(i, j, k, grid, clock, harmonics)
    λ = deg2rad(λnode(i, j, k, grid, Center(), Center(), Center()))
    φ = deg2rad(φnode(i, j, k, grid, Center(), Center(), Center()))
    t = clock.time

    η = zero(grid)
    semidiurnal, diurnal, long_period = cos(φ)^2, sin(2φ), (1 - 3 * sin(φ)^2) / 2

    @inbounds for n in eachindex(harmonics.frequencies)
        s = harmonics.species[n]
        structure = ifelse(s == 2, semidiurnal, ifelse(s == 1, diurnal, long_period))
        η += harmonics.nodal_factors[n] * harmonics.equilibrium_amplitudes[n] * structure *
             cos(harmonics.frequencies[n] * t + harmonics.phases[n] + s * λ)
    end

    return η
end

#####
##### Boundary conditions from a tidal atlas
#####

"""
$(TYPEDSIGNATURES)

Complex harmonic constants of `constituent` from `dataset`, at each `(longitude, latitude)` point in
`nodes`: sea surface height [m], eastward transport [m² s⁻¹] and northward transport [m² s⁻¹], one
vector per quantity, in the order of `nodes`. A constant pairs with its Greenwich phase lag ``G`` as
``A e^{-i G}``.

Sampling `dataset` at arbitrary points — its native grid, staggering and interpolation — is entirely
the implementation's concern; `nodes` may fall anywhere, including on land, which the implementation
also decides how to handle.
"""
function tidal_atlas_constants end

"""
$(TYPEDSIGNATURES)

The tide of `harmonics` along one boundary, at the boundary points `boundary_indices`. `constants`
holds the complex harmonic constants, one row per point and one column per constituent of `harmonics`, so
that `getbc` at point `s` and time `t` returns

```math
\\tanh(t / T) \\, \\mathrm{Re} \\sum_n f_n C_{s n} e^{i (ω_n t + V_n + u_n)} ,
```

for the ramp time ``T`` of `harmonics`, or without the ramp when ``T = 0``. Points beyond `boundary_indices` take the
value of the nearest end. A `TidalBoundaryValue` is a boundary condition value, such as the transport or the
elevation of a [`GravityWaveRadiationBoundaryCondition`](@ref), and adds to other values through
[`BoundaryValueSum`](@ref).

```jldoctest
using Oceananigans
using Oceananigans.BoundaryConditions: TidalBoundaryValue, getbc

harmonics = TidalHarmonics(constituents = (:M2,),
                           frequencies = (1.405189e-4,),
                           phases = (0,),
                           equilibrium_amplitudes = (0.168,),
                           species = (2,))

tide = TidalBoundaryValue(harmonics, reshape(ComplexF64[0.5, 0.25], 2, 1))
grid = RectilinearGrid(size = (2, 2, 1), extent = (1, 1, 1))

getbc(tide, 2, 1, grid, Clock(time = 0))

# output
0.25
```
"""
struct TidalBoundaryValue{H, C}
    harmonics :: H
    constants :: C
    boundary_indices :: UnitRange{Int}
end

TidalBoundaryValue(harmonics, constants) = TidalBoundaryValue(harmonics, constants, 1:size(constants, 1))

Adapt.adapt_structure(to, b::TidalBoundaryValue) =
    TidalBoundaryValue(adapt(to, b.harmonics), adapt(to, b.constants), b.boundary_indices)

Architectures.on_architecture(to, b::TidalBoundaryValue) =
    TidalBoundaryValue(b.harmonics, on_architecture(to, b.constants), b.boundary_indices)

Base.summary(b::TidalBoundaryValue) = string("TidalBoundaryValue at ", length(b.boundary_indices), " points of ", summary(b.harmonics))
Base.show(io::IO, b::TidalBoundaryValue) = print(io, summary(b))

@inline tidal_time(clock) = clock.time
@inline tidal_time(::Nothing) = 0

# Greenwich phase lags enter as complex constants, so a constituent contributes real(f A e^{-iG} e^{i(ωt + V + u)}).
@inline function getbc(b::TidalBoundaryValue, s::Integer, k::Integer, grid::AbstractGrid, clock=nothing, args...)
    t = tidal_time(clock)
    i₁, i₂ = first(b.boundary_indices), last(b.boundary_indices)
    n = clamp(s, i₁, i₂) - i₁ + 1
    harmonics = b.harmonics
    value = zero(grid)

    @inbounds for c in eachindex(harmonics.frequencies)
        rotation = harmonics.nodal_factors[c] * cis(harmonics.frequencies[c] * t + harmonics.phases[c])
        value += real(b.constants[n, c] * rotation)
    end

    return convert(typeof(value), tidal_ramp(harmonics, t)) * value
end

"""
$(TYPEDSIGNATURES)

The sum of boundary condition values `terms`, each evaluated with `getbc`, for a boundary whose exterior
state is made of several parts, such as a tide added to the transport and elevation of an outer model.

```jldoctest
using Oceananigans
using Oceananigans.BoundaryConditions: BoundaryValueSum, getbc

grid = RectilinearGrid(size = (2, 2, 1), extent = (1, 1, 1))
exterior = BoundaryValueSum((1, [2 3; 4 5]))

getbc(exterior, 2, 1, grid)

# output
5
```
"""
struct BoundaryValueSum{T}
    terms :: T
end

Adapt.adapt_structure(to, b::BoundaryValueSum) = BoundaryValueSum(map(term -> adapt(to, term), b.terms))
Architectures.on_architecture(to, b::BoundaryValueSum) = BoundaryValueSum(map(term -> on_architecture(to, term), b.terms))

Base.summary(b::BoundaryValueSum) = string("BoundaryValueSum of ", length(b.terms), " terms")
Base.show(io::IO, b::BoundaryValueSum) = print(io, summary(b))

@inline getbc(b::BoundaryValueSum, i::Integer, j::Integer, grid::AbstractGrid, args...) =
    sum(map(term -> getbc(term, i, j, grid, args...), b.terms))

# A (Nnodes, Nconstituents) matrix of one field's constants, one column per constituent.
constants_matrix(field, per_constituent, FT) = Complex{FT}.(reduce(hcat, getproperty.(per_constituent, field)))

function flather_condition(harmonics, dataset, transport_field, arch, FT, transport_nodes, elevation_nodes; kw...)
    at_transport = map(name -> tidal_atlas_constants(dataset, transport_nodes, name; kw...), harmonics.constituents)
    at_elevation = map(name -> tidal_atlas_constants(dataset, elevation_nodes, name; kw...), harmonics.constituents)

    U = TidalBoundaryValue(harmonics, on_architecture(arch, constants_matrix(transport_field, at_transport, FT)))
    η = TidalBoundaryValue(harmonics, on_architecture(arch, constants_matrix(:sea_surface_height, at_elevation, FT)))

    return GravityWaveRadiationBoundaryCondition((U, η))
end

"""
$(TYPEDSIGNATURES)

Boundary conditions `(U, V, η)` that drive the barotropic tide of `harmonics` through every lateral
boundary of `grid`, with the tidal transports and elevations of `dataset`: Flather conditions
[Flather (1976)](@cite flather1976tidal) on the transports `U` and `V`, which carry the tide in, and
radiation conditions [Chapman (1985)](@cite chapman1985numerical) on the free surface `η`.

The atlas is sampled at the boundary nodes themselves, the transports where the model holds `U` and
`V` and the elevations at the adjacent cell centers, which the Flather condition compares with its
own.

The transports enter unconverted, so the tidal mass flux is preserved where the atlas and the model
disagree about depth. Keyword arguments reach `dataset`, such as the `dir` it reads.

References
==========
* Flather, R. A. (1976). "A tidal model of the north-west European continental shelf."
  Memoires de la Societe Royale des Sciences de Liege, 6(10), 141-164.
* Chapman, D. C. (1985). "Numerical treatment of cross-shelf open boundaries in a
  barotropic coastal ocean model." Journal of Physical Oceanography, 15(8), 1060-1075.
"""
function tidal_boundary_conditions(grid, harmonics::TidalHarmonics, dataset; kw...)

    arch = architecture(grid)
    FT = eltype(grid)
    λᶜ, λᶠ = λnodes(grid, Center()), λnodes(grid, Face())
    φᶜ, φᶠ = φnodes(grid, Center()), φnodes(grid, Face())

    west = flather_condition(harmonics, dataset, :eastward_transport, arch, FT,
                             [(first(λᶠ), φ) for φ in φᶜ], [(first(λᶜ), φ) for φ in φᶜ]; kw...)

    east = flather_condition(harmonics, dataset, :eastward_transport, arch, FT,
                             [(last(λᶠ), φ) for φ in φᶜ], [(last(λᶜ), φ) for φ in φᶜ]; kw...)

    south = flather_condition(harmonics, dataset, :northward_transport, arch, FT,
                              [(λ, first(φᶠ)) for λ in λᶜ], [(λ, first(φᶜ)) for λ in λᶜ]; kw...)

    north = flather_condition(harmonics, dataset, :northward_transport, arch, FT,
                              [(λ, last(φᶠ)) for λ in λᶜ], [(λ, last(φᶜ)) for λ in λᶜ]; kw...)

    U = FieldBoundaryConditions(grid, (Face(), Center(), nothing); west, east)
    V = FieldBoundaryConditions(grid, (Center(), Face(), nothing); south, north)

    radiation = SurfaceWaveRadiationBoundaryCondition()
    η = FieldBoundaryConditions(grid, (Center(), Center(), Face());
                                west = radiation, east = radiation, south = radiation, north = radiation)

    return (; U, V, η)
end
