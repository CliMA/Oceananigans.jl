using DocStringExtensions: TYPEDEF

using Oceananigans.BuoyancyFormulations: materialize_buoyancy
using Oceananigans.Fields: Field
using Oceananigans.Forcings: MultipleForcings
using Oceananigans.Grids: Center, Face, inactive_cell
using Oceananigans.ImmersedBoundaries: ImmersedTopIBG, bottom_cell, top_cell, bottom_height, top_height
using Oceananigans.Models.NonhydrostaticModels: reference_hydrostatic_pressure
using Oceananigans.Operators: Az⁻¹ᶜᶜᶜ, V⁻¹ᶜᶜᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ, Δxᶜᶠᶜ, Δyᶠᶜᶜ

#####
##### Porous flux between neighbouring columns that share no open face (Goldberg et al., 2018)
#####

"""
$(TYPEDEF)

A volume flux between neighbouring columns of a grid with an immersed top, through the thin layer of
water that their vertical walls hide where the columns share less than `thickness` of open face.
Pass it as the forcing of the free surface, `forcing = (; η = PorousFlux(; reference_tracers))`.

Near a grounding line, the stepped ice base and bed can leave two wet columns that share no open face:

```
          column a       column b
       ┌─────────────┬─────────────┐
       │     ice     │     ice     │
       ├─────────────┤             │
       │    water    │             │   ← a's water faces b's ice
       ├─────────────┼─────────────┤
       │     bed     │    water    │   ← b's water faces a's bed
       │             ├─────────────┤
       │             │     bed     │
       └─────────────┴─────────────┘
```

The transport per unit length across the face between columns `a` and `b` is

```math
Q = - κ \\, d(h) \\, (Φ_b - Φ_a) / Δ ,   Φ = g η + p′(kᵇ) - P(kᵇ) ,
```

where `p′(kᵇ)` is the hydrostatic pressure anomaly at the lowest cell of a column, including the `top_pressure`,
`P(kᵇ)` the hydrostatic pressure anomaly of `reference_tracers` at the same cell, `Δ` the distance between
the columns and `h` the height of their shared open face. The porous thickness

```math
d(h) = ε \\left(1 - \\frac{2}{π} \\cos \\frac{π h}{2 ε}\\right) - h
```

vanishes when `h ≥ ε`. The water leaves and enters through the "extremal" cell of each column, the
lowest cell the columns share or, where they share none, the top cell of the lower column and the bottom
cell of the upper column. Tracers are carried with the upwind concentration.

This lets the ocean follow a grounding line that retreats over a sloping bed, where a newly floating column
shares no open face with the cavity next to it (Goldberg et al., 2018).

$(TYPEDFIELDS)

Example
=======

```jldoctest
julia> using Oceananigans

julia> z = MutableVerticalDiscretization(collect(-5:0));

julia> underlying_grid = RectilinearGrid(size=(4, 5), x=(0, 4e3), z=z, topology=(Bounded, Flat, Bounded));

julia> bottom_height(x) = x < 1e3 ? -2 : -5;

julia> top_height(x) = x < 1e3 ? -1 : -3;

julia> grid = ImmersedBoundaryGrid(underlying_grid, GridFittedVerticalBoundaries(; bottom_height, top_height));

julia> reference_tracers = (; b = (x, z) -> 1e-4 * z);

julia> model = HydrostaticFreeSurfaceModel(grid; tracers=:b, buoyancy=BuoyancyTracer(), top_pressure=TopPressure(reference_tracers),
                                           forcing=(; η = PorousFlux(; reference_tracers)));

julia> model.forcing.η
PorousVolumeFlux(conductivity=4.0, thickness=0.75)
```
"""
struct PorousFlux{FT, R}
    "Hydraulic conductivity of the porous layer (s)"
    conductivity :: FT
    "Height of shared open face below which the porous layer opens (m)"
    thickness :: FT
    "Tracers whose hydrostatic pressure is subtracted from the potential, in any form accepted by `set!`"
    reference_tracers :: R
end

"""
$(TYPEDSIGNATURES)

Return a [`PorousFlux`](@ref) with the `conductivity` and `thickness` of Goldberg et al. (2018).
"""
PorousFlux(; reference_tracers, conductivity=4, thickness=0.75) = PorousFlux(promote(conductivity, thickness)..., reference_tracers)

struct PorousVolumeFlux{FT, Q, P}
    conductivity :: FT
    thickness :: FT
    gravitational_acceleration :: FT
    transport :: Q
    lowest_reference_pressure :: P
end

struct PorousTracerFlux{name, Q}
    transport :: Q
end

PorousTracerFlux{name}(transport) where name = PorousTracerFlux{name, typeof(transport)}(transport)

Adapt.adapt_structure(to, p::PorousVolumeFlux) =
    PorousVolumeFlux(p.conductivity, p.thickness, p.gravitational_acceleration,
                     Adapt.adapt(to, p.transport), Adapt.adapt(to, p.lowest_reference_pressure))

Adapt.adapt_structure(to, f::PorousTracerFlux{name}) where name = PorousTracerFlux{name}(Adapt.adapt(to, f.transport))

Base.summary(p::PorousFlux) = string("PorousFlux(conductivity=", p.conductivity, ", thickness=", p.thickness, ")")
Base.summary(p::PorousVolumeFlux) = string("PorousVolumeFlux(conductivity=", p.conductivity, ", thickness=", p.thickness, ")")
Base.summary(::PorousTracerFlux{name}) where name = string("PorousTracerFlux{", name, "}")
Base.show(io::IO, p::Union{PorousFlux, PorousVolumeFlux, PorousTracerFlux}) = print(io, summary(p))

materialize_porous_flux(forcing::NamedTuple, grid, buoyancy, free_surface, tracer_names) =
    materialize_porous_flux(get(forcing, :η, nothing), forcing, grid, buoyancy, free_surface, tracer_names)

materialize_porous_flux(η_forcing, forcing, grid, buoyancy, free_surface, tracer_names) = forcing

function materialize_porous_flux(porous::PorousFlux, forcing, grid, buoyancy, free_surface, tracer_names)
    grid isa ImmersedTopIBG || throw(ArgumentError("A PorousFlux requires an ImmersedBoundaryGrid with a top_height."))

    FT = eltype(grid)
    η_grid = free_surface.displacement.grid
    transport = (x = Field{Face, Center, Nothing}(η_grid),
                 y = Field{Center, Face, Nothing}(η_grid))

    buoyancy = materialize_buoyancy(buoyancy, grid)
    p = reference_hydrostatic_pressure(grid, buoyancy, porous.reference_tracers)
    Pˡ = Field{Center, Center, Nothing}(grid)
    launch!(architecture(grid), grid, :xy, _compute_lowest_reference_pressure!, Pˡ, grid, p)
    fill_halo_regions!(Pˡ)

    g = convert(FT, free_surface.gravitational_acceleration)
    η_forcing = PorousVolumeFlux(convert(FT, porous.conductivity), convert(FT, porous.thickness), g, transport, Pˡ)
    tracer_forcings = NamedTuple{tracer_names}(map(name -> MultipleForcings(forcing[name], PorousTracerFlux{name}(transport)), tracer_names))

    return merge(forcing, (; η = η_forcing), tracer_forcings)
end

@kernel function _compute_lowest_reference_pressure!(Pˡ, grid, p)
    i, j = @index(Global, NTuple)
    kᵇ, kᵗ = column_cells(i, j, grid)
    @inbounds Pˡ[i, j, 1] = p[i, j, kᵇ]
end

#####
##### Transport, computed once per stage after the hydrostatic pressure
#####

compute_porous_flux!(forcing, model) = nothing

function compute_porous_flux!(porous::PorousVolumeFlux, model)
    grid = model.grid
    Qˣ, Qʸ = porous.transport
    η = model.free_surface.displacement
    launch!(architecture(grid), grid, :xy, _compute_porous_transport!, Qˣ, Qʸ, grid, porous, η, model.pressure.pHY′)
    fill_halo_regions!(porous.transport)
    return nothing
end

@kernel function _compute_porous_transport!(Qˣ, Qʸ, grid, porous, η, pHY′)
    i, j = @index(Global, NTuple)
    @inbounds Qˣ[i, j, 1] = porous_transport(i - 1, j, i, j, grid, porous, η, pHY′) * Δx⁻¹ᶠᶜᶜ(i, j, 1, grid)
    @inbounds Qʸ[i, j, 1] = porous_transport(i, j - 1, i, j, grid, porous, η, pHY′) * Δy⁻¹ᶜᶠᶜ(i, j, 1, grid)
end

# Bottom and top cells of a column, clamped to the interior
@inline function column_cells(i, j, grid)
    Nz = size(grid, 3)
    kᵇ = bottom_cell(i, j, grid.underlying_grid, grid.immersed_boundary)
    kᵗ = top_cell(i, j, grid.underlying_grid, grid.immersed_boundary)
    return clamp(kᵇ, 1, Nz), clamp(kᵗ, 1, Nz)
end

@inline wet_column(i, j, grid) = (bottom_cell(i, j, grid.underlying_grid, grid.immersed_boundary) ≤
                                  top_cell(i, j, grid.underlying_grid, grid.immersed_boundary)) &
                                 !inactive_cell(i, j, column_cells(i, j, grid)[1], grid)

# Lowest cell the columns `⁻` and `⁺` share, or the top cell of the lower and bottom cell of the upper column
@inline function extremal_cells(i⁻, j⁻, i⁺, j⁺, grid)
    kᵇ⁻, kᵗ⁻ = column_cells(i⁻, j⁻, grid)
    kᵇ⁺, kᵗ⁺ = column_cells(i⁺, j⁺, grid)
    return min(kᵗ⁻, max(kᵇ⁻, kᵇ⁺)), min(kᵗ⁺, max(kᵇ⁺, kᵇ⁻))
end

@inline function porous_thickness(h, ε)
    d = ε * (1 - 2 * cos(π * h / 2ε) / π) - h
    return ifelse(h < ε, d, zero(d))
end

@inline function lowest_cell_potential(i, j, grid, porous, η, pHY′)
    kᵇ, kᵗ = column_cells(i, j, grid)
    return @inbounds porous.gravitational_acceleration * η[i, j, grid.Nz + 1] + pHY′[i, j, kᵇ] - porous.lowest_reference_pressure[i, j, 1]
end

# Transport per unit length times the distance between the columns `⁻` and `⁺`
@inline function porous_transport(i⁻, j⁻, i⁺, j⁺, grid, porous, η, pHY′)
    h = min(top_height(i⁻, j⁻, grid), top_height(i⁺, j⁺, grid)) - max(bottom_height(i⁻, j⁻, grid), bottom_height(i⁺, j⁺, grid))
    d = porous_thickness(max(zero(h), h), porous.thickness)
    δΦ = lowest_cell_potential(i⁺, j⁺, grid, porous, η, pHY′) - lowest_cell_potential(i⁻, j⁻, grid, porous, η, pHY′)
    Q = - porous.conductivity * d * δΦ
    return ifelse(wet_column(i⁻, j⁻, grid) & wet_column(i⁺, j⁺, grid), Q, zero(Q))
end

#####
##### Volume and tracer sources
#####

@inline Tˣ(i, j, grid, Q) = @inbounds Δyᶠᶜᶜ(i, j, 1, grid) * Q.x[i, j, 1]
@inline Tʸ(i, j, grid, Q) = @inbounds Δxᶜᶠᶜ(i, j, 1, grid) * Q.y[i, j, 1]

# Free-surface forcing: the convergence of the porous transport
@inline (p::PorousVolumeFlux)(i, j, k, grid, clock, fields) =
    (Tˣ(i, j, grid, p.transport) - Tˣ(i + 1, j, grid, p.transport) +
     Tʸ(i, j, grid, p.transport) - Tʸ(i, j + 1, grid, p.transport)) * Az⁻¹ᶜᶜᶜ(i, j, 1, grid)

porous_volume_flux(p::PorousVolumeFlux) = p

@inline function volume_sourceᶜᶜᶜ(i, j, k, grid, p::PorousVolumeFlux)
    Q = p.transport
    _, kʷ = extremal_cells(i - 1, j, i, j, grid)
    kᵉ, _ = extremal_cells(i, j, i + 1, j, grid)
    _, kˢ = extremal_cells(i, j - 1, i, j, grid)
    kⁿ, _ = extremal_cells(i, j, i, j + 1, grid)

    T = ifelse(k == kʷ, Tˣ(i, j, grid, Q), zero(grid)) - ifelse(k == kᵉ, Tˣ(i + 1, j, grid, Q), zero(grid)) +
        ifelse(k == kˢ, Tʸ(i, j, grid, Q), zero(grid)) - ifelse(k == kⁿ, Tʸ(i, j + 1, grid, Q), zero(grid))

    return T * Az⁻¹ᶜᶜᶜ(i, j, k, grid)
end

# The advective-form correction of the immersed top adds `c` times the volume source,
# so only the difference between the upwind and the local concentration is added here
@inline function (f::PorousTracerFlux{name})(i, j, k, grid, clock, fields) where name
    c = getproperty(fields, name)
    Q = f.transport
    kʷ⁻, kʷ = extremal_cells(i - 1, j, i, j, grid)
    kᵉ, kᵉ⁺ = extremal_cells(i, j, i + 1, j, grid)
    kˢ⁻, kˢ = extremal_cells(i, j - 1, i, j, grid)
    kⁿ, kⁿ⁺ = extremal_cells(i, j, i, j + 1, grid)

    @inbounds begin
        cᵢ = c[i, j, k]
        west  = ifelse(k == kʷ, max(zero(grid),   Tˣ(i, j, grid, Q))     * (c[i - 1, j, kʷ⁻] - cᵢ), zero(grid))
        east  = ifelse(k == kᵉ, max(zero(grid), - Tˣ(i + 1, j, grid, Q)) * (c[i + 1, j, kᵉ⁺] - cᵢ), zero(grid))
        south = ifelse(k == kˢ, max(zero(grid),   Tʸ(i, j, grid, Q))     * (c[i, j - 1, kˢ⁻] - cᵢ), zero(grid))
        north = ifelse(k == kⁿ, max(zero(grid), - Tʸ(i, j + 1, grid, Q)) * (c[i, j + 1, kⁿ⁺] - cᵢ), zero(grid))
    end

    return (west + east + south + north) * V⁻¹ᶜᶜᶜ(i, j, k, grid)
end
