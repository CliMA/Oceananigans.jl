module TKEBasedVerticalDiffusivities

export CATKEVerticalDiffusivity,
       TKEDissipationVerticalDiffusivity

using Adapt: Adapt, adapt
using GPUArraysCore: @allowscalar
using KernelAbstractions: @index, @kernel

using Oceananigans: Oceananigans, prognostic_state, restore_prognostic_state!
using Oceananigans.BoundaryConditions: BoundaryConditions, DefaultBoundaryCondition, DiscreteBoundaryFunction,
                                       FieldBoundaryConditions, FluxBoundaryCondition, default_prognostic_bc,
                                       fill_halo_regions!
using Oceananigans.BuoyancyFormulations: BuoyancyForce, BuoyancyTracer, SalinitySeawaterBuoyancy, SeawaterBuoyancy,
                                         TemperatureSeawaterBuoyancy, top_buoyancy_flux, ∂z_b
using Oceananigans.Fields: CenterField, XFaceField, YFaceField, ZFaceField, ZeroField
using Oceananigans.Forcings: surface_radiative_buoyancy_flux, transmitted_fraction, transmitted_fraction_derivative,
                             transmitted_thickness
using Oceananigans.Grids: Center, Face, immersed_inactive_node, immersed_peripheral_node,
                          inactive_cell, inactive_node, peripheral_node,
                          static_column_depthᶜᶜᵃ, znode
using Oceananigans.StokesDrifts: ∂z_uˢ_ccf, ∂z_vˢ_ccf
using Oceananigans.Operators: Δzᶜᶜᶜ, Δzᶜᶠᶠ, Δzᶠᶜᶠ, Δz⁻¹ᶜᶜᶜ, Δz⁻¹ᶜᶠᶜ, Δz⁻¹ᶠᶜᶜ, ℑxᶜᵃᵃ, ℑxᶠᵃᵃ, ℑyᵃᶜᵃ, ℑyᵃᶠᵃ, ℑzᵃᵃᶜ, ℑzᵃᵃᶠ,
                              ∂zᶜᶠᶠ, ∂zᶠᶜᶠ
using Oceananigans.TimeSteppers: TimeSteppers, time_discretization
using Oceananigans.TurbulenceClosures: TurbulenceClosures, AbstractScalarDiffusivity, VerticalFormulation,
                                       VerticallyImplicitTimeDiscretization, buoyancy_force, buoyancy_tracers,
                                       dissipation, getclosure, shear_production, tracer_advecting_velocities,
                                       with_penetrative_radiation
using Oceananigans.Utils: Utils, f32_safe_cbrt, launch!, named_tuple, prettysummary, SIGNATURES, TYPEDSIGNATURES

const c = Center()
const f = Face()
const VITD = VerticallyImplicitTimeDiscretization

@inline ϕ²(i, j, k, grid, ϕ, args...) = ϕ(i, j, k, grid, args...)^2

# Exclude differences involving a velocity node masked at an immersed boundary.
# Unlike an inactive-node check, this also excludes a zero normal velocity on a step wall.
@inline ∂z_u²ᶠᶜᶠ(i, j, k, grid, u) = ifelse(immersed_peripheral_node(i, j, k, grid, f, c, f),
                                              zero(grid), ∂zᶠᶜᶠ(i, j, k, grid, u)^2)

@inline ∂z_v²ᶜᶠᶠ(i, j, k, grid, v) = ifelse(immersed_peripheral_node(i, j, k, grid, c, f, f),
                                              zero(grid), ∂zᶜᶠᶠ(i, j, k, grid, v)^2)

@inline function shearᶜᶜᶠ(i, j, k, grid, u, v)
    ∂z_u² = ℑxᶜᵃᵃ(i, j, k, grid, ∂z_u²ᶠᶜᶠ, u)
    ∂z_v² = ℑyᵃᶜᵃ(i, j, k, grid, ∂z_v²ᶜᶠᶠ, v)
    S² = ∂z_u² + ∂z_v²
    return S²
end

@inline function shearᶜᶜᶜ(i, j, k, grid, u, v)
    ∂z_u² = ℑxᶜᵃᵃ(i, j, k, grid, ℑbzᵃᵃᶜ, ∂z_u²ᶠᶜᶠ, u)
    ∂z_v² = ℑyᵃᶜᵃ(i, j, k, grid, ℑbzᵃᵃᶜ, ∂z_v²ᶜᶠᶠ, v)
    S² = ∂z_u² + ∂z_v²
    return S²
end

@inline Riᶜᶜᶜ(i, j, k, grid, velocities, tracers, buoyancy) =
    ℑbzᵃᵃᶜ(i, j, k, grid, Riᶜᶜᶠ, velocities, tracers, buoyancy)

@inline function Riᶜᶜᶠ(i, j, k, grid, velocities, tracers, buoyancy)
    u = velocities.u
    v = velocities.v
    S² = shearᶜᶜᶠ(i, j, k, grid, u, v)
    N² = ∂z_b(i, j, k, grid, buoyancy, tracers)
    Ri = N² / S²
    return ifelse(N² == 0, zero(grid), Ri)
end

# A particular kind of reconstruction that ignores peripheral nodes
@inline function ℑbzᵃᵃᶜ(i, j, k, grid, fᵃᵃᶠ, args...)
    k⁺ = k + 1
    k⁻ = k

    f⁺ = fᵃᵃᶠ(i, j, k⁺, grid, args...)
    f⁻ = fᵃᵃᶠ(i, j, k⁻, grid, args...)

    p⁺ = peripheral_node(i, j, k⁺, grid, c, c, f)
    p⁻ = peripheral_node(i, j, k⁻, grid, c, c, f)

    f⁺ = ifelse(p⁺, f⁻, f⁺)
    f⁻ = ifelse(p⁻, f⁺, f⁻)

    return (f⁺ + f⁻) / 2
end

# To reconstruct buoyancy flux "conservatively" (ie approximately corresponding to production/destruction
# of mean potential energy):
@inline function buoyancy_fluxᶜᶜᶠ(i, j, k, grid, tracers, buoyancy, closure_fields)
    κc = @inbounds closure_fields.κc[i, j, k]
    N² = ∂z_b(i, j, k, grid, buoyancy, tracers)
    return - κc * N²
end

@inline explicit_buoyancy_flux(i, j, k, grid, closure, velocities, tracers, buoyancy, closure_fields) =
    ℑbzᵃᵃᶜ(i, j, k, grid, buoyancy_fluxᶜᶜᶠ, tracers, buoyancy, closure_fields)

# Note special attention paid to averaging the vertical grid spacing correctly
@inline Δz_νₑ_az_bzᶠᶜᶠ(i, j, k, grid, νₑ, a, b) = ℑxᶠᵃᵃ(i, j, k, grid, νₑ) * ∂zᶠᶜᶠ(i, j, k, grid, a) *
                                                  Δzᶠᶜᶠ(i, j, k, grid)     * ∂zᶠᶜᶠ(i, j, k, grid, b)

@inline Δz_νₑ_az_bzᶜᶠᶠ(i, j, k, grid, νₑ, a, b) = ℑyᵃᶠᵃ(i, j, k, grid, νₑ) * ∂zᶜᶠᶠ(i, j, k, grid, a) *
                                                  Δzᶜᶠᶠ(i, j, k, grid)     * ∂zᶜᶠᶠ(i, j, k, grid, b)

@inline function shear_production_xᶠᶜᶜ(i, j, k, grid, νₑ, uⁿ, u⁺)
    Δz_Pxⁿ = ℑbzᵃᵃᶜ(i, j, k, grid, Δz_νₑ_az_bzᶠᶜᶠ, νₑ, uⁿ, u⁺)
    Δz_Px⁺ = ℑbzᵃᵃᶜ(i, j, k, grid, Δz_νₑ_az_bzᶠᶜᶠ, νₑ, u⁺, u⁺)
    return (Δz_Pxⁿ + Δz_Px⁺) / 2 * Δz⁻¹ᶠᶜᶜ(i, j, k, grid)
end

@inline function shear_production_yᶜᶠᶜ(i, j, k, grid, νₑ, vⁿ, v⁺)
    Δz_Pyⁿ = ℑbzᵃᵃᶜ(i, j, k, grid, Δz_νₑ_az_bzᶜᶠᶠ, νₑ, vⁿ, v⁺)
    Δz_Py⁺ = ℑbzᵃᵃᶜ(i, j, k, grid, Δz_νₑ_az_bzᶜᶠᶠ, νₑ, v⁺, v⁺)
    return (Δz_Pyⁿ + Δz_Py⁺) / 2 * Δz⁻¹ᶜᶠᶜ(i, j, k, grid)
end

@inline function TurbulenceClosures.shear_production(i, j, k, grid, νₑ, uⁿ, u⁺, vⁿ, v⁺)
    # Reconstruct the shear production term in an "approximately conservative" manner
    # (ie respecting the spatial discretization and using a stencil commensurate with the
    # loss of mean kinetic energy due to shear production --- but _not_ respecting the
    # the temporal discretization. Note that also respecting the temporal discretization, would
    # require storing the velocity field at n and n+1):

    return ℑxᶜᵃᵃ(i, j, k, grid, shear_production_xᶠᶜᶜ, νₑ, uⁿ, u⁺) +
           ℑyᵃᶜᵃ(i, j, k, grid, shear_production_yᶜᶠᶜ, νₑ, vⁿ, v⁺)
end

@inline function turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, e)
    eᵢ = @inbounds e[i, j, k]
    eᵐⁱⁿ = closure.minimum_tke
    return sqrt(max(eᵐⁱⁿ, eᵢ))
end

@inline function mask_diffusivity(i, j, k, grid, κ★)
    on_periphery = peripheral_node(i, j, k, grid, c, c, f)
    within_inactive = inactive_node(i, j, k, grid, c, c, f)
    nan = convert(eltype(grid), NaN)
    return ifelse(on_periphery, zero(grid), ifelse(within_inactive, nan, κ★))
end

@inline clip(x) = max(zero(x), x)

function get_time_step(closure_array::AbstractArray)
    # assume they are all the same
    closure = @allowscalar closure_array[1, 1]
    return get_time_step(closure)
end

get_top_tracer_bcs(bf::BuoyancyForce, tracers) = get_top_tracer_bcs(bf.formulation, tracers)
get_top_tracer_bcs(::Nothing, tracers) = NamedTuple()
get_top_tracer_bcs(::BuoyancyTracer, tracers) = (; b=tracers.b.boundary_conditions.top)
get_top_tracer_bcs(::SeawaterBuoyancy, tracers) = (T = tracers.T.boundary_conditions.top,
                                                   S = tracers.S.boundary_conditions.top)
get_top_tracer_bcs(::TemperatureSeawaterBuoyancy, tracers) = (; T = tracers.T.boundary_conditions.top)
get_top_tracer_bcs(::SalinitySeawaterBuoyancy, tracers)    = (; S = tracers.S.boundary_conditions.top)

include("penetrative_radiation.jl")
include("tke_top_boundary_condition.jl")
include("catke_vertical_diffusivity.jl")
include("catke_mixing_length.jl")
include("wave_dependent_mixing_length.jl")
include("catke_equation.jl")
include("time_step_catke_equation.jl")

include("tke_dissipation_vertical_diffusivity.jl")
include("tke_dissipation_stability_functions.jl")
include("tke_dissipation_simple_stability_functions.jl")
include("tke_dissipation_full_stability_functions.jl")
include("tke_dissipation_equations.jl")

for S in (:CATKEMixingLength,
          :WaveDependentMixingLength,
          :CATKEEquation,
          :StratifiedDisplacementScale,
          :ConstantStabilityFunctions,
          :VariableStabilityFunctions,
          :SimpleStabilityFunctions)

    @eval @inline convert_eltype(::Type{FT}, s::$S) where FT =
        $S{FT}(; Dict(p => getproperty(s, p) for p in propertynames(s))...)

    @eval @inline convert_eltype(::Type{FT}, s::$S{FT}) where FT = s
end

end # module
