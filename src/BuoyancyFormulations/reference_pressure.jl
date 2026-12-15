using Oceananigans.ImmersedBoundaries: stretching_perturbationᶜᶜᵃ
using Oceananigans.Operators: getspacing, Δr⁻¹ᶜᶜᶠ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ, δxᶠᶜᶜ, δyᶜᶠᶜ, δzᶜᶜᶠ, ℑxzᶠᵃᶜ, ℑyzᵃᶠᶜ, ∂x_zᶠᶜᶜ, ∂y_zᶜᶠᶜ

#####
##### Horizontal pressure gradient of the reference state of a re-centered equation of state
##### on grids with a mutable vertical coordinate
#####
##### With a `RecenteredTEOS10EquationOfState`, the buoyancy perturbation is b″ = b - b_ref[k], where `b` is
##### the buoyancy perturbation of every other equation of state and `b_ref[k]` depends on the level only.
##### The hydrostatic pressure anomaly is integrated from the top, linearly in buoyancy, with the spacings
##### Δzᶜᶜᶜ = σᶜᶜ Δrᶜ[k] and Δzᶜᶜᶠ = σᶜᶜ Δrᶠ[k] of the underlying grid (also with partial cells),
#####
#####     p[i, j, Nz] = - b[i, j, Nz] Δzᶜᶜᶜ[i, j, Nz] / 2 ,
#####     p[i, j, k]  = p[i, j, k+1] - (b[i, j, k] + b[i, j, k+1]) / 2 * Δzᶜᶜᶠ[i, j, k+1] .
#####
##### So the pressure of `b` is that of `b″` plus the pressure of the reference state,
#####
#####     p_ref[i, j, k] = σᶜᶜ[i, j] P₀[k] ,  with the static table
#####
#####     P₀[Nz] = - b_ref[Nz] Δrᶜ[Nz] / 2 ,
#####     P₀[k]  = P₀[k+1] - δP₀[k+1] ,  δP₀[k] = (b_ref[k-1] + b_ref[k]) / 2 * Δrᶠ[k]  for 2 ≤ k ≤ Nz .
#####
##### On a static grid σᶜᶜ = 1 and `p_ref` has no horizontal gradient. On a mutable grid, the momentum
##### tendencies take the pressure gradient at constant height (`∂xᶠᶜᶜ` in mutable_immersed_grid.jl),
#####
#####     ∂x p = δxᶠᶜᶜ(p) / Δxᶠᶜᶜ - ∂x_zᶠᶜᶜ * ℑxzᶠᵃᶜ(∂zᶜᶜᶠ(p)) ,
#####
##### which, applied to `p_ref` with σᶜᶜ = 1 + ε, where ε = η / h is the stretching perturbation, is
#####
#####     ∂x p_ref = P₀[k] δxᶠᶜᶜ(ε) / Δxᶠᶜᶜ - ∂x_zᶠᶜᶜ * ℑxzᶠᵃᶜ(D) ,  D[i, j, k] = δP₀[k] / Δrᶜᶜᶠ[i, j, k] ,
#####
##### and likewise in y. The functions below evaluate this expression from ε, the static tables and the
##### existing grid slope; they never difference `p_ref`, σ or `P₀`. Three properties of the existing
##### discretization are reproduced:
#####
##### 1. ∂zᶜᶜᶠ(p) = δzᶜᶜᶠ(p) / (σᶜᶜ Δrᶜᶜᶠ), so that σᶜᶜ cancels in `D`. `Δrᶜᶜᶠ` is the spacing of the grid
#####    of the tendency, which with partial cells depends on the column next to the bottom, while
#####    the pressure is integrated with the full spacings of the underlying grid. So `P₀` and `δP₀` are
#####    the same in every column and partial cells enter through `Δr⁻¹ᶜᶜᶠ` only.
##### 2. The pressure anomaly has no vertical gradient across the bottom and the top of the domain
#####    (its halos are filled with the adjacent interior value), so δP₀[1] = δP₀[Nz+1] = 0.
##### 3. On immersed grids, δxᶠᶜᶜ, δyᶜᶠᶜ and δzᶜᶜᶠ vanish next to immersed cells. The same difference
#####    operators are applied to ε and to the level number here, so that `∂x p_ref` vanishes
#####    in the same places.
#####

struct LevelReferencePressure{V}
    pressure :: V           # P₀[k] at cell centers, k = 1, …, Nz
    pressure_increment :: V # δP₀[k] = P₀[k] - P₀[k-1] at z-interfaces, k = 1, …, Nz + 1
end

const ReferencePressureBuoyancy = BuoyancyForce{<:Any, <:Any, <:Any, <:LevelReferencePressure}

Adapt.adapt_structure(to, reference::LevelReferencePressure) =
    LevelReferencePressure(Adapt.adapt(to, reference.pressure),
                           Adapt.adapt(to, reference.pressure_increment))

Architectures.on_architecture(arch, reference::LevelReferencePressure) =
    LevelReferencePressure(on_architecture(arch, reference.pressure),
                           on_architecture(arch, reference.pressure_increment))

@inline upward_gravity_component(::NegativeZDirection) = 1
@inline upward_gravity_component(gravity_unit_vector) = - gravity_unit_vector[3]

"""
$(TYPEDSIGNATURES)

Return the pressure `P₀[k]` of the reference state of the `RecenteredTEOS10EquationOfState` of `buoyancy`
on the reference levels of `grid`, and its increments `δP₀[k]` across z-interfaces. Both are integrated in
`Float64` on the CPU from `reference_buoyancy(buoyancy)` and the reference spacings of `grid`, with the
quadrature of the hydrostatic pressure anomaly, and then converted to the float type and moved to
the architecture of `grid`.
"""
function LevelReferencePressure(grid, buoyancy::RecenteredSeawaterBuoyancy, gravity_unit_vector)
    Nz = size(grid, 3)
    ĝ = Float64(upward_gravity_component(gravity_unit_vector))
    b_ref = ĝ .* reference_buoyancy(buoyancy)

    Δrᶜ = on_architecture(CPU(), grid.z.Δᵃᵃᶜ)
    Δrᶠ = on_architecture(CPU(), grid.z.Δᵃᵃᶠ)

    P₀ = zeros(Float64, Nz)
    δP₀ = zeros(Float64, Nz + 1)

    P₀[Nz] = - b_ref[Nz] * Float64(getspacing(Nz, Δrᶜ)) / 2

    for k in Nz:-1:2
        δP₀[k] = (b_ref[k-1] + b_ref[k]) / 2 * Float64(getspacing(k, Δrᶠ))
        P₀[k-1] = P₀[k] - δP₀[k]
    end

    FT = eltype(grid)
    arch = architecture(grid)

    return LevelReferencePressure(on_architecture(arch, FT.(P₀)), on_architecture(arch, FT.(δP₀)))
end

materialize_reference_pressure(buoyancy::RecenteredSeawaterBuoyancy, gravity_unit_vector, grid::MutableGridOfSomeKind) =
    LevelReferencePressure(grid, buoyancy, gravity_unit_vector)

# Not restored beneath an immersed top, see the warning in `materialize_formulation`
materialize_reference_pressure(::RecenteredSeawaterBuoyancy, gravity_unit_vector, ::MutableImmersedTopGrid) = nothing

#####
##### Kernel functions
#####

@inline level_number(i, j, k, grid) = convert(eltype(grid), k)

# D = δP₀[k] / Δrᶜᶜᶠ, the vertical gradient of `p_ref`. `δzᶜᶜᶠ(level_number)` is 1 where the vertical difference
# operator of `grid` is a plain difference, and 0 where it vanishes (next to immersed cells).
@inline function ∂z_reference_pressureᶜᶜᶠ(i, j, k, grid, δP₀)
    δz_k = δzᶜᶜᶠ(i, j, k, grid, level_number)
    return @inbounds δz_k * δP₀[k] * Δr⁻¹ᶜᶜᶠ(i, j, k, grid)
end

"""
$(TYPEDSIGNATURES)

Return the x-gradient at constant height of the pressure of the reference state that the buoyancy
perturbation of `buoyancy` omits, at `Face, Center, Center`. This is zero except for a
`RecenteredTEOS10EquationOfState` on a grid with a mutable vertical coordinate, where reference
levels tilt with the free surface.
"""
@inline reference_pressure_x_gradient(i, j, k, grid, buoyancy) = zero(grid)

"""
$(TYPEDSIGNATURES)

Return the y-gradient at constant height of the pressure of the reference state that the buoyancy
perturbation of `buoyancy` omits, at `Center, Face, Center`. See [`reference_pressure_x_gradient`](@ref).
"""
@inline reference_pressure_y_gradient(i, j, k, grid, buoyancy) = zero(grid)

@inline function reference_pressure_x_gradient(i, j, k, grid::MutableGridOfSomeKind, buoyancy::ReferencePressureBuoyancy)
    reference = buoyancy.reference_pressure
    P₀ = @inbounds reference.pressure[k]

    ∂x_ε = δxᶠᶜᶜ(i, j, k, grid, stretching_perturbationᶜᶜᵃ) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    ∂z_p = ℑxzᶠᵃᶜ(i, j, k, grid, ∂z_reference_pressureᶜᶜᶠ, reference.pressure_increment)
    ∂x_z = ∂x_zᶠᶜᶜ(i, j, k, grid)

    return P₀ * ∂x_ε - ∂x_z * ∂z_p
end

@inline function reference_pressure_y_gradient(i, j, k, grid::MutableGridOfSomeKind, buoyancy::ReferencePressureBuoyancy)
    reference = buoyancy.reference_pressure
    P₀ = @inbounds reference.pressure[k]

    ∂y_ε = δyᶜᶠᶜ(i, j, k, grid, stretching_perturbationᶜᶜᵃ) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    ∂z_p = ℑyzᵃᶠᶜ(i, j, k, grid, ∂z_reference_pressureᶜᶜᶠ, reference.pressure_increment)
    ∂y_z = ∂y_zᶜᶠᶜ(i, j, k, grid)

    return P₀ * ∂y_ε - ∂y_z * ∂z_p
end

#####
##### Checkpointing
#####
##### The tables follow from the checkpointed reference state and the grid, but restoring has no grid at
##### hand to rebuild them, so they are checkpointed and restored along with the reference state.
#####

Oceananigans.prognostic_state(reference::LevelReferencePressure) =
    (pressure = on_architecture(CPU(), reference.pressure),
     pressure_increment = on_architecture(CPU(), reference.pressure_increment))

Oceananigans.prognostic_state(buoyancy::ReferencePressureBuoyancy) =
    merge(prognostic_state(buoyancy.formulation), (; reference_pressure = prognostic_state(buoyancy.reference_pressure)))

function Oceananigans.restore_prognostic_state!(buoyancy::ReferencePressureBuoyancy, from::NamedTuple)
    restore_prognostic_state!(buoyancy.formulation, Base.structdiff(from, NamedTuple{(:reference_pressure,)}))
    restore_prognostic_state!(buoyancy.reference_pressure, from.reference_pressure)
    return buoyancy
end

function Oceananigans.restore_prognostic_state!(reference::LevelReferencePressure, from::NamedTuple)
    for name in keys(from)
        restored = getproperty(reference, name)
        size(restored) == size(from[name]) ||
            throw(ArgumentError("Cannot restore the reference $name of size $(size(from[name])) " *
                                "into a LevelReferencePressure with size $(size(restored))."))
        copyto!(restored, from[name])
    end

    return reference
end
