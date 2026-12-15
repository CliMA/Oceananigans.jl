using SeawaterPolynomials: BoussinesqEquationOfState, ρ″
using SeawaterPolynomials.TEOS10: RecenteredTEOS10EquationOfState, RecenteredTEOS10SeawaterPolynomial, TEOS10EquationOfState

using Oceananigans: prognostic_state, restore_prognostic_state!
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Architectures: Architectures, CPU, on_architecture
using Oceananigans.DistributedComputations: Distributed
using Oceananigans.Fields: CenterField, Field, compute!, interior, set!
using Oceananigans.Grids: inactive_node, level_displacementᶜᶜᵃ, rnode, rnodes
using Oceananigans.ImmersedBoundaries: MutableGridOfSomeKind, MutableImmersedTopGrid
using Oceananigans.Operators: Azᶜᶜᶜ

#####
##### Seawater buoyancy with an equation of state re-centered about a reference state on each level
#####
##### With a `RecenteredTEOS10EquationOfState`, the buoyancy perturbation is that of
##### ρ″ = ρ′(θ, Sᴬ, Z) - ρ′(θ₀[kᵣ], Sᴬ₀[kᵣ], Z₀[kᵣ]), so that the buoyancy perturbation of
##### every other equation of state equals b″ + b_ref[kᵣ], where `b_ref = reference_buoyancy(buoyancy)`.
##### Sensitivities are derivatives of the re-centered polynomial, evaluated at the same points as
##### for every other equation of state.
#####

const RecenteredEquationOfState = BoussinesqEquationOfState{<:RecenteredTEOS10SeawaterPolynomial}
const RecenteredSeawaterBuoyancy = SeawaterBuoyancy{<:Any, <:RecenteredEquationOfState}

reference_level_count(eos::RecenteredEquationOfState) = length(eos.seawater_polynomial.reference_geopotential_height)

@inline reference_geopotential_height(k, eos) = @inbounds eos.seawater_polynomial.reference_geopotential_height[k]

#####
##### Reference level and displacement
#####
##### The functions below return the reference level `kᵣ` (always a valid index of the reference
##### profiles) and the displacement `δZ = Z - Z₀[kᵣ]` of the geopotential height `Z` at which every
##### other equation of state is evaluated (`Zᶜᶜᶜ` and `Zᶜᶜᶠ`), including in halos, where `Z` is
##### extrapolated from the nearest interior node. The re-centered polynomial is exact for any
##### displacement, so evaluating a point outside level `kᵣ` relative to `kᵣ` changes nothing but
##### round-off.
#####
##### `δZ` is accumulated from small quantities: the static offset of the node from `Z₀[kᵣ]` (zero at
##### cell centers when `Z₀` holds the reference heights of the grid), the displacement of the level
##### on a mutable grid, and the extrapolation into halos. It is never the difference of two heights.
#####

""" Return the reference level `kᵣ` and the displacement `Zᶜᶜᶜ(i, j, k, grid) - Z₀[kᵣ]`. """
@inline function reference_level_and_displacementᶜᶜᶜ(i, j, k, grid, eos)
    Nz = grid.Nz
    kᵣ = clamp(k, 1, Nz)
    r = rnode(i, j, kᵣ, grid, c, c, c)
    Z₀ = reference_geopotential_height(kᵣ, eos)

    extrapolation = ifelse(k < 1,  (1 - k)  * Δzᶜᶜᶠ(i, j, 1, grid),
                    ifelse(k > Nz, (k - Nz) * Δzᶜᶜᶠ(i, j, Nz + 1, grid),
                                   zero(grid)))

    δZ = (r - Z₀) + level_displacementᶜᶜᵃ(i, j, r, grid) + extrapolation

    return kᵣ, δZ
end

""" Return the reference level `kᵣ` and the displacement `Zᶜᶜᶠ(i, j, k, grid) - Z₀[kᵣ]`. """
@inline function reference_level_and_displacementᶜᶜᶠ(i, j, k, grid, eos)
    Nz = grid.Nz
    kᵣ = clamp(k, 1, Nz)
    kᶠ = clamp(k, 1, Nz + 1)
    r = rnode(i, j, kᶠ, grid, c, c, f)
    Z₀ = reference_geopotential_height(kᵣ, eos)

    extrapolation = ifelse(k < 1,      (1 - k)      * Δzᶜᶜᶜ(i, j, 1, grid),
                    ifelse(k > Nz + 1, (k - Nz - 1) * Δzᶜᶜᶜ(i, j, Nz, grid),
                                       zero(grid)))

    δZ = (r - Z₀) + level_displacementᶜᶜᵃ(i, j, r, grid) + extrapolation

    return kᵣ, δZ
end

# ZFlatGrids are at Z = 0 for buoyancy purposes
@inline reference_level_and_displacementᶜᶜᶜ(i, j, k, grid::ZFlatGrid, eos) = 1, zero(grid) - reference_geopotential_height(1, eos)
@inline reference_level_and_displacementᶜᶜᶠ(i, j, k, grid::ZFlatGrid, eos) = 1, zero(grid) - reference_geopotential_height(1, eos)

#####
##### Density, buoyancy and sensitivities
#####

"""
    ρ″(i, j, k, grid, eos::RecenteredTEOS10EquationOfState, θ, sᴬ)

Return the density difference between seawater with conservative temperature `θ` and absolute
salinity `sᴬ` at cell center `i, j, k` and the reference state of level `clamp(k, 1, Nz)` of `eos`.
"""
@inline function SeawaterPolynomials.ρ″(i, j, k, grid::AbstractGrid, eos::RecenteredEquationOfState, θ, sᴬ)
    kᵣ, δZ = reference_level_and_displacementᶜᶜᶜ(i, j, k, grid, eos)
    θᵢ, sᴬᵢ = θ_and_sᴬ(i, j, k, θ, sᴬ)
    return ρ″(θᵢ, sᴬᵢ, δZ, kᵣ, eos)
end

@inline function buoyancy_perturbationᶜᶜᶜ(i, j, k, grid, b::RecenteredSeawaterBuoyancy, C)
    T, S = get_temperature_and_salinity(b, C)
    return - (b.gravitational_acceleration * ρ″(i, j, k, grid, b.equation_of_state, T, S)
              / b.equation_of_state.reference_density)
end

for sensitivity in (:thermal_expansion, :haline_contraction)
    ccc = Symbol(sensitivity, :ᶜᶜᶜ)
    fcc = Symbol(sensitivity, :ᶠᶜᶜ)
    cfc = Symbol(sensitivity, :ᶜᶠᶜ)
    ccf = Symbol(sensitivity, :ᶜᶜᶠ)

    @eval begin
        @inline function $ccc(i, j, k, grid, eos::RecenteredEquationOfState, θ, sᴬ)
            kᵣ, δZ = reference_level_and_displacementᶜᶜᶜ(i, j, k, grid, eos)
            θᵢ, sᴬᵢ = θ_and_sᴬ(i, j, k, θ, sᴬ)
            return $sensitivity(θᵢ, sᴬᵢ, δZ, kᵣ, eos)
        end

        @inline function $fcc(i, j, k, grid, eos::RecenteredEquationOfState, θ, sᴬ)
            kᵣ, δZ = reference_level_and_displacementᶜᶜᶜ(i, j, k, grid, eos)
            return $sensitivity(ℑxᶠᵃᵃ(i, j, k, grid, θ), ℑxᶠᵃᵃ(i, j, k, grid, sᴬ), δZ, kᵣ, eos)
        end

        @inline function $cfc(i, j, k, grid, eos::RecenteredEquationOfState, θ, sᴬ)
            kᵣ, δZ = reference_level_and_displacementᶜᶜᶜ(i, j, k, grid, eos)
            return $sensitivity(ℑyᵃᶠᵃ(i, j, k, grid, θ), ℑyᵃᶠᵃ(i, j, k, grid, sᴬ), δZ, kᵣ, eos)
        end

        @inline function $ccf(i, j, k, grid, eos::RecenteredEquationOfState, θ, sᴬ)
            kᵣ, δZ = reference_level_and_displacementᶜᶜᶠ(i, j, k, grid, eos)
            return $sensitivity(ℑzᵃᵃᶠ(i, j, k, grid, θ), ℑzᵃᵃᶠ(i, j, k, grid, sᴬ), δZ, kᵣ, eos)
        end
    end
end

#####
##### Reference buoyancy
#####

"""
    reference_buoyancy(buoyancy)

Return the buoyancy perturbation `b_ref[k]` of the reference state of each level of the
`RecenteredTEOS10EquationOfState` of `buoyancy` (a `SeawaterBuoyancy` or a `BuoyancyForce`),
computed in `Float64` on the CPU from the stored reference profiles,

```
b_ref[k] = - g ρ′(θ₀[k], Sᴬ₀[k], Z₀[k]) / ρᵣ ,
```

with the gravitational acceleration `g` and reference density `ρᵣ` of `buoyancy` and `ρ′` the
TEOS-10 density anomaly. The buoyancy perturbation `b″` at cell center `i, j, k` is relative to
`b_ref[clamp(k, 1, Nz)]`.
"""
reference_buoyancy(buoyancy::BuoyancyForce) = reference_buoyancy(buoyancy.formulation)

function reference_buoyancy(buoyancy::RecenteredSeawaterBuoyancy)
    θ₀, Sᴬ₀, Z₀ = reference_profiles(buoyancy.equation_of_state)
    g = Float64(buoyancy.gravitational_acceleration)
    ρᵣ = Float64(buoyancy.equation_of_state.reference_density)
    teos10 = TEOS10EquationOfState(Float64; reference_density=ρᵣ)
    return [- g * ρ′(θ₀[k], Sᴬ₀[k], Z₀[k], teos10) / ρᵣ for k in eachindex(Z₀)]
end

""" Return the reference temperature, salinity and geopotential height of `eos` as `Float64` CPU vectors. """
function reference_profiles(eos::RecenteredEquationOfState)
    polynomial = eos.seawater_polynomial
    profile(p) = Float64.(on_architecture(CPU(), p))
    return profile(polynomial.reference_temperature),
           profile(polynomial.reference_salinity),
           profile(polynomial.reference_geopotential_height)
end

"""
    reference_stratification(eos, gravitational_acceleration)

Return the squared buoyancy frequency `N₀²` of the reference state of `eos` between each pair of
adjacent levels, computed in `Float64` on the CPU from the difference between the density of the
reference states of the two levels, both evaluated at the mid-point of their geopotential heights.
"""
function reference_stratification(eos::RecenteredEquationOfState, gravitational_acceleration)
    θ₀, Sᴬ₀, Z₀ = reference_profiles(eos)
    g = Float64(gravitational_acceleration)
    ρᵣ = Float64(eos.reference_density)
    teos10 = TEOS10EquationOfState(Float64; reference_density=ρᵣ)

    return map(1:length(Z₀)-1) do k
        Zᶠ = (Z₀[k] + Z₀[k+1]) / 2
        Δρ = ρ′(θ₀[k+1], Sᴬ₀[k+1], Zᶠ, teos10) - ρ′(θ₀[k], Sᴬ₀[k], Zᶠ, teos10)
        - g * Δρ / ρᵣ / (Z₀[k+1] - Z₀[k])
    end
end

#####
##### Reference profiles from the horizontal mean of initial conditions
#####

@inline wet_areaᶜᶜᶜ(i, j, k, grid) = ifelse(inactive_node(i, j, k, grid, c, c, c), zero(grid), Azᶜᶜᶜ(i, j, k, grid))

""" Return the area-weighted mean of `values` over the wet cells of each level, in `Float64`. """
function horizontal_mean_profile(grid, values)
    architecture(grid) isa Distributed &&
        throw(ArgumentError("Reference profiles from horizontal means are not supported on distributed grids, " *
                            "where every rank must use the same reference state. " *
                            "Pass reference profiles to RecenteredTEOS10EquationOfState instead."))

    weights = Field(KernelFunctionOperation{Center, Center, Center}(wet_areaᶜᶜᶜ, grid))
    compute!(weights)

    w = Float64.(on_architecture(CPU(), interior(weights)))
    v = Float64.(on_architecture(CPU(), interior(values)))

    total_area = vec(sum(w, dims=(1, 2)))
    any(A -> A > 0, total_area) || throw(ArgumentError("The grid has no wet cells."))

    mean = vec(sum(w .* v, dims=(1, 2))) ./ total_area

    # Levels without wet cells take the mean of the nearest wet level above (or below, for the top)
    Nz = length(mean)
    for k in Nz-1:-1:1
        total_area[k] > 0 || (mean[k] = mean[k+1]; total_area[k] = total_area[k+1])
    end

    for k in 2:Nz
        total_area[k] > 0 || (mean[k] = mean[k-1]; total_area[k] = total_area[k-1])
    end

    return mean
end

"""
    RecenteredTEOS10EquationOfState(grid::AbstractGrid, temperature, salinity; reference_density = 1020)

Return a `RecenteredTEOS10EquationOfState` of the float type of `grid` whose reference state on
each level `k` of `grid` is

- the area-weighted horizontal mean of `temperature` and of `salinity` over the wet cells of level `k`,
  computed in `Float64` on the CPU (levels without wet cells take the mean of the nearest wet level),
- the reference geopotential height of the cell centers of level `k`, `rnodes(grid, Center())`.

`temperature` and `salinity` may be anything that `set!` accepts for a `CenterField`, such as functions
of `(x, y, z)`, arrays or fields. Pass the initial conditions of the model, so that the reference state is
the horizontal mean of the initial state. The reference state is then static for the whole run.

To use other reference profiles, pass them to
`RecenteredTEOS10EquationOfState(FT, reference_temperature, reference_salinity, reference_geopotential_height)`;
for example with `reference_geopotential_height = rnodes(grid, Center())`.

!!! info "Mutable vertical coordinates"
    On a grid with a `MutableVerticalDiscretization` (z-star), the buoyancy perturbation of a
    `RecenteredTEOS10EquationOfState` omits `b_ref[k]` (see [`reference_buoyancy`](@ref)), which is a
    function of level and not of height. Where levels tilt, this changes the horizontal gradient of
    the hydrostatic pressure anomaly. `HydrostaticFreeSurfaceModel` restores the horizontal pressure
    gradient of the reference state in the momentum tendencies, except beneath an immersed top,
    where it is not yet restored. On a static grid, the horizontal pressure gradient is unchanged.

Example
=======

```jldoctest
using Oceananigans
using SeawaterPolynomials.TEOS10: RecenteredTEOS10EquationOfState

grid = RectilinearGrid(size=(4, 4, 2), extent=(1000, 1000, 1000))

T(x, y, z) = 10 + z / 100 + x / 1000
S(x, y, z) = 35

eos = RecenteredTEOS10EquationOfState(grid, T, S)

eos.seawater_polynomial.reference_temperature

# output
2-element Vector{Float64}:
 3.0
 8.0
```
"""
function SeawaterPolynomials.TEOS10.RecenteredTEOS10EquationOfState(grid::AbstractGrid, temperature, salinity;
                                                                    reference_density = 1020)
    T = CenterField(grid)
    S = CenterField(grid)
    set!(T, temperature)
    set!(S, salinity)

    θ₀ = horizontal_mean_profile(grid, T)
    Sᴬ₀ = horizontal_mean_profile(grid, S)
    Z₀ = Float64.(on_architecture(CPU(), rnodes(grid, Center())))

    return RecenteredTEOS10EquationOfState(eltype(grid), θ₀, Sᴬ₀, Z₀; reference_density)
end

#####
##### Model construction
#####

function materialize_formulation(buoyancy::RecenteredSeawaterBuoyancy, grid)
    eos = buoyancy.equation_of_state
    Nz = size(grid, 3)

    reference_level_count(eos) == Nz ||
        throw(ArgumentError("The RecenteredTEOS10EquationOfState has $(reference_level_count(eos)) reference levels, " *
                            "but the grid has Nz = $Nz."))

    N₀² = reference_stratification(eos, buoyancy.gravitational_acceleration)
    unstable = findall(N² -> !(N² > 0), N₀²)

    isempty(unstable) ||
        @warn "The reference state of the RecenteredTEOS10EquationOfState is not stably stratified " *
              "(N₀² ≤ 0) between levels $(unstable) and the level above."

    grid isa MutableImmersedTopGrid &&
        @warn "With a RecenteredTEOS10EquationOfState on a grid with a MutableVerticalDiscretization, " *
              "the buoyancy perturbation omits the buoyancy of the reference state, which changes " *
              "the horizontal pressure gradient where levels tilt. Beneath an immersed top, the pressure " *
              "of the reference state is not yet restored, so the dynamics are incomplete."

    return on_architecture(architecture(grid), buoyancy)
end

Architectures.on_architecture(arch, buoyancy::RecenteredSeawaterBuoyancy) =
    SeawaterBuoyancy(on_architecture(arch, buoyancy.equation_of_state),
                     buoyancy.gravitational_acceleration,
                     buoyancy.constant_temperature,
                     buoyancy.constant_salinity)

function Architectures.on_architecture(arch, eos::RecenteredEquationOfState)
    polynomial = eos.seawater_polynomial
    polynomial = RecenteredTEOS10SeawaterPolynomial(on_architecture(arch, polynomial.coefficients),
                                                    on_architecture(arch, polynomial.reference_temperature),
                                                    on_architecture(arch, polynomial.reference_salinity),
                                                    on_architecture(arch, polynomial.reference_scaled_salinity),
                                                    on_architecture(arch, polynomial.reference_geopotential_height))

    return BoussinesqEquationOfState(polynomial, eos.reference_density)
end

Adapt.adapt_structure(to, buoyancy::RecenteredSeawaterBuoyancy) =
    SeawaterBuoyancy(Adapt.adapt(to, buoyancy.equation_of_state),
                     Adapt.adapt(to, buoyancy.gravitational_acceleration),
                     Adapt.adapt(to, buoyancy.constant_temperature),
                     Adapt.adapt(to, buoyancy.constant_salinity))

#####
##### Checkpointing
#####
##### The reference state is static, but it may come from an initial condition that is not
##### reproducible on restart, so it is checkpointed. Restoring overwrites the reference state.
#####

Oceananigans.prognostic_state(buoyancy::BuoyancyForce) = prognostic_state(buoyancy.formulation)
Oceananigans.prognostic_state(::AbstractBuoyancyFormulation) = nothing

function Oceananigans.prognostic_state(buoyancy::RecenteredSeawaterBuoyancy)
    polynomial = buoyancy.equation_of_state.seawater_polynomial
    return (coefficients = on_architecture(CPU(), polynomial.coefficients),
            reference_temperature = on_architecture(CPU(), polynomial.reference_temperature),
            reference_salinity = on_architecture(CPU(), polynomial.reference_salinity),
            reference_scaled_salinity = on_architecture(CPU(), polynomial.reference_scaled_salinity),
            reference_geopotential_height = on_architecture(CPU(), polynomial.reference_geopotential_height))
end

Oceananigans.restore_prognostic_state!(buoyancy::BuoyancyForce, from) = restore_prognostic_state!(buoyancy.formulation, from)
Oceananigans.restore_prognostic_state!(::BuoyancyForce, ::Nothing) = nothing
Oceananigans.restore_prognostic_state!(::AbstractBuoyancyFormulation, from) = nothing
Oceananigans.restore_prognostic_state!(::AbstractBuoyancyFormulation, ::Nothing) = nothing

function Oceananigans.restore_prognostic_state!(buoyancy::RecenteredSeawaterBuoyancy, from::NamedTuple)
    polynomial = buoyancy.equation_of_state.seawater_polynomial

    for name in keys(from)
        restored = getproperty(polynomial, name)
        size(restored) == size(from[name]) ||
            throw(ArgumentError("Cannot restore the reference state $name of size $(size(from[name])) " *
                                "into a RecenteredTEOS10EquationOfState with size $(size(restored))."))
        copyto!(restored, from[name])
    end

    return buoyancy
end
