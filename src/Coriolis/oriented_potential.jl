using KernelAbstractions: @kernel, @index
using KernelAbstractions.Extras.LoopInfo: @unroll
using Oceananigans: initialize!
using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: FieldBoundaryConditions, fill_halo_regions!, regularize_field_boundary_conditions
using Oceananigans.BuoyancyFormulations: buoyancy_perturbationᶜᶜᶜ
using Oceananigans.Fields: Field, set!
using Oceananigans.Grids: active_cell, inactive_node, peripheral_node, halo_size, topology, Flat,
                          surface_kernel_parameters, volume_kernel_parameters, horizontally_extended_interior_kernel_parameters
using Oceananigans.Operators: δxᶜᶜᶜ, δyᶜᶜᶜ, δxᶠᶠᶜ, δyᶠᶠᶜ, δxᶠᶜᶜ, δyᶠᶜᶜ, δxᶜᶠᶜ, δyᶜᶠᶜ, Ax_qᶜᶠᶜ, Ay_qᶠᶜᶜ,
                              Δxᶜᶜᶜ, Δyᶜᶜᶜ, Δzᶜᶜᶜ, Δx⁻¹ᶜᶜᶜ, Δy⁻¹ᶜᶜᶜ, Δz⁻¹ᶜᶜᶜ, Δz⁻¹ᶠᶠᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶠᶜᶜ, Δx⁻¹ᶜᶠᶜ, Δy⁻¹ᶜᶠᶜ
using Oceananigans.Units: day
using Oceananigans.Utils: launch!, TimeInterval, time_difference_in_seconds

struct OrientedPotential{P, S, O, W, C, T, F, A, M}
    pressure :: P
    streamfunction :: S
    orientation :: O
    weights :: W
    workspace :: C
    schedule :: T
    filter_width :: F
    adjustment_time :: A
    formulation :: M
end

"""
    OrientedPotential(grid; formulation = :simplified, schedule = TimeInterval(1day), filter_width = 6, adjustment_time = 5day)

Coriolis scheme for the C grid that conserves energy, is consistent with the potential vorticity, and rotates the grid-scale
velocities that the four-point average of `EnergyConserving` does not see. The Coriolis term is the four-point average `𝒞ᴱ` plus
the gradient of a Coriolis pressure `Π` and the rotated gradient of a Coriolis streamfunction `Ψ`, the oriented potentials,

    𝒞ᵤ = 𝒞ᴱᵤ + δᵢΠ / Δxᵤ - δⱼΨ / Δyᵤ,    𝒞ᵥ = - 𝒞ᴱᵥ + δⱼΠ / Δyᵥ + δᵢΨ / Δxᵥ,

where, with the transports `Γ = δᵢ(Aₓ v) - δⱼ(A_y u)` at the corners and `𝒟 = δᵢ(Aₓ u) + δⱼ(A_y v)` at the centers,

    Π[i, j] = 1 / √Δz[i, j] Σ_pq α^pq[i, j] (f Γ / √Δz)[i+p+½, j+q+½],
    Ψ[i, j] = - (f / √Δz)[i, j] Σ_pq (α^pq 𝒟 / √Δz)[i-p-½, j-q-½],

and `α^pq[i, j]` is the weight of the pair made of the center `(i, j)` and of the corner at the offset `(p + ½, q + ½)` from it,
with `p, q ∈ {-2, -1, 0, 1}`.

Keyword arguments
=================

- `formulation`: `:simplified`, with the profiles `A₄` across the lines and no even part (`tˣ = tʸ = 0` below), or
  `:complete_weights`. Default: `:simplified`.
- `schedule`: when the signs towards which the orientation `(ςˣ, ςʸ)` of every column moves are computed from the
  buoyancy. Default: `TimeInterval(1day)`. A clock in dates needs a `TimeInterval` of a `Dates.Period`. With
  `schedule = nothing` the orientation is not updated.
- `filter_width`: standard deviation, in cells, of the filter applied to the shear that sets the signs. Default: 6.
- `adjustment_time`: e-folding time `τ`, in seconds, of the approach of the orientation to new signs. Default: `5day`.

The oriented potentials are computed by a `HydrostaticFreeSurfaceModel`. The grid must have two horizontal directions and halos
of at least three cells along them.

Weights
=======

The weights follow from six principles:

1. The oriented potentials do no work, which holds for any `α`.
2. The curl of the Coriolis term depends only on the divergence, as for the potential vorticity.
3. The grid-scale velocities `(-1)ⁱ`, `(-1)ʲ` and `(-1)ⁱ⁺ʲ` rotate at `f`.
4. No wave rotates faster than `f`.
5. Resolved waves change as little as possible.
6. The vertical modes do not exchange energy, which requires the same weights at every level, and the mean shear feeds the
   grid scale as little as possible, which sets the orientation.

With `D₄ = (1, -3, 3, -1)`, `A₄ = (1, 3, 3, 1)` and `E₄ = (1, -1, -1, 1)` at `p, q = (-2, -1, 0, 1)`, the weights on a cell with
sides of ratio `ρ ≥ 1` are

    α^pq = [(λˣ ςˣ D₄[p] Pˣ[q] + λʸ ςʸ Pʸ[p] D₄[q]) / 256 - 2ρ² / (1 + ρ²) ςˣ ςʸ D₄[p] D₄[q] / 512] / ρ - 2 max(tˣ, tʸ) e★ E₄[p] E₄[q] / 512,

where `λ = ρ² / g(ρ)` along the long side and `1` along the short one. The velocity that alternates along the long side rotates at
`f / g(ρ)`, the largest rotation for which no wave is faster than `f`. The profiles across the lines,

    Pˣ = A₄ + tˣ E₄,    Pʸ = A₄ + tʸ E₄,    tˣ = min((Δx / Δy)² - 3/2, 0),    tʸ = min((Δy / Δx)² - 3/2, 0),

keep the neighbours of the null modes at `f`, and are `(1, 7, 7, 1) / 2` on a square cell, where the even part has the amplitude
`e★ = 1 / sin⁶θ★ - tan²θ★ ≈ -1.65`, with `cos²θ★ = (√41 - 3) / 16`. Pairs whose corner touches land or a wall are excluded.

Orientation
===========

Waves whose amplitude decreases with depth lose energy to the mean flow if the signs are those of the thermal-wind shear
between the surface and the bottom,

    (ςˣ, ςʸ) = sign(- f ∫ ∂y b dz, f ∫ ∂x b dz),

and those of `(1, f)` where there is no shear. One grid-scale velocity per cell is left without rotation along the lines where
a sign changes. The shear is therefore filtered over scales larger than the grid.

A sign that jumps breaks the balance between the Coriolis term and the pressure, which radiates inertia-gravity waves. The
orientation therefore moves to the signs `ς★` of the last update over many inertial periods,

    ς(t) = ς★ + (ς(tᵤ) - ς★) exp(-(t - tᵤ) / τ),

from its value at the time `tᵤ` of the update, and the weights are linear in `ςˣ` and `ςʸ`. The modulus of the response is
bilinear in `(ςˣ, ςʸ)`, hence largest at the four orientations `(±1, ±1)`: no wave rotates faster than `f` for `|ςˣ|, |ςʸ| ≤ 1`.
"""
function OrientedPotential(grid; formulation = :simplified, schedule = TimeInterval(1day), filter_width = 6, adjustment_time = 5day)
    validate_oriented_potential_grid(grid)
    formulation ∈ (:simplified, :complete_weights) || throw(ArgumentError("formulation must be :simplified or :complete_weights, not :$formulation."))

    pressure       = Field{Center, Center, Center}(grid)
    streamfunction = Field{Face, Face, Center}(grid)

    # The signs change across the fold of a tripolar grid, where the two axes reverse, as the velocities do
    north = regularize_field_boundary_conditions(FieldBoundaryConditions(), grid, :u).north
    boundary_conditions = FieldBoundaryConditions(grid, (Center(), Center(), nothing); north)

    orientation = (x = Field{Center, Center, Nothing}(grid; boundary_conditions),
                   y = Field{Center, Center, Nothing}(grid; boundary_conditions))

    weights = (αx  = Field{Center, Center, Nothing}(grid),
               tαx = Field{Center, Center, Nothing}(grid),
               αy  = Field{Center, Center, Nothing}(grid),
               tαy = Field{Center, Center, Nothing}(grid),
               αxy = Field{Center, Center, Nothing}(grid),
               αe  = Field{Center, Center, Nothing}(grid))

    workspace = (circulation = Field{Face, Face, Center}(grid),
                 divergence  = Field{Center, Center, Center}(grid),
                 shear = (x = Field{Center, Center, Nothing}(grid; boundary_conditions),
                          y = Field{Center, Center, Nothing}(grid; boundary_conditions)),
                 starting_orientation = (x = Field{Center, Center, Nothing}(grid),
                                         y = Field{Center, Center, Nothing}(grid)),
                 update_time = Ref{Any}(nothing))

    scheme = OrientedPotential(pressure, streamfunction, orientation, weights, workspace, schedule, filter_width, adjustment_time, formulation)

    set!(orientation.x, 1)
    set!(orientation.y, 1)

    compute_weights!(scheme)

    return scheme
end

function validate_oriented_potential_grid(grid)
    TX, TY, _ = topology(grid)
    Hx, Hy, _ = halo_size(grid)
    (TX === Flat || TY === Flat) && throw(ArgumentError("OrientedPotential requires a grid with two horizontal directions."))
    min(Hx, Hy) < 3 && throw(ArgumentError("OrientedPotential requires halos of at least 3 cells along x and y, not ($Hx, $Hy)."))
    return nothing
end

Base.summary(::OrientedPotential) = "OrientedPotential"
Base.show(io::IO, scheme::OrientedPotential) = print(io, summary(scheme))

Adapt.adapt_structure(to, scheme::OrientedPotential) =
    OrientedPotential(Adapt.adapt(to, scheme.pressure),
                      Adapt.adapt(to, scheme.streamfunction),
                      nothing, nothing, nothing, nothing, nothing, nothing, nothing)

const OrientedPotentialRotation = AbstractRotation{<:OrientedPotential}

#####
##### The Coriolis term
#####

@inline function x_f_cross_U(i, j, k, grid, coriolis::OrientedPotentialRotation, U)
    Π = coriolis.scheme.pressure
    Ψ = coriolis.scheme.streamfunction
    oriented_potentials = δxᶠᶜᶜ(i, j, k, grid, Π) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid) - δyᶠᶜᶜ(i, j, k, grid, Ψ) * Δy⁻¹ᶠᶜᶜ(i, j, k, grid)
    return - energy_conserving_f_flux_xᶠᶜᶜ(i, j, k, grid, coriolis, U[2]) - oriented_potentials
end

@inline function y_f_cross_U(i, j, k, grid, coriolis::OrientedPotentialRotation, U)
    Π = coriolis.scheme.pressure
    Ψ = coriolis.scheme.streamfunction
    oriented_potentials = δyᶜᶠᶜ(i, j, k, grid, Π) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid) + δxᶜᶠᶜ(i, j, k, grid, Ψ) * Δx⁻¹ᶜᶠᶜ(i, j, k, grid)
    return energy_conserving_f_flux_yᶜᶠᶜ(i, j, k, grid, coriolis, U[1]) - oriented_potentials
end

"""
    compute_coriolis_auxiliary_fields!(coriolis, model)

Compute the fields that the Coriolis term reads from the velocities of the current stage, before the momentum tendencies.
"""
compute_coriolis_auxiliary_fields!(coriolis, model) = nothing

function compute_coriolis_auxiliary_fields!(coriolis::OrientedPotentialRotation, model)
    if !isnothing(model.buoyancy) && needs_orientation(coriolis.scheme.schedule, model)
        update_orientation!(coriolis, model)
    else
        adjust_orientation!(coriolis, model.clock)
    end

    grid = model.grid
    arch = architecture(grid)
    u, v, _ = model.velocities
    (; pressure, streamfunction, weights, workspace) = coriolis.scheme
    (; circulation, divergence) = workspace

    launch!(arch, grid, volume_kernel_parameters(grid),
            _compute_circulation_and_divergence!, circulation, divergence, grid, coriolis, u, v)

    # The momentum tendencies read Π on 0:Nx, 0:Ny and Ψ on 1:Nx+1, 1:Ny+1
    launch!(arch, grid, horizontally_extended_interior_kernel_parameters(grid),
            _compute_oriented_potentials!, pressure, streamfunction, grid, coriolis, weights, circulation, divergence)

    return nothing
end

# The state can be set until the first time step, so that the orientation is computed at every stage of iteration 0
needs_orientation(::Nothing, model) = false
needs_orientation(schedule,  model) = model.clock.iteration == 0 ? initialize!(schedule, model) : schedule(model)

#####
##### Transports Γ and 𝒟
#####

# A corner whose four cells are all active
@inline active_corner(i, j, k, grid) = !peripheral_node(i, j, k, grid, face, face, center)

@inline masked_Ax_vᶜᶠᶜ(i, j, k, grid, v) = Ax_qᶜᶠᶜ(i, j, k, grid, v)
@inline masked_Ay_uᶠᶜᶜ(i, j, k, grid, u) = Ay_qᶠᶜᶜ(i, j, k, grid, u)

@inline masked_Ax_vᶜᶠᶜ(i, j, k, grid::IBG, v) = ifelse(immersed_peripheral_node(i, j, k, grid, center, face, center), zero(grid), Ax_qᶜᶠᶜ(i, j, k, grid, v))
@inline masked_Ay_uᶠᶜᶜ(i, j, k, grid::IBG, u) = ifelse(immersed_peripheral_node(i, j, k, grid, face, center, center), zero(grid), Ay_qᶠᶜᶜ(i, j, k, grid, u))

@inline circulationᶠᶠᶜ(i, j, k, grid, u, v) = δxᶠᶠᶜ(i, j, k, grid, masked_Ax_vᶜᶠᶜ, v) - δyᶠᶠᶜ(i, j, k, grid, masked_Ay_uᶠᶜᶜ, u)
@inline  divergenceᶜᶜᶜ(i, j, k, grid, u, v) = δxᶜᶜᶜ(i, j, k, grid, masked_Ax_qᶠᶜᶜ, u) + δyᶜᶜᶜ(i, j, k, grid, masked_Ay_qᶜᶠᶜ, v)

@kernel function _compute_circulation_and_divergence!(fΓ, 𝒟, grid, coriolis, u, v)
    i, j, k = @index(Global, NTuple)
    f  = fᶠᶠᵃ(i, j, k, grid, coriolis)
    Γᵢ = circulationᶠᶠᶜ(i, j, k, grid, u, v) * sqrt(Δz⁻¹ᶠᶠᶜ(i, j, k, grid))
    𝒟ᵢ =  divergenceᶜᶜᶜ(i, j, k, grid, u, v) * sqrt(Δz⁻¹ᶜᶜᶜ(i, j, k, grid))
    @inbounds fΓ[i, j, k] = ifelse(active_corner(i, j, k, grid), f * Γᵢ, zero(grid))
    @inbounds  𝒟[i, j, k] = ifelse(active_cell(i, j, k, grid),       𝒟ᵢ, zero(grid))
end

#####
##### Oriented potentials Π and Ψ, computed every timestep
#####

# D₄, A₄ and E₄ at p = -2, -1, 0, 1: sin³ θ = (3 sin θ - sin 3θ) / 4, cos³ θ = (3 cos θ + cos 3θ) / 4 and
# - sin² θ cos θ = (cos 3θ - cos θ) / 4 at the offsets p + ½
@inline D₄(p) = ifelse( p == -2, 1, ifelse(p == -1, -3, ifelse(p == 0, 3, -1)))
@inline A₄(p) = ifelse((p == -1) | (p == 0), 3, 1)
@inline E₄(p) = ifelse((p == -1) | (p == 0), -1, 1)

# Weight α^pq of the pair made of the center (i, j) and its corner (i + p + ½, j + q + ½)
@inline α(i, j, w, p, q) =
    @inbounds  D₄(p) * (A₄(q) * w.αx[i, j, 1] + E₄(q) * w.tαx[i, j, 1]) +
                       (A₄(p) * w.αy[i, j, 1] + E₄(p) * w.tαy[i, j, 1]) * D₄(q) -
               D₄(p) * D₄(q) * w.αxy[i, j, 1] +
               E₄(p) * E₄(q) * w.αe[i, j, 1]

const stencil_offsets = Tuple((p, q) for p in -2:1, q in -2:1)

# The corner (i + p + ½, j + q + ½) has the indices (i + p + 1, j + q + 1) of a Face field
@kernel function _compute_oriented_potentials!(Π, Ψ, grid, coriolis, weights, fΓ, 𝒟)
    i, j, k = @index(Global, NTuple)
    Πᵢ = Ψᵢ = zero(grid)
    @unroll for (p, q) in stencil_offsets
        Πᵢ += α(i,         j,         weights, p, q) * @inbounds fΓ[i + p + 1, j + q + 1, k]
        Ψᵢ -= α(i - p - 1, j - q - 1, weights, p, q) * @inbounds  𝒟[i - p - 1, j - q - 1, k]
    end
    f = fᶠᶠᵃ(i, j, k, grid, coriolis)
    @inbounds Π[i, j, k] = ifelse(  active_cell(i, j, k, grid),     Πᵢ * sqrt(Δz⁻¹ᶜᶜᶜ(i, j, k, grid)), zero(grid))
    @inbounds Ψ[i, j, k] = ifelse(active_corner(i, j, k, grid), f * Ψᵢ * sqrt(Δz⁻¹ᶠᶠᶜ(i, j, k, grid)), zero(grid))
end

#####
##### Weights, computed only every scheme.schedule
#####

const e★ = let c² = (sqrt(41) - 3) / 16; 1 / (1 - c²)^3 - (1 - c²) / c² end

# g(ρ): largest value over K of cos³(K/2) (1 + ρ² sin²(K/2)), the rotation, in units of f, of the fastest wave along the long side
# of a cell with sides of ratio ρ if the velocity that alternates along that side rotated at f
@inline anisotropic_amplification(ρ²) = ifelse(ρ² <= 3/2, one(ρ²), (3/5)^(3/2) * (ρ² + 1)^2 * sqrt(ρ² + 1) / (5/2 * ρ² * sqrt(ρ²)))

# The spacings can vanish at the poles of the grid, which are on land
@kernel function _compute_weights!(weights, grid, orientation, complete_weights)
    i, j = @index(Global, NTuple)
    Δx   = Δxᶜᶜᶜ(i, j, 1, grid)
    Δy   = Δyᶜᶜᶜ(i, j, 1, grid)
    Δx⁻¹ = Δx⁻¹ᶜᶜᶜ(i, j, 1, grid)
    Δy⁻¹ = Δy⁻¹ᶜᶜᶜ(i, j, 1, grid)

    ρ = max(Δx, Δy) * max(Δx⁻¹, Δy⁻¹)
    g = anisotropic_amplification(ρ^2)
    λ = ρ^2 / g
    tˣ = ifelse(complete_weights, min((Δx * Δy⁻¹)^2 - 3 * one(ρ) / 2, zero(ρ)), zero(ρ))
    tʸ = ifelse(complete_weights, min((Δy * Δx⁻¹)^2 - 3 * one(ρ) / 2, zero(ρ)), zero(ρ))
    inactive = inactive_node(i, j, size(grid, 3), grid, center, center, center)

    @inbounds ςˣ = orientation.x[i, j, 1]
    @inbounds ςʸ = orientation.y[i, j, 1]

    αˣ  = ςˣ * ifelse(Δx > Δy, λ, one(ρ)) / 256ρ
    αʸ  = ςʸ * ifelse(Δy > Δx, λ, one(ρ)) / 256ρ
    αˣʸ = ςˣ * ςʸ / (1 + 1 / ρ^2) / 256ρ
    αᵉ  = - 2 * max(tˣ, tʸ) * convert(typeof(ρ), e★) / 512

    @inbounds begin
        weights.αx[i, j, 1]  = ifelse(inactive, zero(grid), αˣ)
        weights.tαx[i, j, 1] = ifelse(inactive, zero(grid), αˣ * tˣ)
        weights.αy[i, j, 1]  = ifelse(inactive, zero(grid), αʸ)
        weights.tαy[i, j, 1] = ifelse(inactive, zero(grid), αʸ * tʸ)
        weights.αxy[i, j, 1] = ifelse(inactive, zero(grid), αˣʸ)
        weights.αe[i, j, 1]  = ifelse(inactive, zero(grid), αᵉ)
    end
end

function compute_weights!(scheme)
    grid = scheme.pressure.grid
    fill_halo_regions!(scheme.orientation)
    complete_weights = scheme.formulation == :complete_weights
    launch!(architecture(grid), grid, surface_kernel_parameters(grid), _compute_weights!, scheme.weights, grid, scheme.orientation, complete_weights)
    return nothing
end

#####
##### Orientation
#####

# The filtered shear is kept until the next update: its signs are those towards which the orientation moves
function update_orientation!(coriolis, model)
    (; orientation, workspace, filter_width) = coriolis.scheme
    (; shear, starting_orientation, update_time) = workspace

    grid  = model.grid
    arch  = architecture(grid)
    clock = model.clock
    first_update = clock.iteration == 0

    adjust_orientation!(coriolis, clock)
    parent(starting_orientation.x) .= parent(orientation.x)
    parent(starting_orientation.y) .= parent(orientation.y)

    # `orientation` holds the intermediate results of the filter
    launch!(arch, grid, :xy, _compute_thermal_wind_shear!, shear, grid, coriolis, model.buoyancy.formulation, model.tracers)
    filter_shear!(shear, orientation, filter_width)
    update_time[] = clock.time

    # The signs are set at once only while the initial state is set
    first_update && launch!(arch, grid, :xy, _adjust_orientation!, starting_orientation, starting_orientation, shear, grid, coriolis, zero(grid))
    adjust_orientation!(coriolis, clock)

    return nothing
end

function adjust_orientation!(coriolis, clock)
    (; orientation, workspace, adjustment_time) = coriolis.scheme
    (; shear, starting_orientation, update_time) = workspace
    isnothing(update_time[]) && return nothing

    grid = orientation.x.grid
    elapsed = max(0, time_difference_in_seconds(clock.time, update_time[]))
    persistence = convert(eltype(grid), exp(- elapsed / adjustment_time))
    launch!(architecture(grid), grid, :xy, _adjust_orientation!, orientation, starting_orientation, shear, grid, coriolis, persistence)
    compute_weights!(coriolis.scheme)

    return nothing
end

# Centered horizontal derivative of buoyancy along a level, using only active neighbours
@inline function horizontal_buoyancy_gradient(i, j, k, grid, buoyancy, tracers, dir)
    i₊, j₊ = ifelse(dir == 1, i+1, i), ifelse(dir == 2, j+1, j)
    i₋, j₋ = ifelse(dir == 1, i-1, i), ifelse(dir == 2, j-1, j)

    inactive₊ = inactive_node(i₊, j₊, k, grid, center, center, center)
    inactive₋ = inactive_node(i₋, j₋, k, grid, center, center, center)

    b₀ = buoyancy_perturbationᶜᶜᶜ(i,  j,  k, grid, buoyancy, tracers)
    b₊ = buoyancy_perturbationᶜᶜᶜ(i₊, j₊, k, grid, buoyancy, tracers)
    b₋ = buoyancy_perturbationᶜᶜᶜ(i₋, j₋, k, grid, buoyancy, tracers)

    b₊ = ifelse(inactive₊, b₀, b₊)
    b₋ = ifelse(inactive₋, b₀, b₋)

    Δ⁻¹ = ifelse(dir == 1, Δx⁻¹ᶜᶜᶜ(i, j, k, grid), Δy⁻¹ᶜᶜᶜ(i, j, k, grid))
    n = !inactive₊ + !inactive₋

    return ifelse(n > 0, (b₊ - b₋) * Δ⁻¹ / n, zero(b₀))
end

# Thermal-wind shear between the surface and the bottom, times |f|, along x and along y
@kernel function _compute_thermal_wind_shear!(S, grid, coriolis, buoyancy, tracers)
    i, j = @index(Global, NTuple)
    Nz  = size(grid, 3)
    ∂xb = ∂yb = zero(grid)
    for k in 1:Nz
        Δz   = ifelse(active_cell(i, j, k, grid), Δzᶜᶜᶜ(i, j, k, grid), zero(grid))
        ∂xb += Δz * horizontal_buoyancy_gradient(i, j, k, grid, buoyancy, tracers, 1)
        ∂yb += Δz * horizontal_buoyancy_gradient(i, j, k, grid, buoyancy, tracers, 2)
    end
    sᶠ = sign(fᶜᶜᵃ(i, j, Nz, grid, coriolis))
    @inbounds S.x[i, j, 1] = - sᶠ * ∂yb
    @inbounds S.y[i, j, 1] = + sᶠ * ∂xb
end

@inline filtered(q₋, q₀, q₊, a₋, a₀, a₊) = a₀ * (2 * q₀ + a₋ * q₋ + a₊ * q₊) / (2 + a₋ + a₊)

# 1-2-1 filter between columns at the distance (δi, δj), that ignores land
@kernel function _filter_shear!(S′, S, grid, δi, δj)
    i, j = @index(Global, NTuple)
    i₋, i₊, j₋, j₊ = i - δi, i + δi, j - δj, j + δj
    Nz = size(grid, 3)
    a₋ = active_cell(i₋, j₋, Nz, grid)
    a₀ = active_cell(i,  j,  Nz, grid)
    a₊ = active_cell(i₊, j₊, Nz, grid)
    @inbounds begin
        S′.x[i, j, 1] = filtered(S.x[i₋, j₋, 1], S.x[i, j, 1], S.x[i₊, j₊, 1], a₋, a₀, a₊)
        S′.y[i, j, 1] = filtered(S.y[i₋, j₋, 1], S.y[i, j, 1], S.y[i₊, j₊, 1], a₋, a₀, a₊)
    end
end

# A filter at the distances 1 and 2 adds a variance of 1/2 + 2 cells²
function filter_shear!(S, S′, filter_width)
    grid = S.x.grid
    arch = architecture(grid)
    for _ in 1:ceil(Int, filter_width^2 / (5/2)), s in 1:2
        fill_halo_regions!(S)
        launch!(arch, grid, :xy, _filter_shear!, S′, S, grid, s, 0)
        fill_halo_regions!(S′)
        launch!(arch, grid, :xy, _filter_shear!, S, S′, grid, 0, s)
    end
    return nothing
end

# ς(t) = ς★ + (ς(tᵤ) - ς★) exp(-(t - tᵤ) / τ); without a shear ς★ is the sign of (1, f), which a reflection about the equator preserves
@kernel function _adjust_orientation!(orientation, ςᵘ, S, grid, coriolis, persistence)
    i, j = @index(Global, NTuple)
    sᶠ = copysign(one(grid), fᶜᶜᵃ(i, j, size(grid, 3), grid, coriolis))
    @inbounds ς★ˣ = copysign(one(grid), S.x[i, j, 1])
    @inbounds ς★ʸ = ifelse(S.y[i, j, 1] == 0, sᶠ, copysign(one(grid), S.y[i, j, 1]))
    @inbounds orientation.x[i, j, 1] = ς★ˣ + (ςᵘ.x[i, j, 1] - ς★ˣ) * persistence
    @inbounds orientation.y[i, j, 1] = ς★ʸ + (ςᵘ.y[i, j, 1] - ς★ʸ) * persistence
end

#####
##### Checkpointing
#####

function Oceananigans.prognostic_state(coriolis::OrientedPotentialRotation)
    (; orientation, workspace, schedule) = coriolis.scheme
    (; shear, starting_orientation, update_time) = workspace
    return Oceananigans.prognostic_state((; orientation, shear, starting_orientation, update_time, schedule))
end

function Oceananigans.restore_prognostic_state!(coriolis::OrientedPotentialRotation, from::NamedTuple)
    (; orientation, workspace, schedule) = coriolis.scheme
    (; shear, starting_orientation, update_time) = workspace
    update_time[] = nothing
    Oceananigans.restore_prognostic_state!((; orientation, shear, starting_orientation, update_time, schedule), from)
    compute_weights!(coriolis.scheme)
    return coriolis
end
