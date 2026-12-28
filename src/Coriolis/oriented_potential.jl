using KernelAbstractions: @kernel, @index
using KernelAbstractions.Extras.LoopInfo: @unroll
using Oceananigans: initialize!
using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: FieldBoundaryConditions, fill_halo_regions!, regularize_field_boundary_conditions
using Oceananigans.BuoyancyFormulations: buoyancy_perturbationᶜᶜᶜ
using Oceananigans.Fields: Field, set!
using Oceananigans.Grids: active_cell, inactive_node, peripheral_node, halo_size, topology, Flat,
                          surface_kernel_parameters, volume_kernel_parameters, horizontally_extended_surface_kernel_parameters
using Oceananigans.Operators: δxᶜᶜᶜ, δyᶜᶜᶜ, δxᶠᶠᶜ, δyᶠᶠᶜ, δxᶠᶜᶜ, δyᶠᶜᶜ, δxᶜᶠᶜ, δyᶜᶠᶜ, Ax_qᶜᶠᶜ, Ay_qᶠᶜᶜ,
                              Δxᶜᶜᶜ, Δyᶜᶜᶜ, Δzᶜᶜᶜ, Δx⁻¹ᶜᶜᶜ, Δy⁻¹ᶜᶜᶜ, Δz⁻¹ᶜᶜᶜ, Δz⁻¹ᶠᶠᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶠᶜᶜ, Δx⁻¹ᶜᶠᶜ, Δy⁻¹ᶜᶠᶜ
using Oceananigans.Units: day
using Oceananigans.Utils: launch!, TimeInterval, time_difference_in_seconds

struct OrientedPotential{P, S, O, W, C, T, F, A, M}
    pressure        :: P
    streamfunction  :: S
    orientation     :: O
    weights         :: W
    workspace       :: C
    schedule        :: T
    filter_width    :: F
    adjustment_time :: A
    formulation     :: M
end

# TODO: complete the reference (authors, volume, DOI) once the paper is submitted
"""
$(SIGNATURES)

Energy-conserving Coriolis scheme for the C grid that also rotates grid-scale velocities.

On the C grid, the Coriolis term at a velocity point uses the average of the four surrounding values of the other velocity
component, as in `EnergyConserving`. This average vanishes for velocities that alternate in sign from cell to cell:
`v = (-1)ⁱ`, `u = (-1)ʲ`, and the checkerboard `(-1)ⁱ⁺ʲ` of either component. These null modes feel no Coriolis force at any
resolution. Those without divergence do not change the pressure either, so that in the linear equations they
remain steady without a pressure gradient that balances them.

In the continuous equations, a nondivergent velocity with horizontal wavenumber `κ` and no initial pressure anomaly adjusts to
geostrophic balance: a fraction `κ²R² / (1 + κ²R²)` of it remains, balanced by pressure, and the rest oscillates as inertia-gravity
waves. Here `R` is the deformation radius of the vertical mode of the velocity, about `N H / (n π |f|)` for mode `n ≥ 1` in a
depth `H` with uniform stratification `N`. There is therefore no single deformation radius to resolve: at the grid scale,
`κ = π / Δ`, the steady null modes are nearly correct for vertical modes with `R` much larger than the spacing `Δ`, and
spurious for those with `R` smaller than about `Δ / π`.

`OrientedPotential` adds to the four-point averages `v̄` and `ū` the gradient of a Coriolis pressure `Π` and the rotated
gradient of a Coriolis streamfunction `Ψ`:

    x-component:  - f v̄ - (∂x Π - ∂y Ψ)
    y-component:  + f ū - (∂y Π + ∂x Ψ)

`Π` is a weighted sum of `f` times the circulation around the 16 nearest cell corners.
`Ψ` is `f` times a weighted sum of the divergence in the 16 nearest cells.
The weights are built from third differences, `(1, -3, 3, -1)`, so that the potentials act
mostly at the grid scale. Both potentials use the same weights with opposite signs, so that together they do no work. The scheme
is also consistent with the potential vorticity (Silvestri et al., 2026).

On a uniform grid with square cells and constant `f`, the Coriolis term rotates the null modes at `f`, and all other waves at
no more than `f` and, with `:complete_weights`, no less than `0.61f`. The difference from the four-point average decreases as
`(Δ / λ)⁵` for a wavelength `λ` much longer than `Δ`. The scheme does not depend on the deformation radius: it acts on
grid-scale velocities in every simulation.

A third difference changes sign when its direction is reversed, so the weights need an orientation: a pair of signs `(ςˣ, ςʸ)` in
each column, given by the direction of the thermal-wind shear between the surface and the bottom. In a single layer with
constant `f`, the orientation does not change the frequency of the waves. In a stratified flow with vertical shear, the
oriented potentials change the energy that balanced grid-scale waves exchange with the mean flow, and the orientation sets the
sign of this change. With the signs used here and a shear of uniform direction, the change is a loss for waves whose amplitude
increases towards the surface, and a gain for waves whose amplitude increases towards the bottom. The signs are the same at
all depths, so that over a flat bottom the Coriolis term does not exchange energy between vertical modes.

The orientation follows the shear as the flow evolves: new signs are computed on a `schedule`, and the orientation relaxes
towards them.

Keyword arguments
=================

- `formulation`: weights of the potentials. `:simplified` uses the profile `(1, 3, 3, 1)` in the direction perpendicular to
  the third difference. `:complete_weights` uses a profile that depends on the aspect ratio of the cell, and adds a symmetric
  part to the weights of nearly square cells. Default: `:complete_weights`.
- `schedule`: when to compute the new signs towards which the orientation relaxes. A clock in dates needs a `TimeInterval` of
  a `Dates.Period`. With `schedule = nothing` the orientation is not updated. Default: `TimeInterval(1day)`.
- `filter_width`: standard deviation, in cells, of the horizontal filter applied to the shear before its signs are computed.
  Default: 6.
- `adjustment_time`: e-folding time, in seconds, of the relaxation of the orientation towards new signs. Default: `5day`.

The oriented potentials are computed by a `HydrostaticFreeSurfaceModel`. The grid must have two horizontal directions and halos
of at least three cells along them.

References
==========

Silvestri, S., et al. (2026). Oriented potentials: an energy-conserving C-grid Coriolis operator free of null modes. Submitted to the
Journal of Advances in Modeling Earth Systems.
"""
function OrientedPotential(grid; formulation = :complete_weights, schedule = TimeInterval(1day), filter_width = 6, adjustment_time = 5day)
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
$(TYPEDSIGNATURES)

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
    launch!(arch, grid, horizontally_extended_surface_kernel_parameters(grid),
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

# D₄ (1, -3, 3, -1), A₄ (1, 3, 3, 1) and E₄ (1, -1, -1, 1) at p = -2, -1, 0, 1
@inline D₄(p) = ifelse( p == -2, 1, ifelse(p == -1, -3, ifelse(p == 0, 3, -1)))
@inline A₄(p) = ifelse((p == -1) | (p == 0), 3, 1)
@inline E₄(p) = ifelse((p == -1) | (p == 0), -1, 1)

# Weight α^pq of the pair made of the center (i, j) and its corner (i + p + ½, j + q + ½)
@inline α(i, j, w, p, q) =
    @inbounds  D₄(p) * (A₄(q) * w.αx[i, j, 1] + E₄(q) * w.tαx[i, j, 1]) +
               D₄(q) * (A₄(p) * w.αy[i, j, 1] + E₄(p) * w.tαy[i, j, 1]) -
               D₄(p) * D₄(q) * w.αxy[i, j, 1] +
               E₄(p) * E₄(q) * w.αe[i, j, 1]

const stencil_offsets = Tuple((p, q) for p in -2:1, q in -2:1)

# The corner (i + p + ½, j + q + ½) has the indices (i + p + 1, j + q + 1) of a Face field.
# Each thread computes a column: the weights do not change along it
@kernel function _compute_oriented_potentials!(Π, Ψ, grid, coriolis, weights, fΓ, 𝒟)
    i, j = @index(Global, NTuple)
    αᶜ = map(@inline(((p, q),) -> α(i,         j,         weights, p, q)), stencil_offsets)
    αᶠ = map(@inline(((p, q),) -> α(i - p - 1, j - q - 1, weights, p, q)), stencil_offsets)
    for k in 1:size(grid, 3)
        Πᵢ = Ψᵢ = zero(grid)
        @unroll for s in 1:16
            p, q = stencil_offsets[s]
            Πᵢ += αᶜ[s] * @inbounds fΓ[i + p + 1, j + q + 1, k]
            Ψᵢ -= αᶠ[s] * @inbounds  𝒟[i - p - 1, j - q - 1, k]
        end
        f = fᶠᶠᵃ(i, j, k, grid, coriolis)
        @inbounds Π[i, j, k] = ifelse(  active_cell(i, j, k, grid),     Πᵢ * sqrt(Δz⁻¹ᶜᶜᶜ(i, j, k, grid)), zero(grid))
        @inbounds Ψ[i, j, k] = ifelse(active_corner(i, j, k, grid), f * Ψᵢ * sqrt(Δz⁻¹ᶠᶠᶜ(i, j, k, grid)), zero(grid))
    end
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

# The signs of the filtered shear, filtered once more so that they change over three cells, are kept until the next update:
# the orientation moves towards them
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

    # `orientation` holds the intermediate results of the filters; one pass at the distances 1 and 2 adds a variance of 1/2 + 2 cells²
    launch!(arch, grid, :xy, _compute_thermal_wind_shear!, shear, grid, coriolis, model.buoyancy.formulation, model.tracers)
    passes = ceil(Int, filter_width^2 / (5/2))
    filter_shear!(shear, orientation, 1:2, passes)
    launch!(arch, grid, :xy, _compute_signs!, shear, grid, coriolis)
    filter_shear!(shear, orientation, 1:1, 1)
    update_time[] = clock.time

    # The signs are set at once only while the initial state is set
    first_update && launch!(arch, grid, :xy, _adjust_orientation!, starting_orientation, starting_orientation, shear, zero(grid))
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
    launch!(architecture(grid), grid, :xy, _adjust_orientation!, orientation, starting_orientation, shear, persistence)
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

function filter_shear!(S, S′, distances, passes)
    grid = S.x.grid
    arch = architecture(grid)
    for _ in 1:passes, s in distances
        fill_halo_regions!(S)
        launch!(arch, grid, :xy, _filter_shear!, S′, S, grid, s, 0)
        fill_halo_regions!(S′)
        launch!(arch, grid, :xy, _filter_shear!, S, S′, grid, 0, s)
    end
    return nothing
end

# Without a shear the signs are those of (1, f), which a reflection about the equator preserves
@kernel function _compute_signs!(S, grid, coriolis)
    i, j = @index(Global, NTuple)
    sᶠ = copysign(one(grid), fᶜᶜᵃ(i, j, size(grid, 3), grid, coriolis))
    @inbounds S.x[i, j, 1] = copysign(one(grid), S.x[i, j, 1])
    @inbounds S.y[i, j, 1] = ifelse(S.y[i, j, 1] == 0, sᶠ, copysign(one(grid), S.y[i, j, 1]))
end

# ς(t) = ς★ + (ς(tᵤ) - ς★) exp(-(t - tᵤ) / τ)
@kernel function _adjust_orientation!(orientation, ςᵘ, S, persistence)
    i, j = @index(Global, NTuple)
    @inbounds ς★ˣ = S.x[i, j, 1]
    @inbounds ς★ʸ = S.y[i, j, 1]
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
