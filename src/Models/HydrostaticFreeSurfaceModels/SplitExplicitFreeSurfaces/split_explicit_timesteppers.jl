using Adapt: Adapt

using Oceananigans: prognostic_state, restore_prognostic_state!

"""
    struct ForwardBackwardScheme

A timestepping scheme used for substepping in the split-explicit free surface solver.

The equations are evolved as follows:
```math
\\begin{gather}
U^{m+1} = U^m - Δτ (∂_x η^m - G^U), \\\\
V^{m+1} = V^m - Δτ (∂_y η^m - G^V), \\\\
η^{m+1} = η^m - Δτ (∂_x U^{m+1} + ∂_y V^{m+1}).
\\end{gather}
```
"""
struct ForwardBackwardScheme end

materialize_timestepper(::ForwardBackwardScheme, grid, args...) = ForwardBackwardScheme()

"""
    struct CoriolisForwardBackwardScheme

A `ForwardBackwardScheme` that also advances the barotropic Coriolis force inside the substeps.

The slow tendencies ``G^U`` and ``G^V`` hold the Coriolis force of the baroclinic reference transports
``U^r`` and ``V^r`` frozen over the whole baroclinic step. This scheme adds the Coriolis force of the
deviation from that reference, alternating the order of the two components (forward-backward in ``f``):
```math
\\begin{gather}
U^{m+1} = U^m - Δτ (g H ∂_x η^m - G^U - f (V^m - V^r)), \\\\
V^{m+1} = V^m - Δτ (g H ∂_y η^m - G^V + f (U^{m+1} - U^r)), \\\\
η^{m+1} = η^m - Δτ (∂_x U^{m+1} + ∂_y V^{m+1}).
\\end{gather}
```
For `QuasiAdamsBashforth2TimeStepper`, ``U^r = (3/2 + χ) U^n - (1/2 + χ) U^{n-1}``; for
`SplitRungeKuttaTimeStepper`, ``U^r`` is the barotropic transport at the start of the stage.
"""
struct CoriolisForwardBackwardScheme{R, P}
    reference_transports :: R
    previous_transports :: P
end

CoriolisForwardBackwardScheme() = CoriolisForwardBackwardScheme(nothing, nothing)

const ForwardBackwardSchemes = Union{ForwardBackwardScheme, CoriolisForwardBackwardScheme}

function materialize_timestepper(::CoriolisForwardBackwardScheme, grid, free_surface, velocities, bcs)
    Uʳ = Field{Face, Center, Nothing}(grid, boundary_conditions = bcs.U)
    Vʳ = Field{Center, Face, Nothing}(grid, boundary_conditions = bcs.V)
    U⁻ = Field{Face, Center, Nothing}(grid, boundary_conditions = bcs.U)
    V⁻ = Field{Center, Face, Nothing}(grid, boundary_conditions = bcs.V)
    return CoriolisForwardBackwardScheme((U = Uʳ, V = Vʳ), (U = U⁻, V = V⁻))
end

Adapt.adapt_structure(to, ts::CoriolisForwardBackwardScheme) =
    CoriolisForwardBackwardScheme(Adapt.adapt(to, ts.reference_transports), nothing)

#####
##### Multi-stage barotropic substep integrators
#####

"""
    struct RungeKutta3Scheme

Low-storage three-stage Runge-Kutta (1/3, 1/2, 1) substep integrator for the split-explicit barotropic mode.
Within each substep the fast oscillator is advanced from the substep-start state (ηⁿ, Uⁿ, Vⁿ):
```math
U^{(m)} = U^n + γ_m (- g H ∂ η^{(m-1)} + G), \\qquad η^{(m)} = η^n - γ_m ∇ ⋅ U^{(m-1)},
```
with ``γ = (Δτ/3, Δτ/2, Δτ)`` and both stage right-hand sides evaluated at the previous stage.
"""
struct RungeKutta3Scheme{H, U, V}
    η¹ :: H
    U¹ :: U
    V¹ :: V
    η² :: H
    U² :: U
    V² :: V
end

RungeKutta3Scheme() = RungeKutta3Scheme(nothing, nothing, nothing, nothing, nothing, nothing)

# Cells of halo eroded per barotropic substep when halos are not filled in between.
@inline stages_per_substep(::ForwardBackwardScheme) = 1
@inline stages_per_substep(::RungeKutta3Scheme)     = 3
@inline stages_per_substep(::CoriolisForwardBackwardScheme) = 2

function materialize_timestepper(::RungeKutta3Scheme, grid, free_surface, velocities, bcs)
    η_bcs = get(bcs, :η, nothing)
    η¹ = free_surface_displacement_field(velocities, free_surface, grid; boundary_conditions = η_bcs)
    η² = free_surface_displacement_field(velocities, free_surface, grid; boundary_conditions = η_bcs)
    U¹ = Field{Face, Center, Nothing}(grid, boundary_conditions = bcs.U)
    V¹ = Field{Center, Face, Nothing}(grid, boundary_conditions = bcs.V)
    U² = Field{Face, Center, Nothing}(grid, boundary_conditions = bcs.U)
    V² = Field{Center, Face, Nothing}(grid, boundary_conditions = bcs.V)
    return RungeKutta3Scheme(η¹, U¹, V¹, η², U², V²)
end

#####
##### Timestepper extrapolations and utils
#####

# A substep integrator may be named rather than instantiated, as `timestepper = :ForwardBackward`.
@inline barotropic_timestepper(name::Symbol) = getglobal(@__MODULE__, Symbol(name, :Scheme))()

materialize_timestepper(name::Symbol, args...) = materialize_timestepper(barotropic_timestepper(name), args...)

@inline stages_per_substep(name::Symbol) = stages_per_substep(barotropic_timestepper(name))

initialize_free_surface_timestepper!(::ForwardBackwardSchemes, args...) = nothing
initialize_free_surface_timestepper!(::RungeKutta3Scheme, args...) = nothing

# The functions `η★` `U★` and `V★` represent the value of free surface, barotropic zonal and meridional velocity at time step m+1/2
@inline U★(i, j, k, grid,  ::Union{ForwardBackwardSchemes, RungeKutta3Scheme}, Uᵐ) = @inbounds Uᵐ[i, j, k]
@inline V★(i, j, k, grid,  ::Union{ForwardBackwardSchemes, RungeKutta3Scheme}, Vᵐ) = @inbounds Vᵐ[i, j, k]
@inline η★(i, j, k, grid,  ::ForwardBackwardSchemes, ηᵐ⁺¹) = @inbounds ηᵐ⁺¹[i, j, k]

@inline cache_previous_free_surface!(::ForwardBackwardSchemes, i, j, k, η)    = nothing
@inline   cache_previous_velocities!(::ForwardBackwardSchemes, i, j, k, U, V) = nothing

#####
##### Adapt
#####

Adapt.adapt_structure(to, ts::RungeKutta3Scheme) =
    RungeKutta3Scheme(Adapt.adapt(to, ts.η¹),
                      Adapt.adapt(to, ts.U¹),
                      Adapt.adapt(to, ts.V¹),
                      Adapt.adapt(to, ts.η²),
                      Adapt.adapt(to, ts.U²),
                      Adapt.adapt(to, ts.V²))

#####
##### Checkpointing
#####

Oceananigans.prognostic_state(::ForwardBackwardScheme) = nothing
Oceananigans.restore_prognostic_state!(restored::ForwardBackwardScheme, ::Nothing) = restored

Oceananigans.prognostic_state(ts::CoriolisForwardBackwardScheme) = (; previous_transports = prognostic_state(ts.previous_transports))

function Oceananigans.restore_prognostic_state!(restored::CoriolisForwardBackwardScheme, from)
    restore_prognostic_state!(restored.previous_transports, from.previous_transports)
    return restored
end

Oceananigans.restore_prognostic_state!(restored::CoriolisForwardBackwardScheme, ::Nothing) = restored
# The Runge-Kutta scratch is rebuilt at every substep.
Oceananigans.prognostic_state(::RungeKutta3Scheme) = nothing
Oceananigans.restore_prognostic_state!(restored::RungeKutta3Scheme, ::Nothing) = restored
