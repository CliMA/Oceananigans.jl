using Adapt: Adapt

using Oceananigans: Oceananigans, prognostic_state, restore_prognostic_state!
using Oceananigans.BoundaryConditions: BoundaryCondition, NormalFlow
using Oceananigans.Fields: TracerFields, XFaceField, YFaceField
using Oceananigans.Grids: Grids, Flat, connected_range, halo_size, on_architecture,
                          with_halo, minimum_xspacing, minimum_yspacing
using Oceananigans.Utils: KernelParameters, prettytime

#####
##### Substepping halo strategies
#####
##### The strategy occupies the first type parameter of `SplitExplicitFreeSurface`.
##### Before materialization the parameter holds the user-provided `extend_halos::Bool`;
##### `materialize_free_surface` resolves it to one of the singleton strategies below
##### based on `extend_halos` and the barotropic boundary conditions.

struct ExtendedHalos end
struct LocalHaloFilling end
struct CompleteHaloFilling end

has_normal_flow(bc) = false
has_normal_flow(bc::BoundaryCondition{<:NormalFlow}) = non_zero_transport(bc.condition)

non_zero_transport(condition)         = true
non_zero_transport(::Nothing)         = false
non_zero_transport(condition::Number) = !iszero(condition)

has_normal_flow(bcs::FieldBoundaryConditions) =
    has_normal_flow(bcs.west)   || has_normal_flow(bcs.east)  ||
    has_normal_flow(bcs.south)  || has_normal_flow(bcs.north) ||
    has_normal_flow(bcs.bottom) || has_normal_flow(bcs.top)

const OpenTopology = Union{TwoSided{Open}, TwoSided{<:Any, Open}}

function substep_halo_filling(extend_halos::Bool, TX, TY, bcs)
    extend_halos || return CompleteHaloFilling()
    open_boundaries = TX() isa OpenTopology || TY() isa OpenTopology || has_normal_flow(bcs.U) || has_normal_flow(bcs.V)
    return open_boundaries ? LocalHaloFilling() : ExtendedHalos()
end

struct SplitExplicitFreeSurface{E, H, U, M, FT, K, S, T, W, B} <: AbstractFreeSurface{H, FT}
    displacement :: H
    barotropic_velocities :: U # A namedtuple with U, V
    filtered_state :: M # A namedtuple with η, U, V averaged throughout the substepping
    gravitational_acceleration :: FT
    kernel_parameters :: K
    substepping :: S  # Either `FixedSubstepNumber` or `FixedTimeStepSize`
    timestepper :: T # Contains all auxiliary field and settings necessary to the particular timestepping
    slow_forcing :: W # How the slow forcing is represented across the barotropic sub-cycle
    boundary_transport :: B # Target transports of the sides with a targeted `GravityWaveRadiation` condition (or `nothing`)

    function SplitExplicitFreeSurface{E}(η::H, u::U, m::M, g::FT, k::K, s::S, t::T, w::W, b::B) where {E, H, U, M, FT, K, S, T, W, B}
        return new{E, H, U, M, FT, K, S, T, W, B}(η, u, m, g, k, s, t, w, b)
    end
end

"""
$(SIGNATURES)

Return a `SplitExplicitFreeSurface` representing an explicit time discretization of
a free surface dynamics with `gravitational_acceleration`. The free surface dynamics are solved by discretizing:
```math
\\begin{gather}
∂_t η = - \\nabla ⋅ U, \\\\
∂_t U = - g H \\nabla η + G^U,
\\end{gather}
```
where ``η`` is the free surface displacement, ``U`` is the barotropic velocity vector, calculated as the vertical integral
of the velocity field ``u`` and ``v``, ``H`` is the column depth, ``G^U`` is the slow forcing calculated as the integral of the
tendency of ``u`` and ``v``, and ``g`` is the gravitational acceleration.

The discretized equations are solved within a baroclinic timestep (``Δt``) by substepping with a ``Δτ < Δt``.
The barotropic velocities are filtered throughout the substepping and, finally, the barotropic mode of the velocities
at the new time step is corrected with the filtered velocities. The complementary filtered transport barotropic velocities,
`Ũ` and `Ṽ`, are used as transport barotropic velocities for tracer advection.

Fields
======

When materialized (see [`materialize_free_surface`](@ref)), a `SplitExplicitFreeSurface` contains the following fields:

- `η`: Free surface displacement field (`ZFaceField` at the top of the grid).

- `barotropic_velocities`: A `NamedTuple` with `U` (zonal) and `V` (meridional) barotropic velocity fields,
  representing the vertically-integrated horizontal velocities. These are `Field{Face, Center, Nothing}` and
  `Field{Center, Face, Nothing}`, respectively.

- `filtered_state`: A `NamedTuple` containing filtered/averaged quantities computed during barotropic substepping:
  * `η̅`: Filtered free surface displacement field.
  * `U̅`, `V̅`: Filtered barotropic velocities.
  * `Ũ`, `Ṽ`: complementary filtered transport barotropic velocities, used as transport barotropic velocities for tracer advection.

- `gravitational_acceleration`: Gravitational acceleration constant (of type `FloatType`).

- `kernel_parameters`: Kernel parameters for subcycling kernel launching. This is `Val(:xy)` when the substeps span
  the interior. When they extend into the halos, it is `surface_kernel_parameters(grid)` for `ExtendedHalos`, and a `KernelParameters` struct with the
  execution ranges for `LocalHaloFilling`.

- `substepping`: Either `FixedSubstepNumber` or `FixedTimeStepSize`, controlling the barotropic substepping
  strategy. `FixedSubstepNumber` uses a fixed number of substeps with fractional step sizes, while
  `FixedTimeStepSize` uses a fixed barotropic time step size based on a CFL condition.

- `timestepper`: Time stepping scheme for barotropic advancement. Only `ForwardBackwardScheme()` is implemented (which
  contains no auxiliary fields).

- `boundary_transport`: `nothing`, a `FreeSurfaceForcingExport` (see `export_free_surface_forcing`), or the
  `target_transport` of each side whose `GravityWaveRadiation` boundary condition carries one. After every substep each
  targeted face, or the sides that share a `NetInflow`, is integrated over its wet columns (and over all ranks) and
  shifted so its transport equals the target.

Keyword Arguments
=================

- `gravitational_acceleration`: the gravitational acceleration (default: `Oceananigans.defaults.gravitational_acceleration`)

- `substeps`: The number of substeps that divide the range `(t, t + 2Δt)`, where `Δt` is the baroclinic
              timestep. Note that some averaging functions do not require substepping until `2Δt`.
              The number of substeps is reduced automatically to the last index of `averaging_kernel`
              for which `averaging_kernel > 0`.

- `cfl`: If set then the number of `substeps` are computed based on the advective timescale imposed from
         the barotropic gravity-wave speed that corresponds to depth `grid.Lz`. If `fixed_Δt` is provided,
         then the number of `substeps` adapts to maintain an exact `cfl`. If not, the effective cfl will
         always be lower than the specified `cfl` provided that the baroclinic time step satisfies
         `Δt_baroclinic < fixed_Δt`.

!!! info "Needed keyword arguments"
    Either `substeps` _or_ `cfl` need to be prescribed.

    When `cfl` is prescribed then `grid` is also required as a positional argument.

- `fixed_Δt`: The maximum baroclinic timestep allowed. If `fixed_Δt` is a `nothing` and a cfl is provided,
              then the number of substeps will be computed on the fly from the baroclinic time step to
              maintain a constant cfl.

- `extend_halos`: If `true` (default), extend the halos in `Connected` directions, up to the smallest local
                  grid size, and substep into them, communicating only when the substeps outnumber the
                  halo cells. If `false`, halos are not extended and
                  `fill_halo_regions!` is called after each individual update of `U` and `η`, including
                  communication (`CompleteHaloFilling`). Note that when the grid has an `Open` side or the barotropic
                  velocities have a non-zero normal flow, the per-substep `fill_halo_regions!` path is selected
                  automatically with `only_local_halos = true` (`LocalHaloFilling`) — `extend_halos = false`
                  is not required for open boundaries.

- `averaging_kernel`: A function of `τ` used to average the barotropic transport `U` and the free surface
                      `η` within the barotropic advancement. `τ` is the fractional substep going from 0 to 2
                      with the baroclinic time step `t + Δt` located at `τ = 1`. The `averaging_kernel`
                      function should be centered at `τ = 1`, that is, ``∑ (aₘ m / M) = 1``, where the
                      the summation occurs for ``m = 1, ..., M_*``. Here, ``m = 0`` and ``m = M`` correspond
                      to the two consecutive baroclinic timesteps between which the barotropic timestepping
                      occurs and ``M_*`` corresponds to the last barotropic time step for which the
                      `averaging_kernel > 0`. Default: `LowDissipationAveragingKernel()`, the averaging kernel
                      of [Shchepetkin and McWilliams (2005)](@cite Shchepetkin2005). The alternatives are
                      `ConstantAveragingKernel()`, `CosineAveragingKernel()` and `OptimizedAsymmetricAveragingKernel()`.

- `timestepper`: Time stepping scheme used for the barotropic advancement. Only one supported:
  * `ForwardBackwardScheme()` (default): `η = f(U)` then `U = f(η)`,

- `export_free_surface_forcing`: If `true`, the free surface forcing `Fη` (e.g. a surface freshwater flux) integrated
                                 over the wet surface is added every time step to the targets of the sides with a
                                 `target_transport`, as outflow split in proportion to their wet lengths, so that the
                                 forcing leaves the domain volume unchanged. Use it only when the targets exclude
                                 the freshwater flux: targets from a parent model or a reanalysis usually balance it
                                 already, and exporting it again drifts `η`. Costs one host copy (and on distributed
                                 grids one all-reduce) per time step. See `FreeSurfaceForcingExport`.
                                 Default: `false`.

References
==========

Shchepetkin, A. F., and McWilliams, J. C. (2005). The regional oceanic modeling system (ROMS): a split-explicit, free-surface, topography-following-coordinate oceanic model. Ocean Modelling, 9(4), 347-404.
"""
function SplitExplicitFreeSurface(grid = nothing;
                                  gravitational_acceleration = Oceananigans.defaults.gravitational_acceleration,
                                  substeps = nothing,
                                  cfl = nothing,
                                  fixed_Δt = nothing,
                                  extend_halos = true,
                                  averaging_kernel = LowDissipationAveragingKernel(),
                                  timestepper = ForwardBackwardScheme(),
                                  slow_forcing = FrozenSlowForcing(),
                                  export_free_surface_forcing = false)

    if !isnothing(grid)
        FT = eltype(grid)
    else
        # This is a fallback and is only used via the outer constructor when no grid is provided; afterwards,
        # when the free surface is materialized via materialize_free_surface, FT becomes eltype(grid).
        FT = Oceananigans.defaults.FloatType
    end

    if isnothing(grid) && !isnothing(cfl) && !isnothing(fixed_Δt)
        throw(ArgumentError(string("The grid is a required positional argument to SplitExplicitFreeSurface when cfl is specified and `fixed_Δt != nothing`.",
                                    "For example, SplitExplicitFreeSurface(grid; fixed_Δt=$(fixed_Δt), cfl=$(cfl), ...)")))
    end

    gravitational_acceleration = convert(FT, gravitational_acceleration)
    substepping = split_explicit_substepping(cfl, substeps, fixed_Δt, grid, averaging_kernel, gravitational_acceleration)

    return SplitExplicitFreeSurface{extend_halos}(nothing,
                                                  nothing,
                                                  nothing,
                                                  gravitational_acceleration,
                                                  nothing,
                                                  substepping,
                                                  timestepper,
                                                  slow_forcing,
                                                  export_free_surface_forcing ? ExportFreeSurfaceForcing() : nothing)
end

# A free surface where halos are explicitly filled at each substep
const FillHaloSplitExplicit = SplitExplicitFreeSurface{<:Union{LocalHaloFilling, CompleteHaloFilling}}

# Substeps between two halo exchanges: a halo of H cells in a Connected direction holds (H - 2) ÷ stages substeps
@inline halo_exchange_interval(::SplitExplicitFreeSurface{CompleteHaloFilling}, grid, Nsubsteps) = 1

function halo_exchange_interval(free_surface, grid, Nsubsteps)
    TX, TY, _ = topology(grid)
    Hx, Hy, _ = halo_size(grid)
    stages = stages_per_substep(free_surface.timestepper)
    return min(TX() isa ConnectedTopology ? (Hx - 2) ÷ stages : Nsubsteps,
               TY() isa ConnectedTopology ? (Hy - 2) ÷ stages : Nsubsteps)
end

# Extended halos start the substeps filled, while `CompleteHaloFilling` exchanges before every substep
@inline exchange_halos(free_surface, substep, exchange_interval) = substep > 1 && (substep - 1) % exchange_interval == 0
@inline exchange_halos(::SplitExplicitFreeSurface{CompleteHaloFilling}, substep, exchange_interval) = true

# Simplest case: we have the substeps and the averaging kernel
function split_explicit_substepping(::Nothing, substeps, fixed_Δt, grid, averaging_kernel, gravitational_acceleration)
    FT = eltype(gravitational_acceleration)
    fractional_step_size, averaging_weights, transport_weights = weights_from_substeps(FT, substeps, averaging_kernel)
    return FixedSubstepNumber(fractional_step_size, averaging_weights, transport_weights)
end

# The substeps are calculated dynamically when a cfl without a fixed_Δt is provided
function split_explicit_substepping(cfl, ::Nothing, ::Nothing, grid, averaging_kernel, gravitational_acceleration)
    cfl = convert(eltype(grid), cfl)
    return FixedTimeStepSize(grid; cfl, averaging_kernel, gravitational_acceleration)
end

# The number of substeps are calculated based on the cfl and the fixed_Δt
function split_explicit_substepping(cfl, ::Nothing, fixed_Δt, grid, averaging_kernel, gravitational_acceleration)
    substepping = split_explicit_substepping(cfl, nothing, nothing, grid, averaging_kernel, gravitational_acceleration)
    substeps    = ceil(Int, 2 * fixed_Δt / substepping.Δt_barotropic)
    substepping = split_explicit_substepping(nothing, substeps, nothing, grid, averaging_kernel, gravitational_acceleration)
    return substepping
end

# Disambiguation for a default `SplitExplicitFreeSurface` constructor
split_explicit_substepping(::Nothing, ::Nothing, ::Nothing, grid, averaging_kernel, gravitational_acceleration) =
    split_explicit_substepping(nothing, MINIMUM_SUBSTEPS, nothing, grid, averaging_kernel, gravitational_acceleration)

# Disambiguation
split_explicit_substepping(::Nothing, ::Nothing, fixed_Δt, grid, averaging_kernel, gravitational_acceleration) =
    split_explicit_substepping(nothing, MINIMUM_SUBSTEPS, fixed_Δt, grid, averaging_kernel, gravitational_acceleration)

Base.@constprop :aggressive function HydrostaticFreeSurfaceModels.hydrostatic_tendency_fields(velocities, free_surface::SplitExplicitFreeSurface, grid, tracer_names, bcs)
    u = XFaceField(grid, boundary_conditions=bcs.u)
    v = YFaceField(grid, boundary_conditions=bcs.v)

    free_surface_grid = free_surface.displacement.grid
    U = Field{Face, Center, Nothing}(free_surface_grid, boundary_conditions=bcs.U)
    V = Field{Center, Face, Nothing}(free_surface_grid, boundary_conditions=bcs.V)

    tracers = TracerFields(tracer_names, grid, bcs)

    return merge((u=u, v=v, U=U, V=V), tracers)
end

const ConnectedTopology = Union{TwoSided{Connected}, TwoSided{<:Any, Connected}}

# Internal function for HydrostaticFreeSurfaceModel
function HydrostaticFreeSurfaceModels.materialize_free_surface(free_surface::SplitExplicitFreeSurface{extend_halos}, velocities, grid, bcs) where {extend_halos}
    TX, TY, _   = topology(grid)
    substepping = free_surface.substepping

    if (TX() isa ConnectedTopology || TY() isa ConnectedTopology) && substepping isa FixedTimeStepSize
        throw(ArgumentError("A variable substepping through a CFL condition is not supported for the `SplitExplicitFreeSurface` on $(summary(grid)). \n
                             Provide a fixed number of substeps through the `substeps` keyword argument as: \n
                             `free_surface = SplitExplicitFreeSurface(grid; substeps = N)` where `N::Int`"))
    end

    strategy = substep_halo_filling(extend_halos, TX, TY, bcs)

    stages = stages_per_substep(free_surface.timestepper)

    maybe_extended_grid = if strategy isa CompleteHaloFilling
        grid
    else
        maybe_extend_halos(TX, TY, grid, substepping; stages)
    end

    # The barotropic fields live on `maybe_extended_grid`, whose halos size the exterior states of their open boundaries
    barotropic_names = filter(∈((:U, :V, :η)), keys(bcs))
    bcs = regularize_field_boundary_conditions(bcs[barotropic_names], maybe_extended_grid, keys(bcs))

    η = free_surface_displacement_field(velocities, free_surface, maybe_extended_grid; boundary_conditions = get(bcs, :η, nothing))
    η̅ = free_surface_displacement_field(velocities, free_surface, maybe_extended_grid)

    gravitational_acceleration = convert(eltype(grid), free_surface.gravitational_acceleration)

    U = Field{Face, Center, Nothing}(maybe_extended_grid, boundary_conditions = bcs.U)
    V = Field{Center, Face, Nothing}(maybe_extended_grid, boundary_conditions = bcs.V)
    U̅ = Field{Face, Center, Nothing}(maybe_extended_grid, boundary_conditions = bcs.U)
    V̅ = Field{Center, Face, Nothing}(maybe_extended_grid, boundary_conditions = bcs.V)
    Ũ = Field{Face, Center, Nothing}(maybe_extended_grid, boundary_conditions = bcs.U)
    Ṽ = Field{Center, Face, Nothing}(maybe_extended_grid, boundary_conditions = bcs.V)

    filtered_state = (η̅ = η̅, U̅ = U̅, V̅ = V̅, Ũ = Ũ, Ṽ = Ṽ)
    barotropic_velocities = (U = U, V = V)
    boundary_transport = materialize_barotropic_boundary_transport(U, V, maybe_extended_grid, free_surface.boundary_transport)

    kernel_parameters = if strategy isa CompleteHaloFilling
        Val(:xy)
    else
        materialize_kernel_parameters(TX, TY, maybe_extended_grid, substepping, strategy)
    end

    timestepper = materialize_timestepper(free_surface.timestepper, maybe_extended_grid, free_surface, velocities, bcs)

    slow_forcing = materialize_slow_forcing(free_surface.slow_forcing, maybe_extended_grid, bcs.U, bcs.V)

    return SplitExplicitFreeSurface{typeof(strategy)}(η,
                                                      barotropic_velocities,
                                                      filtered_state,
                                                      gravitational_acceleration,
                                                      kernel_parameters,
                                                      substepping,
                                                      timestepper,
                                                      slow_forcing,
                                                      boundary_transport)
end

#####
##### GravityWaveRadiation–SurfaceWaveRadiation pairing
#####

function HydrostaticFreeSurfaceModels.default_free_surface_boundary_conditions(free_surface::SplitExplicitFreeSurface, user_boundary_conditions)
    g = free_surface.gravitational_acceleration
    U = get(user_boundary_conditions, :U, nothing)
    V = get(user_boundary_conditions, :V, nothing)
    η = implicit_gravity_wave_companion_boundary_conditions(U, V, g)
    return isnothing(η) ? NamedTuple() : (; η)
end

function implicit_gravity_wave_companion_boundary_conditions(U_bcs, V_bcs, g)
    companion = SurfaceWaveRadiationBoundaryCondition(; gravitational_acceleration = g)
    west  = companion_at_gravity_wave_side(U_bcs, :west,  companion)
    east  = companion_at_gravity_wave_side(U_bcs, :east,  companion)
    south = companion_at_gravity_wave_side(V_bcs, :south, companion)
    north = companion_at_gravity_wave_side(V_bcs, :north, companion)

    # An explicit `nothing` overrides `DefaultBoundaryCondition()` and survives regularization,
    # leaving that side unfilled: pass only the sides that carry a companion.
    sides = (; west, east, south, north)
    companion_sides = NamedTuple(name => bc for (name, bc) in pairs(sides) if !isnothing(bc))

    isempty(companion_sides) && return nothing
    return FieldBoundaryConditions(; companion_sides...)
end

@inline companion_at_gravity_wave_side(::Nothing, side, companion) = nothing
@inline companion_at_gravity_wave_side(bcs, side, companion) = gravity_wave_boundary_condition(getproperty(bcs, side)) ? companion : nothing

""" An internal type for the `SplitExplicitFreeSurface` that allows substepping with
a fixed `Δt_barotropic` based on a CFL condition """
struct FixedTimeStepSize{B, F}
    Δt_barotropic    :: B
    averaging_kernel :: F
end

""" An internal type for the `SplitExplicitFreeSurface` that allows substepping with
a fixed number of substeps with time step size of `fractional_step_size * Δt_baroclinic` """
struct FixedSubstepNumber{B, F}
    fractional_step_size :: B
    averaging_weights    :: F
    transport_weights    :: F
end

Adapt.adapt_structure(to, s::FixedSubstepNumber) = FixedSubstepNumber(s.fractional_step_size, nothing, nothing)

function FixedTimeStepSize(grid;
                           cfl = 0.7,
                           averaging_kernel = LowDissipationAveragingKernel(),
                           gravitational_acceleration = Oceananigans.defaults.gravitational_acceleration)

    FT = eltype(grid)

    Δx⁻² = topology(grid)[1] == Flat ? 0 : 1 / minimum_xspacing(grid)^2
    Δy⁻² = topology(grid)[2] == Flat ? 0 : 1 / minimum_yspacing(grid)^2
    Δs   = sqrt(1 / (Δx⁻² + Δy⁻²))

    wave_speed = sqrt(gravitational_acceleration * grid.Lz)

    Δt_barotropic = convert(FT, cfl * Δs / wave_speed)

    return FixedTimeStepSize(Δt_barotropic, averaging_kernel)
end

Base.summary(s::FixedTimeStepSize)  = string("FixedTimeStepSize($(prettytime(s.Δt_barotropic)))")
Base.summary(s::FixedSubstepNumber) = string("FixedSubstepNumber($(length(s.averaging_weights)))")

Base.summary(sefs::SplitExplicitFreeSurface) = string("SplitExplicitFreeSurface substepping with $(summary(sefs.substepping))")

Base.show(io::IO, sefs::SplitExplicitFreeSurface) = print(io, "$(summary(sefs))\n")

#####
##### Maybe extend halos in Connected topologies
#####

# Extending halos is not allowed with variable time-stepping
maybe_extend_halos(TX, TY, grid, ::FixedTimeStepSize; stages = 1) = grid

# A substep erodes one cell of halo per stage.
function maybe_extend_halos(TX, TY, grid, substepping::FixedSubstepNumber; stages = 1)
    old_halos = halo_size(grid)
    Nsubsteps = length(substepping.averaging_weights)
    step_halo = stages * Nsubsteps + 2

    # Every rank shares the same halo, so it is capped at the smallest local size
    Nx = all_reduce(min, size(grid, 1), architecture(grid))
    Ny = all_reduce(min, size(grid, 2), architecture(grid))

    Hx = TX() isa ConnectedTopology ? min(max(step_halo, old_halos[1]), Nx) : old_halos[1]
    Hy = TY() isa ConnectedTopology ? min(max(step_halo, old_halos[2]), Ny) : old_halos[2]

    new_halos = (Hx, Hy, old_halos[3])

    x_capped = TX() isa ConnectedTopology && Hx < step_halo
    y_capped = TY() isa ConnectedTopology && Hy < step_halo

    if x_capped || y_capped
        exchange_interval = min(TX() isa ConnectedTopology ? (Hx - 2) ÷ stages : Nsubsteps,
                                TY() isa ConnectedTopology ? (Hy - 2) ÷ stages : Nsubsteps)
        Nexchanges = cld(Nsubsteps, exchange_interval) - 1
        @root @info "SplitExplicitFreeSurface: the extended halos $((Hx, Hy)) are capped by the smallest local grid size $((Nx, Ny)), " *
                    "so the $Nsubsteps barotropic substeps fill the halos $Nexchanges more time(s) per time step." maxlog=1
    end

    if new_halos == old_halos
        return grid
    else
        return with_halo(new_halos, grid)
    end
end

materialize_kernel_parameters(TX, TY, grid, ::FixedTimeStepSize, strategy) = Val(:xy)

function materialize_kernel_parameters(TX, TY, grid, ::FixedSubstepNumber, strategy)
    Nx, Ny, _ = size(grid)
    Hx, Hy, _ = halo_size(grid)

    kernel_sizes = map(connected_range, (TX, TY), (Nx, Ny), (Hx, Hy))
    kernel_parameters = materialized_kernel_parameters(strategy, grid, kernel_sizes)

    return kernel_sizes == (1:Nx, 1:Ny) ? Val(:xy) : kernel_parameters
end

materialized_kernel_parameters(::ExtendedHalos,    grid, kernel_sizes) = surface_kernel_parameters(grid)
materialized_kernel_parameters(::LocalHaloFilling, grid, kernel_sizes) = KernelParameters(kernel_sizes...)

# Adapt
Adapt.adapt_structure(to, free_surface::SplitExplicitFreeSurface{extend_halos}) where {extend_halos} =
    SplitExplicitFreeSurface{extend_halos}(Adapt.adapt(to, free_surface.displacement),
                                           Adapt.adapt(to, free_surface.barotropic_velocities),
                                           nothing,
                                           free_surface.gravitational_acceleration,
                                           nothing,
                                           nothing,
                                           nothing,
                                           nothing,
                                           nothing)

on_architecture_properties(to, a) = map(name -> on_architecture(to, getproperty(a, name)), propertynames(a))

Grids.on_architecture(to, fs::SplitExplicitFreeSurface{E}) where E =
    SplitExplicitFreeSurface{E}(on_architecture_properties(to, fs)...)

for Type in (FixedTimeStepSize, FixedSubstepNumber, RungeKutta3Scheme, ProgressiveSlowForcing)
    @eval Grids.on_architecture(to, a::$Type) = $Type(on_architecture_properties(to, a)...)
end

#####
##### Checkpointing
#####

function Oceananigans.prognostic_state(fs::SplitExplicitFreeSurface)
    return (displacement = prognostic_state(fs.displacement),
            barotropic_velocities = prognostic_state(fs.barotropic_velocities),
            timestepper = prognostic_state(fs.timestepper),
            slow_forcing = prognostic_state(fs.slow_forcing))
end

function Oceananigans.restore_prognostic_state!(restored::SplitExplicitFreeSurface, from)
    restore_prognostic_state!(restored.displacement, from.displacement)
    restore_prognostic_state!(restored.barotropic_velocities, from.barotropic_velocities)
    restore_prognostic_state!(restored.timestepper, from.timestepper)
    return restored
end

Oceananigans.restore_prognostic_state!(::SplitExplicitFreeSurface, ::Nothing) = nothing
