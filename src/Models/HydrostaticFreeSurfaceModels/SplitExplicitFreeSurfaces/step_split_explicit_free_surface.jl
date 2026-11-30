using Oceananigans: fields
using Oceananigans.DistributedComputations: maybe_distributed_fill_halo_regions!

@inline build_halo_fill_args(arch, f, grid, args...) = convert_to_device(arch, (f.data, f.boundary_conditions, f.indices, instantiated_location(f), grid, args...))

# Include buffers for distributed grids, unconverted since MPI sends and receives them on the host
@inline function build_halo_fill_args(arch, f, grid::DistributedGrid, args...)
    field_args = convert_to_device(arch, (f.data, f.boundary_conditions, f.indices, instantiated_location(f), grid))
    return (field_args..., f.communication_buffers, convert_to_device(arch, args)...)
end

# Fill-halos counterparts of `∂xᵣTᶠᶜᶠ`, `∂yᵣTᶜᶠᶠ`, `δxTᶜᵃᵃ` and `δyTᵃᶜᵃ`, with the same immersed-boundary masking
@inline masked_∂xᵣᶠᶜᶠ(i, j, k, grid, args...) = ∂xᵣᶠᶜᶠ(i, j, k, grid, args...)
@inline masked_∂yᵣᶜᶠᶠ(i, j, k, grid, args...) = ∂yᵣᶜᶠᶠ(i, j, k, grid, args...)
@inline  masked_δxᶜᵃᵃ(i, j, k, grid, args...) =  δxᶜᵃᵃ(i, j, k, grid, args...)
@inline  masked_δyᵃᶜᵃ(i, j, k, grid, args...) =  δyᵃᶜᵃ(i, j, k, grid, args...)

@inline masked_∂xᵣᶠᶜᶠ(i, j, k, ibg::IBG, args...) = ifelse(inactive_node(i, j, k, ibg, Center(), Center(), Face()) | inactive_node(i-1, j, k, ibg, Center(), Center(), Face()), zero(ibg), ∂xᵣᶠᶜᶠ(i, j, k, ibg.underlying_grid, args...))
@inline masked_∂yᵣᶜᶠᶠ(i, j, k, ibg::IBG, args...) = ifelse(inactive_node(i, j, k, ibg, Center(), Center(), Face()) | inactive_node(i, j-1, k, ibg, Center(), Center(), Face()), zero(ibg), ∂yᵣᶜᶠᶠ(i, j, k, ibg.underlying_grid, args...))
@inline  masked_δxᶜᵃᵃ(i, j, k, ibg::IBG, args...) = δxᶜᵃᵃ(i, j, k, ibg.underlying_grid, conditional_uᶠᶜᶜ, args...)
@inline  masked_δyᵃᶜᵃ(i, j, k, ibg::IBG, args...) = δyᵃᶜᵃ(i, j, k, ibg.underlying_grid, conditional_vᶜᶠᶜ, args...)

# Selection between topology-aware and non-aware operators depending on
# whether we fill halos or not in between substeps.
#
# filled_halos = Val(false): halos are NOT filled each substep (extend_halos mode).
#   → Use topology-aware operators because halo data goes stale after the first substep.
#
# filled_halos = Val(true): halos ARE filled each substep (fill_halos mode).
#   → Use non-topology-aware operators because halo data is always fresh.
@inline x_derivative_operator(::Val{false}) = ∂xᵣTᶠᶜᶠ
@inline x_derivative_operator(::Val{true})  = masked_∂xᵣᶠᶜᶠ
@inline y_derivative_operator(::Val{false}) = ∂yᵣTᶜᶠᶠ
@inline y_derivative_operator(::Val{true})  = masked_∂yᵣᶜᶠᶠ

@inline x_difference_operator(::Val{false}) = δxTᶜᵃᵃ
@inline x_difference_operator(::Val{true})  = masked_δxᶜᵃᵃ
@inline y_difference_operator(::Val{false}) = δyTᵃᶜᵃ
@inline y_difference_operator(::Val{true})  = masked_δyᵃᶜᵃ

@inline x_column_depth(i, j, k, grid, ::Val{false}, η) = column_depthTᶠᶜᵃ(i, j, k, grid, η)
@inline x_column_depth(i, j, k, grid, ::Val{true},  η) =  column_depthᶠᶜᵃ(i, j, k, grid, η)
@inline y_column_depth(i, j, k, grid, ::Val{false}, η) = column_depthTᶜᶠᵃ(i, j, k, grid, η)
@inline y_column_depth(i, j, k, grid, ::Val{true},  η) =  column_depthᶜᶠᵃ(i, j, k, grid, η)

# Evolution Kernels
#
# ∂t(η) = - ∇⋅U
# ∂t(U) = - gH∇η + f
#
# The free surface field η and its average η̄ are located on `Face`s at the surface (grid.Nz +1). All other intermediate
# variables (U, V, Ū, V̄) are barotropic fields (`ReducedField`) for which a k index is not defined.
@kernel function _split_explicit_barotropic_velocity!(averaging_weight, sᵐ, grid, filled_halos, Δτ, η, U, V, Gᵁ, Gⱽ, Gᵁᶜ, Gⱽᶜ, w, g, U̅, V̅, timestepper)
    i, j = @index(Global, NTuple)
    k_top = grid.Nz+1

    cache_previous_velocities!(timestepper, i, j, 1, U, V)

    Hᶠᶜ = x_column_depth(i, j, k_top, grid, filled_halos, η) # topology-aware column
    Hᶜᶠ = y_column_depth(i, j, k_top, grid, filled_halos, η) # topology-aware column
    ∂xᵣ = x_derivative_operator(filled_halos)
    ∂yᵣ = y_derivative_operator(filled_halos)

    # With the frozen forcing this dispatches back to a plain `Gᵁ[i, j, 1]` load.
    Gᵁˢ = slow_forcing(i, j, Gᵁ, Gᵁᶜ, w, sᵐ)
    Gⱽˢ = slow_forcing(i, j, Gⱽ, Gⱽᶜ, w, sᵐ)

    # ∂τ(U) = - ∇η + G, using ∂xᵣT/∂yᵣT (derivatives at constant r) since η lives on the surface and has
    # no vertical structure.
    @inbounds begin
        Uᵐ⁺¹ = U[i, j, 1] + Δτ * (- g * Hᶠᶜ * ∂xᵣ(i, j, k_top, grid, η★, timestepper, η) + Gᵁˢ)
        Vᵐ⁺¹ = V[i, j, 1] + Δτ * (- g * Hᶜᶠ * ∂yᵣ(i, j, k_top, grid, η★, timestepper, η) + Gⱽˢ)

        U[i, j, 1] = Uᵐ⁺¹
        V[i, j, 1] = Vᵐ⁺¹

        # Time-averaging the barotropic velocity
        U̅[i, j, 1] += averaging_weight * Uᵐ⁺¹
        V̅[i, j, 1] += averaging_weight * Vᵐ⁺¹
    end
end

@kernel function _split_explicit_free_surface!(averaging_weight, transport_weight, grid, filled_halos, Δτ, η, U, V, F, clock, η̅, Ũ, Ṽ, timestepper)
    i, j = @index(Global, NTuple)
    k_top = grid.Nz+1

    cache_previous_free_surface!(timestepper, i, j, k_top, η)

    δx = x_difference_operator(filled_halos)
    δy = y_difference_operator(filled_halos)

    δh_U = (δx(i, j, grid.Nz, grid, Δy_qᶠᶜᶠ, U★, timestepper, U) +
            δy(i, j, grid.Nz, grid, Δx_qᶜᶠᶠ, V★, timestepper, V)) * Az⁻¹ᶜᶜᶠ(i, j, k_top, grid)

    @inbounds begin
        Fᵐ⁺¹ = F(i, j, k_top, grid, clock, (; η, U, V))
        ηᵐ⁺¹ = η[i, j, k_top] + Δτ * (Fᵐ⁺¹ - δh_U)
        η[i, j, k_top] = ηᵐ⁺¹

        # Time-averaging η and the transport U★/V★ that advanced it, which is what constancy needs.
        η̅[i, j, k_top] += averaging_weight * ηᵐ⁺¹
        Ũ[i, j, 1]     += transport_weight * U★(i, j, 1, grid, timestepper, U)
        Ṽ[i, j, 1]     += transport_weight * V★(i, j, 1, grid, timestepper, V)
    end

    TX, TY, _ = topology(grid)
    Nx, Ny, _ = size(grid)
    accumulate_edge_U_transport!(TX(), i, j, Nx, transport_weight, Ũ, timestepper, grid, U)
    accumulate_edge_V_transport!(TY(), i, j, Ny, transport_weight, Ṽ, timestepper, grid, V)
end

# Fallback...
@inline accumulate_edge_U_transport!(TX, i, j, args...) = nothing
@inline accumulate_edge_V_transport!(TY, i, j, args...) = nothing

@inline function accumulate_edge_U_transport!(::TwoSided{<:Any, Open}, i, j, Nx, transport_weight, Ũ, timestepper, grid, U)
    if i == Nx
        @inbounds Ũ[i+1, j, 1] += transport_weight * U★(i+1, j, 1, grid, timestepper, U)
    end
    return nothing
end

@inline function accumulate_edge_V_transport!(::TwoSided{<:Any, Open}, i, j, Ny, transport_weight, Ṽ, timestepper, grid, V)
    if j == Ny
        @inbounds Ṽ[i, j+1, 1] += transport_weight * V★(i, j+1, 1, grid, timestepper, V)
    end
    return nothing
end

#####
##### Multi-stage substep kernel (RungeKutta3Scheme)
#####
##### Each barotropic substep runs three RK stages from the substep-start state (ηⁿ, Uⁿ, Vⁿ). Free surface and
##### velocity commute within a stage, since both depend only on the previous-stage state, so one kernel does
##### both; the previous stage needs its own buffer to keep the δx stencil from racing on the live fields.
##### The averages (η̅, U̅, V̅, Ũ, Ṽ) accumulate only on the final stage, which is what preserves constancy.
#####
##### One kernel per position in the stage sequence, so that each reads and writes exactly what it needs: the
##### opening stage reads the substep-start state as its previous stage, the closing stage writes back into it
##### and carries the averages, and the stages in between carry neither.

# The state triples travel as tuples: `isregional` recurses element by element over the argument list and
# stops inferring on a long one.

# ∂τ(U) = - gH ∇η + G and ∂τ(η) = - ∇⋅U, both evaluated at `previous_state` and applied from `substep_state`.
@inline function barotropic_stage_tendencies(i, j, grid, filled_halos, ηᵖ, Uᵖ, Vᵖ, slow_forcings, g, F, clock, sᵐ)
    k_top = grid.Nz + 1

    Gᵁ, Gⱽ, Gᵁᶜ, Gⱽᶜ, w = slow_forcings

    Hᶠᶜ = x_column_depth(i, j, k_top, grid, filled_halos, ηᵖ)
    Hᶜᶠ = y_column_depth(i, j, k_top, grid, filled_halos, ηᵖ)
    ∂xᵣ = x_derivative_operator(filled_halos)
    ∂yᵣ = y_derivative_operator(filled_halos)
    δx  = x_difference_operator(filled_halos)
    δy  = y_difference_operator(filled_halos)

    # With the frozen forcing this dispatches back to a plain `Gᵁ[i, j, 1]` load.
    Gᵁˢ = slow_forcing(i, j, Gᵁ, Gᵁᶜ, w, sᵐ)
    Gⱽˢ = slow_forcing(i, j, Gⱽ, Gⱽᶜ, w, sᵐ)

    δh_U = (δx(i, j, grid.Nz, grid, Δy_qᶠᶜᶠ, Uᵖ) + 
            δy(i, j, grid.Nz, grid, Δx_qᶜᶠᶠ, Vᵖ)) * Az⁻¹ᶜᶜᶠ(i, j, k_top, grid)

    Gη = F(i, j, k_top, grid, clock, (; η = ηᵖ, U = Uᵖ, V = Vᵖ)) - δh_U
    GU = - g * Hᶠᶜ * ∂xᵣ(i, j, k_top, grid, ηᵖ) + Gᵁˢ
    GV = - g * Hᶜᶠ * ∂yᵣ(i, j, k_top, grid, ηᵖ) + Gⱽˢ

    return Gη, GU, GV
end

# Opening stage: the previous stage *is* the substep-start state, so one state triple travels instead of two.
@kernel function _first_barotropic_stage!(sᵐ, Δτ, grid, filled_halos, substep_state, stage_state, slow_forcings, g, F, clock)

    i, j = @index(Global, NTuple)
    k_top = grid.Nz + 1

    ηⁿ, Uⁿ, Vⁿ = substep_state
    η,  U,  V  = stage_state

    Gη, GU, GV = barotropic_stage_tendencies(i, j, grid, filled_halos, ηⁿ, Uⁿ, Vⁿ, slow_forcings, g, F, clock, sᵐ)

    @inbounds begin
        η[i, j, k_top] = ηⁿ[i, j, k_top] + Δτ * Gη
        U[i, j, 1]     = Uⁿ[i, j, 1]     + Δτ * GU
        V[i, j, 1]     = Vⁿ[i, j, 1]     + Δτ * GV
    end
end

# Intermediate stages: no average accumulates here, so the filtered state does not travel.
@kernel function _barotropic_stage!(sᵐ, Δτ, grid, filled_halos, substep_state, previous_state, stage_state, slow_forcings, g, F, clock)

    i, j = @index(Global, NTuple)
    k_top = grid.Nz + 1

    ηⁿ, Uⁿ, Vⁿ = substep_state
    ηᵖ, Uᵖ, Vᵖ = previous_state
    η,  U,  V  = stage_state

    Gη, GU, GV = barotropic_stage_tendencies(i, j, grid, filled_halos, ηᵖ, Uᵖ, Vᵖ, slow_forcings, g, F, clock, sᵐ)

    @inbounds begin
        η[i, j, k_top] = ηⁿ[i, j, k_top] + Δτ * Gη
        U[i, j, 1]     = Uⁿ[i, j, 1]     + Δτ * GU
        V[i, j, 1]     = Vⁿ[i, j, 1]     + Δτ * GV
    end
end

# Closing stage: it writes back into the substep-start state, and it alone feeds the time averages.
@kernel function _final_barotropic_stage!(averaging_weight, transport_weight, sᵐ, Δτ, grid, filled_halos, substep_state, previous_state, slow_forcings, g, F, clock, averages)

    i, j = @index(Global, NTuple)
    k_top = grid.Nz + 1

    η, U, V = substep_state
    ηᵖ, Uᵖ, Vᵖ = previous_state
    η̅, U̅, V̅, Ũ, Ṽ = averages

    Gη, GU, GV = barotropic_stage_tendencies(i, j, grid, filled_halos, ηᵖ, Uᵖ, Vᵖ, slow_forcings, g, F, clock, sᵐ)

    @inbounds begin
        ηⁿ⁺¹ = η[i, j, k_top] + Δτ * Gη
        Uⁿ⁺¹ = U[i, j, 1]     + Δτ * GU
        Vⁿ⁺¹ = V[i, j, 1]     + Δτ * GV

        η[i, j, k_top] = ηⁿ⁺¹
        U[i, j, 1]     = Uⁿ⁺¹
        V[i, j, 1]     = Vⁿ⁺¹

        η̅[i, j, k_top] += averaging_weight * ηⁿ⁺¹
        U̅[i, j, 1]     += averaging_weight * Uⁿ⁺¹
        V̅[i, j, 1]     += averaging_weight * Vⁿ⁺¹

        # The transport in the tracer-continuity average is the flux that advanced η, i.e. the previous stage.
        Ũ[i, j, 1] += transport_weight * Uᵖ[i, j, 1]
        Ṽ[i, j, 1] += transport_weight * Vᵖ[i, j, 1]
    end

    TX, TY, _ = topology(grid)
    Nx, Ny, _ = size(grid)
    accumulate_edge_U_transport!(TX(), i, j, Nx, transport_weight, Ũ, RungeKutta3Scheme(), grid, Uᵖ)
    accumulate_edge_V_transport!(TY(), i, j, Ny, transport_weight, Ṽ, RungeKutta3Scheme(), grid, Vᵖ)
end

# Change name
const FNS = FixedSubstepNumber
const FTS = FixedTimeStepSize

# Since weights can be negative in the first few substeps (as in the default averaging kernel), we set a minimum number
# of substeps to execute to avoid numerical issues.
const MINIMUM_SUBSTEPS = 5

@inline calculate_substeps(substepping::FNS, Δt=nothing) = length(substepping.averaging_weights)
@inline calculate_substeps(substepping::FTS, Δt) = max(MINIMUM_SUBSTEPS, ceil(Int, 2 * Δt / substepping.Δt_barotropic))

@inline calculate_adaptive_settings(substepping::FNS, substeps) = substepping.fractional_step_size, substepping.averaging_weights, substepping.transport_weights
@inline calculate_adaptive_settings(substepping::FTS, substeps) = weights_from_substeps(eltype(substepping.Δt_barotropic), substeps, substepping.averaging_kernel)

#####
##### Halo filling in between barotropic kernels
#####
##### `ExtendedHalos` substeps into the halo rather than filling it, so its argument groups are empty.

@inline fill_barotropic_halos!(arch, substep_clock, ::Tuple{}, halo_exchange) = nothing

# The halo arguments are built once per barotropic step and close with the reference fields.
@inline function fill_barotropic_halos!(arch, substep_clock, halo_args::Tuple, halo_exchange)
    field_args = first(halo_args)
    maybe_distributed_fill_halo_regions!(arch, Base.front(field_args)..., substep_clock, last(field_args); only_local_halos = !halo_exchange)
    return fill_barotropic_halos!(arch, substep_clock, Base.tail(halo_args), halo_exchange)
end

@inline exchange_extended_halos!(free_surface, halo_exchange) = nothing

function exchange_extended_halos!(free_surface::SplitExplicitFreeSurface{ExtendedHalos}, halo_exchange)
    U, V = free_surface.barotropic_velocities
    halo_exchange && fill_halo_regions!((U, V, free_surface.displacement))
    return nothing
end

# A substep clock with a smaller Δτ that advances through the substeps, for time-dependent boundary conditions.
@inline barotropic_substep_clock(clock, start_time, substep, Δτᴮ) =
    (; time = add_time_interval(start_time, Δτᴮ, substep - 1), iteration = clock.iteration, stage = 0, last_stage_Δt = Δτᴮ)

@inline barotropic_halo_arguments(::SplitExplicitFreeSurface{ExtendedHalos}, arch, grid, ref_fields, ::Tuple)   = ()
@inline barotropic_halo_arguments(::FillHaloSplitExplicit,                   arch, grid, ref_fields, ::Tuple{}) = ()

@inline function barotropic_halo_arguments(free_surface::FillHaloSplitExplicit, arch, grid, ref_fields, fields_to_fill::Tuple)
    @apply_regionally halo_args = build_halo_fill_args(arch, first(fields_to_fill), grid, ref_fields)
    remaining = barotropic_halo_arguments(free_surface, arch, grid, ref_fields, Base.tail(fields_to_fill))
    return (halo_args, remaining...)
end

# `filled_halos` selects the topology-aware operators when the halos go stale in between kernels.
@inline substep_filled_halos(::SplitExplicitFreeSurface{ExtendedHalos}) = Val(false)
@inline substep_filled_halos(::FillHaloSplitExplicit)                   = Val(true)

#####
##### Barotropic substeppers
#####
##### A substepper collects, once per baroclinic step, everything that does not change from substep to substep.
##### We perform ~50 substeps of ~100 very small kernels, whose latency is dominated by argument conversion.

# One method per leading-scalar count: a `weights...` vararg splats through a dynamic call and boxes the whole argument list on every launch.
@inline apply_barotropic_kernel!(kernel, args, w₁)         = kernel(w₁, args...)
@inline apply_barotropic_kernel!(kernel, args, w₁, w₂)     = kernel(w₁, w₂, args...)
@inline apply_barotropic_kernel!(kernel, args, w₁, w₂, w₃) = kernel(w₁, w₂, w₃, args...)

function barotropic_substepper(timestepper::ForwardBackwardScheme, free_surface, arch, grid, parameters, substep_arguments)

    η       = free_surface.displacement
    U, V    = free_surface.barotropic_velocities
    state   = free_surface.filtered_state
    η̅, U̅, V̅ = state.η̅, state.U̅, state.V̅
    Ũ, Ṽ    = state.Ũ, state.Ṽ

    (; Δτᴮ, clock, F, g, GUⁿ, GVⁿ, Gᵁᶜ, Gⱽᶜ, w) = substep_arguments

    filled_halos = substep_filled_halos(free_surface)

    @apply_regionally workspec = Utils.possibly_load_active_cells_map(grid, parameters, false)
    @apply_regionally velocity_kernel!, _     = configure_kernel(arch, grid, workspec, _split_explicit_barotropic_velocity!)
    @apply_regionally free_surface_kernel!, _ = configure_kernel(arch, grid, workspec, _split_explicit_free_surface!)

    U_args = (grid, filled_halos, Δτᴮ, η, U, V, GUⁿ, GVⁿ, Gᵁᶜ, Gⱽᶜ, w, g, U̅, V̅, timestepper)
    η_args = (grid, filled_halos, Δτᴮ, η, U, V, F, clock, η̅, Ũ, Ṽ, timestepper)

    @apply_regionally converted_U_args = convert_to_device(arch, U_args)
    @apply_regionally converted_η_args = convert_to_device(arch, η_args)

    barotropic_model_fields = (; U, V, η)

    velocity_halos     = barotropic_halo_arguments(free_surface, arch, grid, barotropic_model_fields, (U, V))
    free_surface_halos = barotropic_halo_arguments(free_surface, arch, grid, barotropic_model_fields, (η, ))

    face_pins = configure_face_pins(arch, grid, U, V, free_surface.boundary_transport)

    return (; free_surface_kernel!, 
              velocity_kernel!, 
              η_args = converted_η_args, 
              U_args = converted_U_args,
              velocity_halos, 
              free_surface_halos, 
              face_pins, 
              barotropic_model_fields, 
              Δτᴮ)
end

function barotropic_substepper(timestepper::RungeKutta3Scheme, free_surface, arch, grid, parameters, substep_arguments)

    η       = free_surface.displacement
    U, V    = free_surface.barotropic_velocities
    state   = free_surface.filtered_state
    η̅, U̅, V̅ = state.η̅, state.U̅, state.V̅
    Ũ, Ṽ    = state.Ũ, state.Ṽ

    (; Δτᴮ, clock, F, g, GUⁿ, GVⁿ, Gᵁᶜ, Gⱽᶜ, w) = substep_arguments

    filled_halos = substep_filled_halos(free_surface)

    @apply_regionally workspec = Utils.possibly_load_active_cells_map(grid, parameters, false)
    @apply_regionally first_stage_kernel!, _ = configure_kernel(arch, grid, workspec, _first_barotropic_stage!)
    @apply_regionally stage_kernel!, _       = configure_kernel(arch, grid, workspec, _barotropic_stage!)
    @apply_regionally final_stage_kernel!, _ = configure_kernel(arch, grid, workspec, _final_barotropic_stage!)

    stages_Δτ = stage_parameters(timestepper, Δτᴮ)
    Nstages   = length(stages_Δτ)

    substep_state = (η, U, V)
    first_buffer  = (timestepper.η¹, timestepper.U¹, timestepper.V¹)
    second_buffer = (timestepper.η², timestepper.U², timestepper.V²)

    # The buffers rotate in the three stages, the last one writing back into the substep-start state.
    previous_state = (substep_state, first_buffer, second_buffer)
    stage_state    = (first_buffer, second_buffer, substep_state)

    slow_forcings = (GUⁿ, GVⁿ, Gᵁᶜ, Gⱽᶜ, w)
    averages      = (η̅, U̅, V̅, Ũ, Ṽ)

    # `ntuple` over a `Val` splices `stage` in as a literal, so each branch is resolved at compile time.
    stage_args = ntuple(Val(Nstages)) do stage
        args = if stage == 1
            (stages_Δτ[stage], grid, filled_halos, substep_state, stage_state[stage], slow_forcings, g, F, clock)
        elseif stage == Nstages
            (stages_Δτ[stage], grid, filled_halos, substep_state, previous_state[stage], slow_forcings, g, F, clock, averages)
        else
            (stages_Δτ[stage], grid, filled_halos, substep_state, previous_state[stage], stage_state[stage], slow_forcings, g, F, clock)
        end

        @apply_regionally converted_args = convert_to_device(arch, args)
        converted_args
    end

    stage_halos = ntuple(Val(Nstages)) do stage
        ηᵖ, Uᵖ, Vᵖ = previous_state[stage]
        barotropic_halo_arguments(free_surface, arch, grid, (; U = Uᵖ, V = Vᵖ, η = ηᵖ), (Uᵖ, Vᵖ, ηᵖ))
    end

    # Each stage advances η with the transport of its previous stage, so that is the transport pinned to the target.
    stage_pins = ntuple(Val(Nstages)) do stage
        ηᵖ, Uᵖ, Vᵖ = previous_state[stage]
        configure_face_pins(arch, grid, Uᵖ, Vᵖ, free_surface.boundary_transport)
    end

    # Each stage holds its own exterior states; all of them step from the one cached at the substep start.
    stage_boundaries = ntuple(Val(Nstages)) do stage
        ηˢ, Uˢ, Vˢ = stage_state[stage]
        (; stage_fields = (; U = Uˢ, V = Vˢ, η = ηˢ), Δτ = stages_Δτ[stage])
    end

    barotropic_model_fields = (; U, V, η)

    return (; first_stage_kernel!, 
              stage_kernel!, 
              final_stage_kernel!, 
              stage_args, 
              stage_halos, 
              stage_pins,
              stage_boundaries, 
              barotropic_model_fields)
end

function barotropic_substep!(::ForwardBackwardScheme, substepper, arch, substep_clock, averaging_weight, transport_weight, sᵐ, halo_exchange)

    (; barotropic_model_fields, Δτᴮ) = substepper
    (; U, V, η) = barotropic_model_fields

    fill_barotropic_halos!(arch, substep_clock, substepper.free_surface_halos, halo_exchange)
    @apply_regionally cache_boundary_conditions!((U, V, η), substep_clock, barotropic_model_fields)
    @apply_regionally apply_barotropic_kernel!(substepper.velocity_kernel!, substepper.U_args, averaging_weight, sᵐ)
    @apply_regionally step_boundary_conditions!((U, V), substep_clock, barotropic_model_fields, Δτᴮ)

    fill_barotropic_halos!(arch, substep_clock, substepper.velocity_halos, halo_exchange)
    pin_barotropic_faces!(substepper.face_pins)
    @apply_regionally apply_barotropic_kernel!(substepper.free_surface_kernel!, substepper.η_args, averaging_weight, transport_weight)
    @apply_regionally step_boundary_conditions!((η,), substep_clock, barotropic_model_fields, Δτᴮ)

    return nothing
end

@inline function step_stage_boundaries!(stage_boundary, substep_clock)
    (; stage_fields, Δτ) = stage_boundary
    @apply_regionally step_boundary_conditions!(stage_fields, substep_clock, stage_fields, Δτ)
    return nothing
end

# The stages recurse over their argument tuples rather than indexing them with a running counter: the tuples
# are heterogeneous, one entry per position in the sequence, and recursion keeps every index a literal.
@inline function barotropic_stages!(substepper, arch, substep_clock, args::Tuple{Any}, halos::Tuple{Any},
                                    pins::Tuple{Any}, boundaries::Tuple{Any}, averaging_weight, transport_weight, sᵐ, halo_exchange)

    fill_barotropic_halos!(arch, substep_clock, first(halos), halo_exchange)
    pin_barotropic_faces!(first(pins))
    @apply_regionally apply_barotropic_kernel!(substepper.final_stage_kernel!, first(args), averaging_weight, transport_weight, sᵐ)
    step_stage_boundaries!(first(boundaries), substep_clock)
    return nothing
end

@inline function barotropic_stages!(substepper, arch, substep_clock, args::Tuple, halos::Tuple,
                                    pins::Tuple, boundaries::Tuple, averaging_weight, transport_weight, sᵐ, halo_exchange)

    fill_barotropic_halos!(arch, substep_clock, first(halos), halo_exchange)
    pin_barotropic_faces!(first(pins))
    @apply_regionally apply_barotropic_kernel!(substepper.stage_kernel!, first(args), sᵐ)
    step_stage_boundaries!(first(boundaries), substep_clock)

    return barotropic_stages!(substepper, arch, substep_clock, Base.tail(args), Base.tail(halos),
                              Base.tail(pins), Base.tail(boundaries), averaging_weight, transport_weight, sᵐ, halo_exchange)
end

@noinline function barotropic_substep!(::RungeKutta3Scheme, substepper, arch, substep_clock, averaging_weight, transport_weight, sᵐ, halo_exchange)

    stage_args  = substepper.stage_args
    stage_halos = substepper.stage_halos
    stage_pins  = substepper.stage_pins
    stage_boundaries = substepper.stage_boundaries
    barotropic_model_fields = substepper.barotropic_model_fields

    fill_barotropic_halos!(arch, substep_clock, first(stage_halos), halo_exchange)
    pin_barotropic_faces!(first(stage_pins))
    @apply_regionally cache_boundary_conditions!(barotropic_model_fields, substep_clock, barotropic_model_fields)
    @apply_regionally apply_barotropic_kernel!(substepper.first_stage_kernel!, first(stage_args), sᵐ)
    step_stage_boundaries!(first(stage_boundaries), substep_clock)

    return barotropic_stages!(substepper, arch, substep_clock, Base.tail(stage_args), Base.tail(stage_halos),
                              Base.tail(stage_pins), Base.tail(stage_boundaries), averaging_weight, transport_weight, sᵐ, halo_exchange)
end

# `Δt` is the step of the current baroclinic stage and `Δτᴮ` the barotropic substep.
function iterate_split_explicit!(free_surface, grid, GUⁿ, GVⁿ, Δτᴮ, Δt, F, clock, weights, transport_weights,
                                 baroclinic_timestepper, Nsubsteps::Int, start_time = clock.time)

    # Note: `free_surface.displacement.grid` carries the extended halos, where `grid` may not.
    grid        = free_surface.displacement.grid
    arch        = architecture(grid)
    timestepper = free_surface.timestepper
    parameters  = free_surface.kernel_parameters
    g           = free_surface.gravitational_acceleration

    Gᵁᶜ, Gⱽᶜ, w = stage_reconstruction(free_surface.slow_forcing, baroclinic_timestepper, clock.stage, Δt)

    substep_arguments = (; Δτᴮ, clock, F, g, GUⁿ, GVⁿ, Gᵁᶜ, Gⱽᶜ, w)
    substepper = barotropic_substepper(timestepper, free_surface, arch, grid, parameters, substep_arguments)

    exchange_interval = halo_exchange_interval(free_surface, grid, Nsubsteps)

    # The substepper holds device values that do not root the fields they point into.
    GC.@preserve free_surface GUⁿ GVⁿ Gᵁᶜ Gⱽᶜ F begin
        for substep in 1:Nsubsteps
            @inbounds averaging_weight = weights[substep]
            @inbounds transport_weight = transport_weights[substep]
            sᵐ = (substep - oneunit(substep) / 2) * Δτᴮ   # MIDPOINT of the substep, measured from tⁿ
            substep_clock = barotropic_substep_clock(clock, start_time, substep, Δτᴮ)
            halo_exchange = exchange_halos(free_surface, substep, exchange_interval)

            exchange_extended_halos!(free_surface, halo_exchange)
            barotropic_substep!(timestepper, substepper, arch, substep_clock, averaging_weight, transport_weight, sᵐ, halo_exchange)
        end
    end

    return nothing
end

@kernel function _update_split_explicit_state!(η, U, V, grid, state)
    i, j = @index(Global, NTuple)
    k_top = grid.Nz+1

    @inbounds begin
        η[i, j, k_top] = state.η̅[i, j, k_top]
        U[i, j, 1]     = state.U̅[i, j, 1]
        V[i, j, 1]     = state.V̅[i, j, 1]
    end
end

#####
##### SplitExplicitFreeSurface barotropic subcycling
#####

# Pass model fields and clock when we have a possibly open BC
@inline fill_barotropic_state_halos!(field, ::SplitExplicitFreeSurface{ExtendedHalos}, model; kwargs...) = fill_halo_regions!(field; async=true)
@inline fill_barotropic_state_halos!(field, ::FillHaloSplitExplicit, model; kwargs...) = fill_halo_regions!(field, model.clock, fields(model); async=true, kwargs...)

# Every SSP solve restarts from ψⁿ at tⁿ, while the clock has reached the time of the previous stage
@inline barotropic_start_time(clock, timestepper, Δt) = clock.time
@inline barotropic_start_time(clock, ts::SSPRungeKutta3TimeStepper, Δt) = add_time_interval(clock.time, (0, ssp_stage_fractions(ts.coefficients)...)[clock.stage] * Δt, -1)

function HydrostaticFreeSurfaceModels.step_free_surface!(free_surface::SplitExplicitFreeSurface, model, baroclinic_timestepper, Δt)
    # Note: free_surface.displacement.grid != model.grid for DistributedSplitExplicitFreeSurface since
    # halo_size(free_surface.displacement.grid) != halo_size(model.grid)
    free_surface_grid = free_surface.displacement.grid
    filtered_state    = free_surface.filtered_state
    substepping       = free_surface.substepping

    barotropic_velocities = free_surface.barotropic_velocities

    barotropic_timestepper = free_surface.timestepper
    baroclinic_timestepper = model.timestepper

    # Compute barotropic substepping parameters: number of substeps per baroclinic time step, fractional barotropic time
    # step, and the corresponding averaging and transport weights.
    Nsubsteps = calculate_substeps(substepping, Δt)
    fractional_Δt, weights, transport_weights = calculate_adaptive_settings(substepping, Nsubsteps)
    Nsubsteps = length(weights)

    # Barotropic time step in seconds
    Δτᴮ = fractional_Δt * Δt

    # Slow forcing terms
    GUⁿ = model.timestepper.Gⁿ.U
    GVⁿ = model.timestepper.Gⁿ.V

    # Free surface state
    η = free_surface.displacement
    U = barotropic_velocities.U
    V = barotropic_velocities.V
    F = model.forcing.η

    # Wait for setup step to finish.
    wait_free_surface_communication!(free_surface, model, architecture(free_surface_grid))

    # Reset the filtered fields and the barotropic timestepper to zero.
    @apply_regionally initialize_free_surface_state!(free_surface, baroclinic_timestepper, barotropic_timestepper)

    # Substep halo fills read time series up to the last substep time, which can lie past tⁿ⁺¹
    t = barotropic_start_time(model.clock, baroclinic_timestepper, Δt)
    update_model_field_time_series!(model, Time(t), Time(add_time_interval(t, Δτᴮ, Nsubsteps - 1)))

    # Solve for the free surface at tⁿ⁺¹.
    # Substep times start from `t`; the η forcing `F` reads `model.clock`, the time of the stage.
    iterate_split_explicit!(free_surface, free_surface_grid, GUⁿ, GVⁿ, Δτᴮ, Δt, F, model.clock, weights,
                            transport_weights, baroclinic_timestepper, Nsubsteps, t)

    # Update eta and velocities for the next timestep. The halos are updated in the `update_state!` function.
    @apply_regionally launch!(architecture(free_surface_grid), free_surface_grid, :xy, _update_split_explicit_state!, η, U, V, free_surface_grid, filtered_state)
    @apply_regionally HydrostaticFreeSurfaceModels.blend_free_surface!(free_surface, baroclinic_timestepper, model.clock.stage)

    # Fill all the barotropic state. Ũ and Ṽ accumulate their boundary faces, so their normal-flow sides stay in place.
    fill_barotropic_state_halos!((filtered_state.Ũ, filtered_state.Ṽ), free_surface, model; fill_normal_flow_bcs = false)
    fill_barotropic_state_halos!((U, V), free_surface, model)
    fill_barotropic_state_halos!(η, free_surface, model)

    # The Flather refills above undo the pin, so re-pin the faces before the barotropic corrector reads them
    arch = architecture(free_surface_grid)
    boundary_transport = free_surface.boundary_transport
    enforce_barotropic_transport_targets!(arch, free_surface_grid, U, V, boundary_transport)

    return nothing
end
