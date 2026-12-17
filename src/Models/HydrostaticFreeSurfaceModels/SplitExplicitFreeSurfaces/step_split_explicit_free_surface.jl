using KernelAbstractions.Extras.LoopInfo: @unroll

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
@inline masked_δxᶜᵃᵃ(i, j, k, grid, args...) = δxᶜᵃᵃ(i, j, k, grid, args...)
@inline masked_δyᵃᶜᵃ(i, j, k, grid, args...) = δyᵃᶜᵃ(i, j, k, grid, args...)

@inline masked_∂xᵣᶠᶜᶠ(i, j, k, ibg::IBG, args...) = ifelse(inactive_node(i, j, k, ibg, Center(), Center(), Face()) | inactive_node(i-1, j, k, ibg, Center(), Center(), Face()),
                                                           zero(ibg), ∂xᵣᶠᶜᶠ(i, j, k, ibg.underlying_grid, args...))
@inline masked_∂yᵣᶜᶠᶠ(i, j, k, ibg::IBG, args...) = ifelse(inactive_node(i, j, k, ibg, Center(), Center(), Face()) | inactive_node(i, j-1, k, ibg, Center(), Center(), Face()),
                                                           zero(ibg), ∂yᵣᶜᶠᶠ(i, j, k, ibg.underlying_grid, args...))
@inline masked_δxᶜᵃᵃ(i, j, k, ibg::IBG, args...) = δxᶜᵃᵃ(i, j, k, ibg.underlying_grid, conditional_uᶠᶜᶜ, args...)
@inline masked_δyᵃᶜᵃ(i, j, k, ibg::IBG, args...) = δyᵃᶜᵃ(i, j, k, ibg.underlying_grid, conditional_vᶜᶠᶜ, args...)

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
# variables (U, V, Ū, V̄) are barotropic fields (`ReducedField`) for which a k index is not defined.
@kernel function _split_explicit_barotropic_velocity!(grid, filled_halos, Δτ, η, U, V, Gᵁ, Gⱽ, g, timestepper)
    i, j = @index(Global, NTuple)
    k_top = grid.Nz+1

    Δτ = step_value(Δτ)

    cache_previous_velocities!(timestepper, i, j, 1, U, V)

    Hᶠᶜ = x_column_depth(i, j, k_top, grid, filled_halos, η) # topology-aware column
    Hᶜᶠ = y_column_depth(i, j, k_top, grid, filled_halos, η) # topology-aware column
    ∂xᵣ = x_derivative_operator(filled_halos)
    ∂yᵣ = y_derivative_operator(filled_halos)

    # ∂τ(U) = - ∇η + G
    # Note: use ∂xᵣT and ∂yᵣT (derivatives at constant r) for the free surface,
    # since η lives on the surface and doesn't have vertical structure
    @inbounds begin
        U[i, j, 1] += Δτ * (- g * Hᶠᶜ * ∂xᵣ(i, j, k_top, grid, η★, timestepper, η) + Gᵁ[i, j, 1])
        V[i, j, 1] += Δτ * (- g * Hᶜᶠ * ∂yᵣ(i, j, k_top, grid, η★, timestepper, η) + Gⱽ[i, j, 1])
    end
end

@kernel function _split_explicit_free_surface!(averaging_weight, transport_weight, grid, filled_halos, Δτ, η, U, V, F, clock, η̅, U̅, V̅, Ũ, Ṽ, timestepper)
    i, j = @index(Global, NTuple)
    k_top = grid.Nz+1

    Δτ = step_value(Δτ)
    clock = step_value(clock)

    cache_previous_free_surface!(timestepper, i, j, k_top, η)

    δx = x_difference_operator(filled_halos)
    δy = y_difference_operator(filled_halos)

    δh_U = (δx(i, j, grid.Nz, grid, Δy_qᶠᶜᶠ, U★, timestepper, U) +
            δy(i, j, grid.Nz, grid, Δx_qᶜᶠᶠ, U★, timestepper, V)) * Az⁻¹ᶜᶜᶠ(i, j, k_top, grid)

    @inbounds begin
        η[i, j, k_top] += Δτ * (F(i, j, k_top, grid, clock, (; η, U, V)) - δh_U)

        # Time-averaging
        η̅[i, j, k_top] += averaging_weight * η[i, j, k_top]
        U̅[i, j, 1]     += averaging_weight * U[i, j, 1]
        V̅[i, j, 1]     += averaging_weight * V[i, j, 1]

        # Averaging the transport that advanced η, so that the filtered transport is consistent with η̅
        Ũ[i, j, 1] += transport_weight * U★(i, j, 1, grid, timestepper, U)
        Ṽ[i, j, 1] += transport_weight * U★(i, j, 1, grid, timestepper, V)
    end

    TX, TY, _ = topology(grid)
    Nx, Ny, _ = size(grid)
    accumulate_edge_U_transport!(TX(), i, j, Nx, transport_weight, Ũ, timestepper, grid, U)
    accumulate_edge_V_transport!(TY(), i, j, Ny, transport_weight, Ṽ, timestepper, grid, V)
end

# Fallback...
@inline accumulate_edge_U_transport!(TX, i, j, args...) = nothing
@inline accumulate_edge_V_transport!(TY, i, j, args...) = nothing

@inline function accumulate_edge_U_transport!(::TwoSided{<:Any, Open}, i, j, Nx, transport_weight, Ũ, timestepper, grid, U)
    if i == Nx
        @inbounds Ũ[i+1, j, 1] += transport_weight * U★(i+1, j, 1, grid, timestepper, U)
    end
    return nothing
end

@inline function accumulate_edge_V_transport!(::TwoSided{<:Any, Open}, i, j, Ny, transport_weight, Ṽ, timestepper, grid, V)
    if j == Ny
        @inbounds Ṽ[i, j+1, 1] += transport_weight * U★(i, j+1, 1, grid, timestepper, V)
    end
    return nothing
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

iterate_split_explicit!(free_surface, grid, GUⁿ, GVⁿ, Δτᴮ, F, clock, weights, transport_weights, ::Val{Nsubsteps}, start_time = clock.time) where Nsubsteps =
    @apply_regionally iterate_split_explicit_in_halo!(free_surface, grid, GUⁿ, GVⁿ, Δτᴮ, F, clock, weights, transport_weights, Val(Nsubsteps))

function iterate_split_explicit!(free_surface::FillHaloSplitExplicit, grid, GUⁿ, GVⁿ, Δτᴮ, F, clock, weights, transport_weights, ::Val{Nsubsteps}, start_time = clock.time) where Nsubsteps
    arch = architecture(grid)

    η           = free_surface.displacement
    grid        = free_surface.displacement.grid
    arch        = architecture(grid)
    state       = free_surface.filtered_state
    timestepper = free_surface.timestepper
    g           = free_surface.gravitational_acceleration
    parameters  = free_surface.kernel_parameters

    # Unpack state quantities, parameters and forcing terms.
    U, V    = free_surface.barotropic_velocities
    η̅, U̅, V̅ = state.η̅, state.U̅, state.V̅
    Ũ, Ṽ    = state.Ũ, state.Ṽ

    @apply_regionally workspec = Utils.possibly_load_active_cells_map(grid, parameters, false)
    @apply_regionally velocity_kernel!, _     = configure_kernel(arch, grid, workspec, _split_explicit_barotropic_velocity!)
    @apply_regionally free_surface_kernel!, _ = configure_kernel(arch, grid, workspec, _split_explicit_free_surface!)

    U_args = (grid, Val(true), Δτᴮ, η, U, V, GUⁿ, GVⁿ, g, timestepper)
    η_args = (grid, Val(true), Δτᴮ, η, U, V, F, clock, η̅, U̅, V̅, Ũ, Ṽ, timestepper)

    barotropic_model_fields = (; U, V, η)

    # Builds also a separate "sub-stepping" clock to account for time dependent forcing and boundary conditions
    @apply_regionally U_halo_args = build_halo_fill_args(arch, U, grid, barotropic_model_fields)
    @apply_regionally V_halo_args = build_halo_fill_args(arch, V, grid, barotropic_model_fields)
    @apply_regionally η_halo_args = build_halo_fill_args(arch, η, grid, barotropic_model_fields)

    exchange_interval = halo_exchange_interval(free_surface, grid, Nsubsteps)

    GC.@preserve U_args η_args begin
        # We need to perform ~50 time-steps which means launching ~100 very small kernels: we are limited by latency of
        # argument conversion to GPU-compatible values. To alleviate this penalty we convert first and then we substep!
        @apply_regionally converted_U_args = convert_to_device(arch, U_args)
        @apply_regionally converted_η_args = convert_to_device(arch, η_args)
        face_pins = configure_face_pins(arch, grid, U, V, free_surface.boundary_transport)

        @unroll for substep in 1:Nsubsteps
            @inbounds averaging_weight = weights[substep]
            @inbounds transport_weight = transport_weights[substep]

            substep_clock = (; time = add_time_interval(start_time, Δτᴮ, substep - 1), iteration = clock.iteration, stage = 0, last_stage_Δt = Δτᴮ)
            only_local_halos = !exchange_halos(free_surface, substep, exchange_interval)

            maybe_distributed_fill_halo_regions!(arch, η_halo_args[1:end-1]..., substep_clock, η_halo_args[end]; only_local_halos)
            @apply_regionally cache_boundary_conditions!((U, V, η), substep_clock, barotropic_model_fields)
            @apply_regionally apply_barotropic_kernel!(velocity_kernel!, (), converted_U_args)
            @apply_regionally step_boundary_conditions!((U, V), substep_clock, barotropic_model_fields, Δτᴮ)

            maybe_distributed_fill_halo_regions!(arch, U_halo_args[1:end-1]..., substep_clock, U_halo_args[end]; only_local_halos)
            maybe_distributed_fill_halo_regions!(arch, V_halo_args[1:end-1]..., substep_clock, V_halo_args[end]; only_local_halos)
            pin_barotropic_faces!(face_pins)
            @apply_regionally apply_barotropic_kernel!(free_surface_kernel!, (averaging_weight, transport_weight), converted_η_args)
            @apply_regionally step_boundary_conditions!((η,), substep_clock, barotropic_model_fields, Δτᴮ)
        end
    end

    return nothing
end

@inline apply_barotropic_kernel!(kernel, weights, args) = kernel(weights..., args...)

function iterate_split_explicit_in_halo!(free_surface, grid, GUⁿ, GVⁿ, Δτᴮ, F::Fη, clock, weights, transport_weights, ::Val{Nsubsteps}) where {Fη, Nsubsteps}
    arch = architecture(grid)

    η           = free_surface.displacement
    grid        = free_surface.displacement.grid
    state       = free_surface.filtered_state
    timestepper = free_surface.timestepper
    g           = free_surface.gravitational_acceleration
    parameters  = free_surface.kernel_parameters

    # Unpack state quantities, parameters and forcing terms.
    U, V    = free_surface.barotropic_velocities
    η̅, U̅, V̅ = state.η̅, state.U̅, state.V̅
    Ũ, Ṽ    = state.Ũ, state.Ṽ

    workspec = Utils.possibly_load_active_cells_map(grid, parameters, false)
    barotropic_velocity_kernel!, _ = configure_kernel(arch, grid, workspec, _split_explicit_barotropic_velocity!)
    free_surface_kernel!, _        = configure_kernel(arch, grid, workspec, _split_explicit_free_surface!)

    exchange_interval = halo_exchange_interval(free_surface, grid, Nsubsteps)

    state_args = (grid, η, U, V)
    U_args = (GUⁿ, GVⁿ, g, timestepper)
    η_args = (η̅, U̅, V̅, Ũ, Ṽ, timestepper)

    GC.@preserve state_args U_args η_args begin
        # We need to perform ~50 time-steps which means launching ~100 very small kernels: we are limited by latency of
        # argument conversion to GPU-compatible values. To alleviate this penalty we convert first and then we substep!
        converted_state_args = convert_to_device(arch, state_args)
        converted_U_args = convert_to_device(arch, U_args)
        converted_η_args = convert_to_device(arch, η_args)

        # The values that change from one call to the next, read in the kernels with `step_value`
        step_values = (; Δτ = Δτᴮ, clock = convert_to_device(arch, clock))

        # The substeps between two halo exchanges launch only kernels, so each such run can be captured
        first_substep = 1
        while first_substep <= Nsubsteps
            last_substep = min(first_substep + exchange_interval - 1, Nsubsteps)
            first_substep > 1 && fill_halo_regions!((U, V, η))

            launch_captured!(substep_barotropic_mode!, child_architecture(arch), step_values,
                             barotropic_velocity_kernel!, free_surface_kernel!,
                             converted_state_args, converted_U_args, F, converted_η_args,
                             weights, transport_weights, Val(first_substep), Val(last_substep))

            first_substep = last_substep + 1
        end
    end

    return nothing
end

function substep_barotropic_mode!(step_values, barotropic_velocity_kernel!, free_surface_kernel!,
                                  state_args, U_args, F, η_args, weights, transport_weights,
                                  ::Val{first_substep}, ::Val{last_substep}) where {first_substep, last_substep}
    grid, η, U, V = state_args

    @unroll for substep in first_substep:last_substep
        @inbounds averaging_weight = weights[substep]
        @inbounds transport_weight = transport_weights[substep]

        barotropic_velocity_kernel!(grid, Val(false), step_values.Δτ, η, U, V, U_args...)
        free_surface_kernel!(averaging_weight, transport_weight, grid, Val(false), step_values.Δτ, η, U, V, F,
                             step_values.clock, η_args...)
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

# Open boundaries read model fields while filling the barotropic halos; `ExtendedHalos` has none, so it
# fills without threading them, which avoids a per-step allocation on distributed grids.
# `ExtendedHalos` also steps the wall faces and the halos behind them, so every side is refilled.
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
    iterate_split_explicit!(free_surface, free_surface_grid, GUⁿ, GVⁿ, Δτᴮ, F, model.clock, weights, transport_weights, Val(Nsubsteps), t)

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
