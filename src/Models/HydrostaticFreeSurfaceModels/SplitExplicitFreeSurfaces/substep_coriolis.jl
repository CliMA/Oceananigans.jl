using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Coriolis: ESC, ENC, AESC, AENC, TS, 𝒯⁺⁺, 𝒯⁻⁺, 𝒯⁺⁻, 𝒯⁻⁻
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ

#####
##### Reference transports: the barotropic transports whose Coriolis force is already in `Gᵁ` and `Gⱽ`
#####

function initialize_free_surface_state!(free_surface, baroclinic_timestepper::QuasiAdamsBashforth2TimeStepper, timestepper::CoriolisForwardBackwardScheme)
    U, V = free_surface.barotropic_velocities
    Uʳ, Vʳ = timestepper.reference_transports
    U⁻, V⁻ = timestepper.previous_transports

    FT = eltype(U)
    α = convert(FT, 3/2) + baroclinic_timestepper.χ
    β = convert(FT, 1/2) + baroclinic_timestepper.χ

    parent(Uʳ) .= α .* parent(U) .- β .* parent(U⁻)
    parent(Vʳ) .= α .* parent(V) .- β .* parent(V⁻)
    parent(U⁻) .= parent(U)
    parent(V⁻) .= parent(V)

    return invoke(initialize_free_surface_state!, Tuple{Any, Any, Any}, free_surface, baroclinic_timestepper, timestepper)
end

# Before restarting from the state at tⁿ, `U` and `V` hold the transports of the previous stage
function initialize_free_surface_state!(free_surface, baroclinic_timestepper::SplitRungeKuttaTimeStepper, timestepper::CoriolisForwardBackwardScheme)
    parent(timestepper.reference_transports.U) .= parent(free_surface.barotropic_velocities.U)
    parent(timestepper.reference_transports.V) .= parent(free_surface.barotropic_velocities.V)
    return invoke(initialize_free_surface_state!, Tuple{Any, MultiStageTimeStepper, Any}, free_surface, baroclinic_timestepper, timestepper)
end

initialize_free_surface_state!(free_surface, ::SSPRungeKutta3TimeStepper, ::CoriolisForwardBackwardScheme) =
    throw(ArgumentError("CoriolisForwardBackwardScheme supports the QuasiAdamsBashforth2 and SplitRungeKutta timesteppers, not SSPRungeKutta3."))

#####
##### Barotropic Coriolis operators: the stencils of `x_f_cross_U` and `y_f_cross_U` applied to the transport deviation
#####

@inline horizontal_peripheral_node(i, j, grid, ℓx, ℓy) = peripheral_node(i, j, 1, grid, ℓx, ℓy, Center())
@inline horizontal_peripheral_node(i, j, grid::ImmersedBoundaryGrid, ℓx, ℓy) = horizontal_peripheral_node(i, j, grid.underlying_grid, ℓx, ℓy)

# Periodic halos are not refilled between substeps, so wrap the stencil indices like the topology-aware differences
@inline wrap_index(i, N, topo) = i
@inline wrap_index(i, N, ::Type{Periodic}) = ifelse(i < 1, i + N, ifelse(i > N, i - N, i))

@inline function Δx_δVᶜᶠᶠ(i, j, k, grid, V, Vʳ)
    i′ = wrap_index(i, grid.Nx, topology(grid, 1))
    j′ = wrap_index(j, grid.Ny, topology(grid, 2))
    return @inbounds Δxᶜᶠᶠ(i, j, k, grid) * (V[i′, j′, 1] - Vʳ[i′, j′, 1])
end

@inline function Δy_δUᶠᶜᶠ(i, j, k, grid, U, Uʳ)
    i′ = wrap_index(i, grid.Nx, topology(grid, 1))
    j′ = wrap_index(j, grid.Ny, topology(grid, 2))
    return @inbounds Δyᶠᶜᶠ(i, j, k, grid) * (U[i′, j′, 1] - Uʳ[i′, j′, 1])
end

# Wet columns, counted by the active-weighted schemes in place of active cells
@inline wet_columnᶜᶠ(i, j, k, grid) = !peripheral_node(i, j, grid.Nz, grid, Center(), Face(), Center())
@inline wet_columnᶠᶜ(i, j, k, grid) = !peripheral_node(i, j, grid.Nz, grid, Face(), Center(), Center())

@inline x_f_cross_δU(i, j, k, grid, ::Nothing, V, Vʳ, H) = zero(grid)
@inline y_f_cross_δU(i, j, k, grid, ::Nothing, U, Uʳ, H) = zero(grid)

@inline x_f_cross_δU(i, j, k, grid, coriolis::ESC, V, Vʳ, H) = - ℑyᵃᶜᵃ(i, j, k, grid, fᶠᶠᵃ, coriolis) * ℑxyᶠᶜᵃ(i, j, k, grid, Δx_δVᶜᶠᶠ, V, Vʳ) * Δx⁻¹ᶠᶜᶠ(i, j, k, grid)
@inline y_f_cross_δU(i, j, k, grid, coriolis::ESC, U, Uʳ, H) = + ℑxᶜᵃᵃ(i, j, k, grid, fᶠᶠᵃ, coriolis) * ℑxyᶜᶠᵃ(i, j, k, grid, Δy_δUᶠᶜᶠ, U, Uʳ) * Δy⁻¹ᶜᶠᶠ(i, j, k, grid)

# Mean static depth of the wet columns at the velocity faces meeting at the corner (i, j)
@inline function corner_column_depthᶠᶠᵃ(i, j, k, grid)
    a₁ = wet_columnᶠᶜ(i, j,   k, grid)
    a₂ = wet_columnᶠᶜ(i, j-1, k, grid)
    a₃ = wet_columnᶜᶠ(i,   j, k, grid)
    a₄ = wet_columnᶜᶠ(i-1, j, k, grid)

    ΣH = a₁ * static_column_depthᶠᶜᵃ(i, j,   grid) + a₂ * static_column_depthᶠᶜᵃ(i, j-1, grid) +
         a₃ * static_column_depthᶜᶠᵃ(i,   j, grid) + a₄ * static_column_depthᶜᶠᵃ(i-1, j, grid)

    return ΣH / max(1, a₁ + a₂ + a₃ + a₄)
end

@inline function corner_barotropic_potential_vorticityᶠᶠᵃ(i, j, k, grid, coriolis)
    H = corner_column_depthᶠᶠᵃ(i, j, k, grid)
    return ifelse(H == 0, zero(grid), fᶠᶠᵃ(i, j, k, grid, coriolis) / ifelse(H == 0, one(H), H))
end

@inline q_ℑx_Δx_δVᶠᶠᶠ(i, j, k, grid, coriolis, V, Vʳ) = corner_barotropic_potential_vorticityᶠᶠᵃ(i, j, k, grid, coriolis) * ℑxᶠᵃᵃ(i, j, k, grid, Δx_δVᶜᶠᶠ, V, Vʳ)
@inline q_ℑy_Δy_δUᶠᶠᶠ(i, j, k, grid, coriolis, U, Uʳ) = corner_barotropic_potential_vorticityᶠᶠᵃ(i, j, k, grid, coriolis) * ℑyᵃᶠᵃ(i, j, k, grid, Δy_δUᶠᶜᶠ, U, Uʳ)

# Sadourny (1975) flux of corner q = f / H times face H: does no work on Σ Az (U² / Hᶠᶜ + V² / Hᶜᶠ) / 2 for any depth
@inline x_f_cross_δU(i, j, k, grid, coriolis::ENC, V, Vʳ, H) = - H * ℑyᵃᶜᵃ(i, j, k, grid, q_ℑx_Δx_δVᶠᶠᶠ, coriolis, V, Vʳ) * Δx⁻¹ᶠᶜᶠ(i, j, k, grid)
@inline y_f_cross_δU(i, j, k, grid, coriolis::ENC, U, Uʳ, H) = + H * ℑxᶜᵃᵃ(i, j, k, grid, q_ℑy_Δy_δUᶠᶠᶠ, coriolis, U, Uʳ) * Δy⁻¹ᶜᶠᶠ(i, j, k, grid)

# Wet v-columns around a u-face and wet u-columns around a v-face
@inline wet_v_columnsᶠᶜ(i, j, k, grid) = wet_columnᶜᶠ(i-1, j,   k, grid) + wet_columnᶜᶠ(i, j,   k, grid) +
                                         wet_columnᶜᶠ(i-1, j+1, k, grid) + wet_columnᶜᶠ(i, j+1, k, grid)

@inline wet_u_columnsᶜᶠ(i, j, k, grid) = wet_columnᶠᶜ(i, j-1, k, grid) + wet_columnᶠᶜ(i+1, j-1, k, grid) +
                                         wet_columnᶠᶜ(i, j,   k, grid) + wet_columnᶠᶜ(i+1, j,   k, grid)

# Same u-v pair weight in both equations, as in the active-weighted Coriolis schemes
@inline wet_pair_weight(grid, nᵃ, nᵇ) = 2 * one(grid) / max(1, nᵃ + nᵇ)

@inline weighted_Δx_δVᶜᶠᶠ(i, j, k, grid, nᵘ, V, Vʳ) = wet_pair_weight(grid, nᵘ, wet_u_columnsᶜᶠ(i, j, k, grid)) * Δx_δVᶜᶠᶠ(i, j, k, grid, V, Vʳ)
@inline weighted_Δy_δUᶠᶜᶠ(i, j, k, grid, nᵛ, U, Uʳ) = wet_pair_weight(grid, nᵛ, wet_v_columnsᶠᶜ(i, j, k, grid)) * Δy_δUᶠᶜᶠ(i, j, k, grid, U, Uʳ)

@inline function wet_weighted_Δx_δVᶠᶜᶠ(i, j, k, grid, V, Vʳ)
    nᵘ = wet_v_columnsᶠᶜ(i, j, k, grid)
    Vˢ = weighted_Δx_δVᶜᶠᶠ(i-1, j,   k, grid, nᵘ, V, Vʳ) + weighted_Δx_δVᶜᶠᶠ(i, j,   k, grid, nᵘ, V, Vʳ)
    Vⁿ = weighted_Δx_δVᶜᶠᶠ(i-1, j+1, k, grid, nᵘ, V, Vʳ) + weighted_Δx_δVᶜᶠᶠ(i, j+1, k, grid, nᵘ, V, Vʳ)
    return Vˢ, Vⁿ
end

@inline function wet_weighted_Δy_δUᶜᶠᶠ(i, j, k, grid, U, Uʳ)
    nᵛ = wet_u_columnsᶜᶠ(i, j, k, grid)
    Uʷ = weighted_Δy_δUᶠᶜᶠ(i,   j-1, k, grid, nᵛ, U, Uʳ) + weighted_Δy_δUᶠᶜᶠ(i,   j, k, grid, nᵛ, U, Uʳ)
    Uᵉ = weighted_Δy_δUᶠᶜᶠ(i+1, j-1, k, grid, nᵛ, U, Uʳ) + weighted_Δy_δUᶠᶜᶠ(i+1, j, k, grid, nᵛ, U, Uʳ)
    return Uʷ, Uᵉ
end

@inline function x_f_cross_δU(i, j, k, grid, coriolis::AESC, V, Vʳ, H)
    Vˢ, Vⁿ = wet_weighted_Δx_δVᶠᶜᶠ(i, j, k, grid, V, Vʳ)
    return - ℑyᵃᶜᵃ(i, j, k, grid, fᶠᶠᵃ, coriolis) * (Vˢ + Vⁿ) * Δx⁻¹ᶠᶜᶠ(i, j, k, grid)
end

@inline function y_f_cross_δU(i, j, k, grid, coriolis::AESC, U, Uʳ, H)
    Uʷ, Uᵉ = wet_weighted_Δy_δUᶜᶠᶠ(i, j, k, grid, U, Uʳ)
    return + ℑxᶜᵃᵃ(i, j, k, grid, fᶠᶠᵃ, coriolis) * (Uʷ + Uᵉ) * Δy⁻¹ᶜᶠᶠ(i, j, k, grid)
end

@inline function x_f_cross_δU(i, j, k, grid, coriolis::AENC, V, Vʳ, H)
    Vˢ, Vⁿ = wet_weighted_Δx_δVᶠᶜᶠ(i, j, k, grid, V, Vʳ)
    return - (fᶠᶠᵃ(i, j, k, grid, coriolis) * Vˢ + fᶠᶠᵃ(i, j+1, k, grid, coriolis) * Vⁿ) * Δx⁻¹ᶠᶜᶠ(i, j, k, grid)
end

@inline function y_f_cross_δU(i, j, k, grid, coriolis::AENC, U, Uʳ, H)
    Uʷ, Uᵉ = wet_weighted_Δy_δUᶜᶠᶠ(i, j, k, grid, U, Uʳ)
    return + (fᶠᶠᵃ(i, j, k, grid, coriolis) * Uʷ + fᶠᶠᵃ(i+1, j, k, grid, coriolis) * Uᵉ) * Δy⁻¹ᶜᶠᶠ(i, j, k, grid)
end

@inline x_f_cross_δU(i, j, k, grid, coriolis::TS, V, Vʳ, H) =
    - Δx⁻¹ᶠᶜᶠ(i, j, k, grid) / 12 * (𝒯⁺⁺(i-1, j, k, grid, fᶠᶠᵃ, coriolis) * Δx_δVᶜᶠᶠ(i-1, j+1, k, grid, V, Vʳ) +
                                      𝒯⁻⁻(i,   j, k, grid, fᶠᶠᵃ, coriolis) * Δx_δVᶜᶠᶠ(i,   j,   k, grid, V, Vʳ) +
                                      𝒯⁺⁻(i-1, j, k, grid, fᶠᶠᵃ, coriolis) * Δx_δVᶜᶠᶠ(i-1, j,   k, grid, V, Vʳ) +
                                      𝒯⁻⁺(i,   j, k, grid, fᶠᶠᵃ, coriolis) * Δx_δVᶜᶠᶠ(i,   j+1, k, grid, V, Vʳ))

@inline y_f_cross_δU(i, j, k, grid, coriolis::TS, U, Uʳ, H) =
    + Δy⁻¹ᶜᶠᶠ(i, j, k, grid) / 12 * (𝒯⁻⁻(i, j,   k, grid, fᶠᶠᵃ, coriolis) * Δy_δUᶠᶜᶠ(i,   j,   k, grid, U, Uʳ) +
                                      𝒯⁺⁺(i, j-1, k, grid, fᶠᶠᵃ, coriolis) * Δy_δUᶠᶜᶠ(i+1, j-1, k, grid, U, Uʳ) +
                                      𝒯⁻⁺(i, j-1, k, grid, fᶠᶠᵃ, coriolis) * Δy_δUᶠᶜᶠ(i,   j-1, k, grid, U, Uʳ) +
                                      𝒯⁺⁻(i, j,   k, grid, fᶠᶠᵃ, coriolis) * Δy_δUᶠᶜᶠ(i+1, j,   k, grid, U, Uʳ))

@inline function barotropic_x_coriolis(i, j, k, grid, coriolis, V, Vʳ, H)
    active = !horizontal_peripheral_node(i, j, grid, Face(), Center()) & (H > 0)
    return ifelse(active, x_f_cross_δU(i, j, k, grid, coriolis, V, Vʳ, H), zero(grid))
end

@inline function barotropic_y_coriolis(i, j, k, grid, coriolis, U, Uʳ, H)
    active = !horizontal_peripheral_node(i, j, grid, Center(), Face()) & (H > 0)
    return ifelse(active, y_f_cross_δU(i, j, k, grid, coriolis, U, Uʳ, H), zero(grid))
end

#####
##### Evolution kernels: U first with the old V, then V with the new U
#####

@kernel function _split_explicit_barotropic_x_velocity!(averaging_weight, sᵐ, grid, filled_halos, Δτ, η, U, V, Gᵁ, Gᵁᶜ, w, g, U̅, Vʳ, coriolis, timestepper)
    i, j = @index(Global, NTuple)
    k_top = grid.Nz+1

    Hᶠᶜ = x_column_depth(i, j, k_top, grid, filled_halos, η)
    ∂xᵣ = x_derivative_operator(filled_halos)
    Gᵁˢ = slow_forcing(i, j, Gᵁ, Gᵁᶜ, w, sᵐ)
    Cᵁ  = barotropic_x_coriolis(i, j, k_top, grid, coriolis, V, Vʳ, Hᶠᶜ)

    @inbounds begin
        Uᵐ⁺¹ = U[i, j, 1] + Δτ * (- g * Hᶠᶜ * ∂xᵣ(i, j, k_top, grid, η★, timestepper, η) + Gᵁˢ - Cᵁ)
        U[i, j, 1] = Uᵐ⁺¹
        U̅[i, j, 1] += averaging_weight * Uᵐ⁺¹
    end
end

@kernel function _split_explicit_barotropic_y_velocity!(averaging_weight, sᵐ, grid, filled_halos, Δτ, η, U, V, Gⱽ, Gⱽᶜ, w, g, V̅, Uʳ, coriolis, timestepper)
    i, j = @index(Global, NTuple)
    k_top = grid.Nz+1

    Hᶜᶠ = y_column_depth(i, j, k_top, grid, filled_halos, η)
    ∂yᵣ = y_derivative_operator(filled_halos)
    Gⱽˢ = slow_forcing(i, j, Gⱽ, Gⱽᶜ, w, sᵐ)
    Cⱽ  = barotropic_y_coriolis(i, j, k_top, grid, coriolis, U, Uʳ, Hᶜᶠ)

    @inbounds begin
        Vᵐ⁺¹ = V[i, j, 1] + Δτ * (- g * Hᶜᶠ * ∂yᵣ(i, j, k_top, grid, η★, timestepper, η) + Gⱽˢ - Cⱽ)
        V[i, j, 1] = Vᵐ⁺¹
        V̅[i, j, 1] += averaging_weight * Vᵐ⁺¹
    end
end

#####
##### Substepper
#####

function barotropic_substepper(timestepper::CoriolisForwardBackwardScheme, free_surface, arch, grid, parameters, substep_arguments)

    η       = free_surface.displacement
    U, V    = free_surface.barotropic_velocities
    Uʳ, Vʳ  = timestepper.reference_transports
    state   = free_surface.filtered_state
    η̅, U̅, V̅ = state.η̅, state.U̅, state.V̅
    Ũ, Ṽ    = state.Ũ, state.Ṽ

    (; Δτᴮ, clock, target_time, F, g, GUⁿ, GVⁿ, Gᵁᶜ, Gⱽᶜ, w, coriolis) = substep_arguments

    filled_halos = substep_filled_halos(free_surface)

    @apply_regionally workspec = Utils.possibly_load_active_cells_map(grid, parameters, false)
    @apply_regionally x_velocity_kernel!, _   = configure_kernel(arch, grid, workspec, _split_explicit_barotropic_x_velocity!)
    @apply_regionally y_velocity_kernel!, _   = configure_kernel(arch, grid, workspec, _split_explicit_barotropic_y_velocity!)
    @apply_regionally free_surface_kernel!, _ = configure_kernel(arch, grid, workspec, _split_explicit_free_surface!)

    U_args = (grid, filled_halos, Δτᴮ, η, U, V, GUⁿ, Gᵁᶜ, w, g, U̅, Vʳ, coriolis, timestepper)
    V_args = (grid, filled_halos, Δτᴮ, η, U, V, GVⁿ, Gⱽᶜ, w, g, V̅, Uʳ, coriolis, timestepper)
    η_args = (grid, filled_halos, Δτᴮ, η, U, V, F, clock, η̅, Ũ, Ṽ, timestepper)

    @apply_regionally converted_U_args = convert_to_device(arch, U_args)
    @apply_regionally converted_V_args = convert_to_device(arch, V_args)
    @apply_regionally converted_η_args = convert_to_device(arch, η_args)

    barotropic_model_fields = (; U, V, η)

    x_velocity_halos   = barotropic_halo_arguments(free_surface, arch, grid, barotropic_model_fields, (U, ))
    y_velocity_halos   = barotropic_halo_arguments(free_surface, arch, grid, barotropic_model_fields, (V, ))
    free_surface_halos = barotropic_halo_arguments(free_surface, arch, grid, barotropic_model_fields, (η, ))

    face_pins = configure_face_pins(arch, grid, U, V, free_surface.boundary_transport, target_time)

    return (; free_surface_kernel!,
              x_velocity_kernel!,
              y_velocity_kernel!,
              η_args = converted_η_args,
              U_args = converted_U_args,
              V_args = converted_V_args,
              x_velocity_halos,
              y_velocity_halos,
              free_surface_halos,
              face_pins,
              barotropic_model_fields,
              Δτᴮ)
end

function barotropic_substep!(::CoriolisForwardBackwardScheme, substepper, arch, substep_clock, averaging_weight, transport_weight, sᵐ, halo_exchange)

    (; barotropic_model_fields, Δτᴮ) = substepper
    (; U, V, η) = barotropic_model_fields

    fill_barotropic_halos!(arch, substep_clock, substepper.free_surface_halos, halo_exchange)
    @apply_regionally cache_boundary_conditions!((U, V, η), substep_clock, barotropic_model_fields)

    @apply_regionally apply_barotropic_kernel!(substepper.x_velocity_kernel!, substepper.U_args, averaging_weight, sᵐ)
    @apply_regionally step_boundary_conditions!((U,), substep_clock, barotropic_model_fields, Δτᴮ)
    fill_barotropic_halos!(arch, substep_clock, substepper.x_velocity_halos, halo_exchange)

    @apply_regionally apply_barotropic_kernel!(substepper.y_velocity_kernel!, substepper.V_args, averaging_weight, sᵐ)
    @apply_regionally step_boundary_conditions!((V,), substep_clock, barotropic_model_fields, Δτᴮ)
    fill_barotropic_halos!(arch, substep_clock, substepper.y_velocity_halos, halo_exchange)

    pin_barotropic_faces!(substepper.face_pins)
    @apply_regionally apply_barotropic_kernel!(substepper.free_surface_kernel!, substepper.η_args, averaging_weight, transport_weight)
    @apply_regionally step_boundary_conditions!((η,), substep_clock, barotropic_model_fields, Δτᴮ)

    return nothing
end
