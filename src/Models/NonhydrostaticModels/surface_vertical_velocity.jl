using Oceananigans.BuoyancyFormulations: z_dot_g_bᶜᶜᶜ
using Oceananigans.Utils: KernelParameters, launch!

# With a free surface, `w` at `k = Nz + 1` is prognostic but sits outside the `:xyz` kernels.
# When there is no `pHY′`, `pNHS` has to balance the buoyancy, so `w` needs to feel it at the
# surface too. Otherwise the pressure in the top cell is off by half a cell of buoyancy.
surface_w_feels_buoyancy(model) = surface_w_feels_buoyancy(model.free_surface, model.pressures.pHY′, model.buoyancy)
surface_w_feels_buoyancy(free_surface, pHY′, buoyancy) = false
surface_w_feels_buoyancy(free_surface, ::Nothing, buoyancy) = !isnothing(free_surface) && !isnothing(buoyancy)

surface_w_parameters(grid) = KernelParameters(1:grid.Nx, 1:grid.Ny, grid.Nz+1:grid.Nz+1)

function compute_surface_w_tendency!(model)
    surface_w_feels_buoyancy(model) || return nothing
    launch!(model.architecture, model.grid, surface_w_parameters(model.grid), _compute_surface_w_tendency!,
            model.timestepper.Gⁿ.w, model.grid, model.buoyancy, model.tracers)
    return nothing
end

# Uses the buoyancy of the top cell, like `_update_hydrostatic_pressure!`
@kernel function _compute_surface_w_tendency!(Gw, grid, buoyancy, tracers)
    i, j, k = @index(Global, NTuple)
    @inbounds Gw[i, j, k] = z_dot_g_bᶜᶜᶜ(i, j, k-1, grid, buoyancy, tracers)
end

function step_surface_w!(model, _step_field!, coefficients...)
    surface_w_feels_buoyancy(model) || return nothing
    launch!(model.architecture, model.grid, surface_w_parameters(model.grid), _step_field!,
            model.velocities.w, coefficients..., model.timestepper.Gⁿ.w, model.timestepper.G⁻.w)
    return nothing
end

function cache_surface_w_tendency!(model)
    surface_w_feels_buoyancy(model) || return nothing
    launch!(model.architecture, model.grid, surface_w_parameters(model.grid), _cache_field_tendencies!,
            model.timestepper.G⁻.w, model.timestepper.Gⁿ.w)
    return nothing
end
