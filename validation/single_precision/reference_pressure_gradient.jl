# Float32 versus Float64 errors in the horizontal gradient of the hydrostatic pressure anomaly, as it
# enters the momentum tendencies of a `HydrostaticFreeSurfaceModel` on a z-star grid with a non-flat
# free surface, with the TEOS-10 equation of state (old path) and with the re-centered TEOS-10
# equation of state (new path, Stages 1b and 1c), whose reference state on each level is the
# horizontal mean of the sample.
#
# The old path is `∂xᶠᶜᶜ(pHY′)`. The new path is `∂xᶠᶜᶜ(pHY′) + reference_pressure_x_gradient`, where
# `pHY′` is integrated from the buoyancy relative to the reference state and the second term restores
# the pressure gradient of the reference state on tilted levels. Both are summed in the float type
# of the model, inside a kernel, as in the tendencies.
#
# Float32 and Float64 are given identical (Float32-representable) temperature, salinity, grid
# and free surface, so every difference comes from arithmetic, not from rounding the inputs.
#
# Run with
#
#     julia --project=validation/single_precision validation/single_precision/reference_pressure_gradient.jl

using Oceananigans
using Oceananigans.Grids: MutableVerticalDiscretization
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.BuoyancyFormulations: reference_pressure_x_gradient, reference_pressure_y_gradient
using Oceananigans.Models.HydrostaticFreeSurfaceModels: update_zstar_scaling!
using Oceananigans.Operators: ∂x_zᶠᶜᶜ, ∂xᶠᶜᶜ, ∂y_zᶜᶠᶜ, ∂yᶜᶠᶜ
using Oceananigans.TimeSteppers: update_state!
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState, RecenteredTEOS10EquationOfState
using Printf
using TOML

include("single_precision_utils.jl")

const horizontal_size = (100, 50)
const vertical_levels = 20
const horizontal_spacing = 10e3

function sample_grid(FT, depth)
    Nx, Ny = horizontal_size
    faces = collect(range(-depth, 0, length=vertical_levels+1))

    return RectilinearGrid(CPU(), FT; size = (Nx, Ny, vertical_levels), z = MutableVerticalDiscretization(faces),
                           x = (0, Nx * horizontal_spacing), y = (0, Ny * horizontal_spacing),
                           halo = (4, 4, 4), topology = (Periodic, Bounded, Bounded))
end

# Stratification with eddies of amplitude `temperature_anomaly` at the surface, decaying with depth,
# and a free surface of amplitude `displacement`
function sample_state(depth; temperature_anomaly, salinity_anomaly, displacement)
    grid = sample_grid(Float64, depth)
    Lx, Ly = grid.Lx, grid.Ly

    eddies(x, y) = sin(4π * x / Lx) * cos(3π * y / Ly) + 0.5 * cos(10π * x / Lx + 1) * sin(4π * y / Ly)

    T(x, y, z) = 2 + 18 * exp(z / 800) + temperature_anomaly * eddies(x, y) * exp(z / 1500)
    S(x, y, z) = 34.7 + 0.8 * exp(z / 500) + salinity_anomaly * eddies(y * Lx / Ly, x * Ly / Lx) * exp(z / 1500)
    η(x, y) = displacement * (eddies(x, y) + 0.3 * sin(2π * x / Lx))

    temperature = CenterField(grid)
    salinity = CenterField(grid)
    free_surface = Field{Center, Center, Nothing}(grid)
    set!(temperature, T)
    set!(salinity, S)
    set!(free_surface, η)

    return (T = Float32.(interior(temperature)), S = Float32.(interior(salinity)), η = Float32.(interior(free_surface)))
end

function sample_model(FT, depth, state, equation_of_state_kind)
    return with_default_float_type(FT) do
        grid = sample_grid(FT, depth)

        equation_of_state = equation_of_state_kind === :recentered ?
            RecenteredTEOS10EquationOfState(grid, state.T, state.S) : TEOS10EquationOfState(FT)

        model = HydrostaticFreeSurfaceModel(grid; buoyancy = SeawaterBuoyancy(; equation_of_state), tracers = (:T, :S),
                                            free_surface = SplitExplicitFreeSurface(grid; substeps = 20))

        set!(model, T = FT.(state.T), S = FT.(state.S), η = FT.(state.η))
        fill_halo_regions!(model.free_surface.displacement)
        update_zstar_scaling!(grid, model.free_surface.displacement)
        update_state!(model)
        model
    end
end

@inline pressure_x_gradient(i, j, k, grid, p, buoyancy) = ∂xᶠᶜᶜ(i, j, k, grid, p) + reference_pressure_x_gradient(i, j, k, grid, buoyancy)
@inline pressure_y_gradient(i, j, k, grid, p, buoyancy) = ∂yᶜᶠᶜ(i, j, k, grid, p) + reference_pressure_y_gradient(i, j, k, grid, buoyancy)

evaluate(location, f, grid, arguments...) =
    Float64.(Array(interior(compute!(Field(KernelFunctionOperation{location...}(f, grid, arguments...))))))

# Interior faces in y only: the faces on the walls carry no tendency
function pressure_gradients(model)
    grid = model.grid
    p = model.pressure.pHY′
    Ny = size(grid, 2)

    return (x = evaluate((Face, Center, Center), pressure_x_gradient, grid, p, model.buoyancy),
            y = evaluate((Center, Face, Center), pressure_y_gradient, grid, p, model.buoyancy)[:, 2:Ny, :],
            reference_x = evaluate((Face, Center, Center), reference_pressure_x_gradient, grid, model.buoyancy),
            reference_y = evaluate((Center, Face, Center), reference_pressure_y_gradient, grid, model.buoyancy)[:, 2:Ny, :],
            slope_x = evaluate((Face, Center, Center), ∂x_zᶠᶜᶜ, grid),
            slope_y = evaluate((Center, Face, Center), ∂y_zᶜᶠᶜ, grid)[:, 2:Ny, :])
end

function pressure_gradient_errors(; depth, temperature_anomaly, salinity_anomaly, displacement)
    state = sample_state(depth; temperature_anomaly, salinity_anomaly, displacement)

    old₆₄ = pressure_gradients(sample_model(Float64, depth, state, :teos10))
    old₃₂ = pressure_gradients(sample_model(Float32, depth, state, :teos10))
    new₆₄ = pressure_gradients(sample_model(Float64, depth, state, :recentered))
    new₃₂ = pressure_gradients(sample_model(Float32, depth, state, :recentered))

    relative_rms_error(a, b) = rms(a .- b) / rms(b)
    bottom(a) = a[:, :, 1]

    results = Dict{String, Any}("depth" => depth,
                                "temperature_anomaly" => temperature_anomaly,
                                "salinity_anomaly" => salinity_anomaly,
                                "displacement" => displacement)

    for direction in (:x, :y)
        truth = old₆₄[direction]
        reference = Symbol(:reference_, direction)

        results["rms_$(direction)_gradient"] = rms(truth)
        results["rms_bottom_$(direction)_gradient"] = rms(bottom(truth))
        results["rms_reference_$(direction)_gradient"] = rms(new₆₄[reference])

        results["old_relative_rms_$(direction)_error"] = relative_rms_error(old₃₂[direction], truth)
        results["new_relative_rms_$(direction)_error"] = relative_rms_error(new₃₂[direction], truth)
        results["old_relative_rms_bottom_$(direction)_error"] = relative_rms_error(bottom(old₃₂[direction]), bottom(truth))
        results["new_relative_rms_bottom_$(direction)_error"] = relative_rms_error(bottom(new₃₂[direction]), bottom(truth))

        # The reference pressure term alone, the grid slope that both paths multiply by the vertical
        # pressure gradient (limited by differencing heights until the z-star metrics are reformulated),
        # and the Float64 equivalence of the two paths
        slope = Symbol(:slope_, direction)
        results["reference_relative_rms_$(direction)_error"] = relative_rms_error(new₃₂[reference], new₆₄[reference])
        results["slope_relative_rms_$(direction)_error"] = relative_rms_error(new₃₂[slope], new₆₄[slope])
        results["float64_new_relative_rms_$(direction)_difference"] = relative_rms_error(new₆₄[direction], truth)
    end

    return results
end

#####
##### Run and record
#####

results = Dict{String, Any}(
    "eddying" => pressure_gradient_errors(depth = 4000, temperature_anomaly = 2, salinity_anomaly = 0.2, displacement = 0.5),
    "quiescent" => pressure_gradient_errors(depth = 4000, temperature_anomaly = 0.02, salinity_anomaly = 0.002, displacement = 0.05),
    "quiescent_deep" => pressure_gradient_errors(depth = 5500, temperature_anomaly = 0.02, salinity_anomaly = 0.002, displacement = 0.5))

for name in sort(collect(keys(results))), direction in (:x, :y)
    sample = results[name]
    @printf("%-15s %s-gradient rms %.2e m/s²; Float32 relative rms error: old %.2e, new %.2e (bottom level: old %.2e, new %.2e); reference term %.2e; grid slope %.2e; Float64 new versus old %.2e\n",
            name, direction, sample["rms_$(direction)_gradient"],
            sample["old_relative_rms_$(direction)_error"], sample["new_relative_rms_$(direction)_error"],
            sample["old_relative_rms_bottom_$(direction)_error"], sample["new_relative_rms_bottom_$(direction)_error"],
            sample["reference_relative_rms_$(direction)_error"], sample["slope_relative_rms_$(direction)_error"],
            sample["float64_new_relative_rms_$(direction)_difference"])
end

write_baseline("reference_pressure_gradient", results)
