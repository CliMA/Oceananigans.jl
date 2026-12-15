# Uniform tracers under an oscillating free surface on a z-star grid, in Float32 and Float64.
#
# A Gaussian bump of the free surface over a ridge sloshes as barotropic gravity waves, so the
# stretching perturbation `ε = η / h` of every column oscillates. The thickness-weighted tracer
# update then adds `Δt G - (εⁿ⁺¹ - εⁿ) c` to each tracer, which vanishes for a uniform tracer.
# The script records how far uniform tracers of 1.5 and 35 depart from uniform, in units in the
# last place, on flat-bottom, grid-fitted and partial-cell grids and with every time stepper.
#
# Run with
#
#     julia --project=validation/single_precision validation/single_precision/uniform_tracer.jl

using Oceananigans
using Oceananigans.Units
using Oceananigans.Grids: MutableVerticalDiscretization
using Printf
using TOML

include("single_precision_utils.jl")

const column_depth = 4000
const domain_extent = 640kilometers
const Δt = 2minutes
const total_steps = 2000
const uniform_values = (T = 1.5, S = 35)

function oscillating_grid(FT, bottom)
    faces = collect(range(-column_depth, 0, length=11))
    grid = RectilinearGrid(CPU(), FT; size = (32, 32, 10), x = (0, domain_extent), y = (0, domain_extent),
                           z = MutableVerticalDiscretization(faces), halo = (4, 4, 4),
                           topology = (Periodic, Bounded, Bounded))

    ridge(x, y) = -column_depth + 3000 * exp(-((x - domain_extent / 3)^2 + (y - domain_extent / 2)^2) / (80kilometers)^2)

    bottom === :grid_fitted && return ImmersedBoundaryGrid(grid, GridFittedBottom(ridge))
    bottom === :partial_cell && return ImmersedBoundaryGrid(grid, PartialCellBottom(ridge))
    return grid
end

function oscillating_model(FT, bottom, timestepper)
    return with_default_float_type(FT) do
        grid = oscillating_grid(FT, bottom)
        model = HydrostaticFreeSurfaceModel(grid; timestepper, tracers = (:T, :S), buoyancy = nothing,
                                            free_surface = SplitExplicitFreeSurface(grid; substeps = 30),
                                            tracer_advection = WENO(order = 5))

        bump(x, y, z) = exp(-((x - domain_extent / 2)^2 + (y - domain_extent / 2)^2) / (100kilometers)^2)
        set!(model; uniform_values..., η = bump)
        model
    end
end

# Wet cells only: immersed cells are not stepped
function wet_values(c)
    grid = c.grid
    wet = Array(interior(compute!(Field(KernelFunctionOperation{Center, Center, Center}(wet_cell, grid))))) .== 1
    return Array(interior(c))[wet]
end

@inline wet_cell(i, j, k, grid) = !Oceananigans.Grids.inactive_node(i, j, k, grid, Center(), Center(), Center())

function uniform_tracer_departure(FT, bottom, timestepper)
    model = oscillating_model(FT, bottom, timestepper)
    largest_departure = Dict(name => 0.0 for name in keys(uniform_values))
    largest_stretching = 0.0
    stretching_range = [Inf, -Inf]

    for step in 1:total_steps
        time_step!(model, Δt)

        for (name, value) in pairs(uniform_values)
            departure = maximum(abs, Float64.(wet_values(model.tracers[name])) .- value) / eps(FT(value))
            largest_departure[name] = max(largest_departure[name], departure)
        end

        ε = Float64(model.grid.z.ηⁿ[16, 16, 1]) / column_depth
        stretching_range .= (min(stretching_range[1], ε), max(stretching_range[2], ε))
    end

    results = Dict{String, Any}("stretching_perturbation_range_at_the_bump" => stretching_range)

    for name in keys(uniform_values)
        results["largest_departure_of_$(name)_in_ulp"] = largest_departure[name]
        results["final_departure_of_$(name)_in_ulp"] =
            maximum(abs, Float64.(wet_values(model.tracers[name])) .- uniform_values[name]) / eps(FT(uniform_values[name]))
    end

    return results
end

results = Dict{String, Any}("time_step" => Δt, "total_steps" => total_steps,
                            "uniform_values" => Dict(string(name) => value for (name, value) in pairs(uniform_values)))

for bottom in (:flat, :grid_fitted, :partial_cell), timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3, :SSPRungeKutta3)
    name = "$(bottom)_$(timestepper)"
    results[name] = Dict("Float32" => uniform_tracer_departure(Float32, bottom, timestepper),
                         "Float64" => uniform_tracer_departure(Float64, bottom, timestepper))

    @printf("%-35s largest departure from uniform, in ulp: Float32 T %.3g, S %.3g; Float64 T %.3g, S %.3g\n", name,
            results[name]["Float32"]["largest_departure_of_T_in_ulp"], results[name]["Float32"]["largest_departure_of_S_in_ulp"],
            results[name]["Float64"]["largest_departure_of_T_in_ulp"], results[name]["Float64"]["largest_departure_of_S_in_ulp"])
end

write_baseline("uniform_tracer", results)
