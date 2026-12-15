# Float32 versus Float64 errors from cancellation in three places in the code:
#
#   1. TEOS-10 density anomaly `ρ′ = r′(τ, s, ζ) - reference_density` (SeawaterPolynomials),
#   2. the z-star stretching perturbation `ε = η / h` and factor `σ = 1 + ε` (`update_grid_scaling!`),
#   3. the z-star grid slopes `∂x_z…` / `∂y_z…` on mutable grids.
#
# Float32 and Float64 are given identical (Float32-representable) inputs, so every
# difference below comes from arithmetic, not from rounding the inputs.
#
# Run with
#
#     julia --project=validation/single_precision validation/single_precision/cancellation_errors.jl

using Oceananigans
using Oceananigans.Grids: MutableVerticalDiscretization
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Models.HydrostaticFreeSurfaceModels: update_zstar_scaling!
using Oceananigans.Operators: ∂x_zᶠᶜᶜ, ∂x_zᶜᶜᶜ, ∂x_zᶠᶜᶠ, ∂x_zᶜᶠᶜ, ∂x_zᶠᶠᶜ, ∂x_zᶜᶜᶠ, ∂x_zᶜᶠᶠ,
                              ∂y_zᶜᶠᶜ, ∂y_zᶜᶜᶜ, ∂y_zᶜᶠᶠ, ∂y_zᶠᶜᶜ, ∂y_zᶠᶠᶜ, ∂y_zᶜᶜᶠ, ∂y_zᶠᶜᶠ
using SeawaterPolynomials: ρ′
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState
using Printf
using Random
using Statistics
using TOML

include("single_precision_utils.jl")

#####
##### 1. TEOS-10 ρ′
#####

function density_anomaly_errors(; temperature_range, salinity_range, depth_range,
                                  temperature_contrast = 0.01, samples = 100_000, seed = 42)
    rng = Xoshiro(seed)
    uniform_sample(range) = Float32.(range[1] .+ (range[2] - range[1]) .* rand(rng, samples))

    T = uniform_sample(temperature_range)
    S = uniform_sample(salinity_range)
    Z = uniform_sample(depth_range)
    T⁺ = T .+ Float32(temperature_contrast)

    float32_equation_of_state = TEOS10EquationOfState(Float32)
    float64_equation_of_state = TEOS10EquationOfState(Float64)

    ρ′₃₂ = ρ′.(T, S, Z, Ref(float32_equation_of_state))
    ρ′₆₄ = ρ′.(Float64.(T), Float64.(S), Float64.(Z), Ref(float64_equation_of_state))

    Δρ₃₂ = ρ′.(T⁺, S, Z, Ref(float32_equation_of_state)) .- ρ′₃₂
    Δρ₆₄ = ρ′.(Float64.(T⁺), Float64.(S), Float64.(Z), Ref(float64_equation_of_state)) .- ρ′₆₄

    absolute_error = Float64.(ρ′₃₂) .- ρ′₆₄
    contrast_error = Float64.(Δρ₃₂) .- Δρ₆₄

    return Dict("temperature_range" => collect(temperature_range),
                "salinity_range" => collect(salinity_range),
                "depth_range" => collect(depth_range),
                "temperature_contrast" => temperature_contrast,
                "samples" => samples,
                "mean_density_anomaly" => mean(ρ′₆₄),
                "rms_absolute_error" => rms(absolute_error),
                "maximum_absolute_error" => maximum(abs, absolute_error),
                "mean_absolute_error" => mean(absolute_error),
                "rms_contrast" => rms(Δρ₆₄),
                "rms_contrast_error" => rms(contrast_error),
                "relative_rms_contrast_error" => rms(contrast_error) / rms(Δρ₆₄),
                "median_relative_contrast_error" => median(abs.(contrast_error) ./ abs.(Δρ₆₄)))
end

#####
##### 2. ε = η / h, σ = 1 + ε and 3. grid slopes
#####

const column_depth = 4000
const vertical_levels = 20
const horizontal_spacing = 10e3
const horizontal_size = 64

function mutable_test_grid(FT)
    Lx = horizontal_size * horizontal_spacing
    r = collect(range(-column_depth, 0, length=vertical_levels+1))
    return RectilinearGrid(CPU(), FT;
                           size = (horizontal_size, horizontal_size, vertical_levels),
                           x = (0, Lx), y = (0, Lx),
                           z = MutableVerticalDiscretization(r),
                           halo = (3, 3, 3),
                           topology = (Bounded, Bounded, Bounded))
end

free_surface_field(grid) = Field{Center, Center, Face}(grid; indices=(:, :, size(grid, 3)+1))

function scaled_grid(FT, η₃₂)
    grid = mutable_test_grid(FT)
    η = free_surface_field(grid)
    set!(η, reshape(FT.(η₃₂), size(η)))
    fill_halo_regions!(η)
    update_zstar_scaling!(grid, η)
    return grid
end

stretching(grid, name) = Float64.(getproperty(grid.z, name)[1:horizontal_size, 1:horizontal_size, 1])

# `ε` is stored. `σ - 1` recovered from the stored `σ` is limited by the rounding of `σ` to eps(1) / 2.
stretching_perturbation(grid, name) = first(string(name)) == 'ε' ? stretching(grid, name) : stretching(grid, name) .- 1

function stretching_factor_errors(; maximum_displacement = 1, seed = 42)
    rng = Xoshiro(seed)
    η₃₂ = Float32.(maximum_displacement .* (2 .* rand(rng, horizontal_size, horizontal_size) .- 1))

    float32_grid = scaled_grid(Float32, η₃₂)
    float64_grid = scaled_grid(Float64, η₃₂)

    results = Dict{String, Any}("column_depth" => column_depth,
                                "maximum_displacement" => maximum_displacement)

    # Interior columns only: face values on Bounded edges use halo-extrapolated η
    inner = 2:horizontal_size-1
    for name in (:εᶜᶜⁿ, :εᶠᶜⁿ, :εᶜᶠⁿ, :εᶠᶠⁿ, :σᶜᶜⁿ, :σᶠᶜⁿ, :σᶜᶠⁿ, :σᶠᶠⁿ)
        ε₃₂ = stretching_perturbation(float32_grid, name)[inner, inner]
        ε₆₄ = stretching_perturbation(float64_grid, name)[inner, inner]
        error = ε₃₂ .- ε₆₄
        results[string(name)] = Dict("relative_rms_error" => rms(error) / rms(ε₆₄),
                                     "median_relative_error" => median(abs.(error) ./ abs.(ε₆₄)),
                                     "rms_absolute_error" => rms(error))
    end

    return results
end

const slope_functions = (
    (∂x_zᶠᶜᶜ, (Face(),   Center(), Center()), :x),
    (∂x_zᶜᶜᶜ, (Center(), Center(), Center()), :x),
    (∂x_zᶠᶜᶠ, (Face(),   Center(), Face()),   :x),
    (∂x_zᶜᶠᶜ, (Center(), Face(),   Center()), :x),
    (∂x_zᶠᶠᶜ, (Face(),   Face(),   Center()), :x),
    (∂x_zᶜᶜᶠ, (Center(), Center(), Face()),   :x),
    (∂x_zᶜᶠᶠ, (Center(), Face(),   Face()),   :x),
    (∂y_zᶜᶠᶜ, (Center(), Face(),   Center()), :y),
    (∂y_zᶜᶜᶜ, (Center(), Center(), Center()), :y),
    (∂y_zᶜᶠᶠ, (Center(), Face(),   Face()),   :y),
    (∂y_zᶠᶜᶜ, (Face(),   Center(), Center()), :y),
    (∂y_zᶠᶠᶜ, (Face(),   Face(),   Center()), :y),
    (∂y_zᶜᶜᶠ, (Center(), Center(), Face()),   :y),
    (∂y_zᶠᶜᶠ, (Face(),   Face(),   Face()),   :y))

function evaluate_slope(grid, slope, location)
    LX, LY, LZ = typeof.(location)
    operation = KernelFunctionOperation{LX, LY, LZ}(slope, grid)
    return Float64.(Array(interior(compute!(Field(operation)))))
end

function sloped_free_surface(surface_slope, direction)
    x₃₂ = Float32.(xnodes(mutable_test_grid(Float32), Center()))
    centre = Float32(horizontal_size * horizontal_spacing / 2)
    profile = Float32.(surface_slope .* (Float64.(x₃₂) .- centre))
    return direction === :x ? repeat(profile, 1, horizontal_size) : repeat(profile', horizontal_size, 1)
end

function grid_slope_errors(; surface_slope = 1e-6, reference_height = -3000)
    results = Dict{String, Any}("surface_slope" => surface_slope,
                                "horizontal_spacing" => horizontal_spacing,
                                "column_depth" => column_depth,
                                "reference_height" => reference_height)

    for direction in (:x, :y)
        η₃₂ = sloped_free_surface(surface_slope, direction)
        float32_grid = scaled_grid(Float32, η₃₂)
        float64_grid = scaled_grid(Float64, η₃₂)

        for (slope, location, slope_direction) in slope_functions
            slope_direction === direction || continue
            s₃₂ = evaluate_slope(float32_grid, slope, location)
            s₆₄ = evaluate_slope(float64_grid, slope, location)

            r = Float64.(rnodes(float64_grid, location[3]))
            exact = surface_slope .* (1 .+ r ./ column_depth)
            k★ = argmin(abs.(r .- reference_height))

            # Stay two cells away from the Bounded edges, where halo values of η are not sloped
            Nx, Ny, _ = size(s₆₄)
            inner_x = direction === :x ? (3:Nx-2) : (1:Nx)
            inner_y = direction === :y ? (3:Ny-2) : (1:Ny)

            level_errors = map(1:length(r)) do k
                error = s₃₂[inner_x, inner_y, k] .- s₆₄[inner_x, inner_y, k]
                rms(error) / abs(exact[k])
            end

            reference_error = s₆₄[inner_x, inner_y, k★] .- exact[k★]

            results[string(nameof(slope))] = Dict(
                "level_reference_heights" => r,
                "relative_rms_error_by_level" => level_errors,
                "evaluation_height" => r[k★],
                "relative_rms_error_at_evaluation_height" => level_errors[k★],
                "float64_relative_error_against_exact_slope" => rms(reference_error) / abs(exact[k★]))
        end
    end

    return results
end

#####
##### Run and record
#####

results = Dict{String, Any}()

results["density_anomaly"] = Dict(
    "deep" => density_anomaly_errors(temperature_range = (0, 4),
                                     salinity_range = (34.6, 35),
                                     depth_range = (-5000, -1000)),
    "global" => density_anomaly_errors(temperature_range = (-2, 30),
                                       salinity_range = (30, 38),
                                       depth_range = (-5500, 0)))

results["stretching_factor"] = Dict(
    "displacement_1m" => stretching_factor_errors(maximum_displacement = 1),
    "displacement_10cm" => stretching_factor_errors(maximum_displacement = 0.1))

results["grid_slope"] = grid_slope_errors()

for (name, sample) in results["density_anomaly"]
    @printf("ρ′ [%s]: rms abs error %.2e kg/m³ (max %.2e); 0.01 K contrast rms relative error %.2e\n",
            name, sample["rms_absolute_error"], sample["maximum_absolute_error"],
            sample["relative_rms_contrast_error"])
end

for (name, sample) in results["stretching_factor"]
    @printf("ε [%s]: relative rms error %.2e (εᶜᶜ), %.2e (εᶠᶠ); σ - 1 from the stored σ: %.2e (σᶜᶜ)\n",
            name, sample["εᶜᶜⁿ"]["relative_rms_error"], sample["εᶠᶠⁿ"]["relative_rms_error"],
            sample["σᶜᶜⁿ"]["relative_rms_error"])
end

for name in sort(filter(name -> results["grid_slope"][name] isa Dict, collect(keys(results["grid_slope"]))))
    slope = results["grid_slope"][name]
    @printf("%s at r = %.0f m: relative rms error %.2e (Float64 vs exact %.1e)\n", name,
            slope["evaluation_height"], slope["relative_rms_error_at_evaluation_height"],
            slope["float64_relative_error_against_exact_slope"])
end

write_baseline("cancellation", results)
