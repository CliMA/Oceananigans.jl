# Float32 versus Float64 errors in the buoyancy difference between neighbouring cells, computed
# through the Oceananigans buoyancy functions (`buoyancy_perturbationᶜᶜᶜ` in a kernel) on a grid,
# with the TEOS-10 equation of state (old path) and with the re-centered TEOS-10 equation of
# state (new path, Stage 1b), whose reference state on each level is the horizontal mean of the
# sample.
#
# Each pair of neighbouring cells in x has the same salinity and a temperature contrast of 0.01 K.
# Float32 and Float64 are given identical (Float32-representable) temperature, salinity, grid
# and free surface, so every difference comes from arithmetic, not from rounding the inputs.
#
# Run with
#
#     julia --project=validation/single_precision validation/single_precision/perturbation_buoyancy.jl

using Oceananigans
using Oceananigans.Grids: MutableVerticalDiscretization
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.BuoyancyFormulations: buoyancy_perturbationᶜᶜᶜ, reference_buoyancy
using Oceananigans.Models.HydrostaticFreeSurfaceModels: update_zstar_scaling!
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState, RecenteredTEOS10EquationOfState
using Printf
using Random
using Statistics
using TOML

include("single_precision_utils.jl")

const horizontal_size = (100, 50)
const vertical_levels = 20
const horizontal_spacing = 10e3

function sample_grid(FT, depth_range, vertical_coordinate)
    Nx, Ny = horizontal_size
    faces = collect(range(depth_range[1], depth_range[2], length=vertical_levels+1))
    z = vertical_coordinate === :zstar ? MutableVerticalDiscretization(faces) : faces

    return RectilinearGrid(CPU(), FT; size = (Nx, Ny, vertical_levels), z,
                           x = (0, Nx * horizontal_spacing), y = (0, Ny * horizontal_spacing),
                           halo = (3, 3, 3), topology = (Periodic, Periodic, Bounded))
end

function displace!(grid, η₃₂)
    η = Field{Center, Center, Face}(grid; indices=(:, :, size(grid, 3)+1))
    set!(η, reshape(eltype(grid).(η₃₂), size(η)))
    fill_halo_regions!(η)
    update_zstar_scaling!(grid, η)
    return grid
end

function buoyancy_field(grid, buoyancy, T₃₂, S₃₂)
    FT = eltype(grid)
    T = CenterField(grid)
    S = CenterField(grid)
    set!(T, FT.(T₃₂))
    set!(S, FT.(S₃₂))
    fill_halo_regions!((T, S))
    operation = KernelFunctionOperation{Center, Center, Center}(buoyancy_perturbationᶜᶜᶜ, grid, buoyancy, (; T, S))
    return Float64.(Array(interior(compute!(Field(operation)))))
end

function neighbour_contrast_errors(; temperature_range, salinity_range, depth_range, vertical_coordinate = :static,
                                     maximum_displacement = 1, temperature_contrast = 0.01, seed = 42)
    rng = Xoshiro(seed)
    Nx, Ny = horizontal_size
    Nz = vertical_levels
    uniform_sample(range, dims...) = Float32.(range[1] .+ (range[2] - range[1]) .* rand(rng, dims...))

    # Cells 2n - 1 and 2n in x form a pair with the same salinity and temperatures T and T + 0.01 K
    T₃₂ = uniform_sample(temperature_range, Nx ÷ 2, Ny, Nz)
    S₃₂ = uniform_sample(salinity_range, Nx ÷ 2, Ny, Nz)
    T₃₂ = reshape(permutedims(cat(T₃₂, T₃₂ .+ Float32(temperature_contrast), dims=4), (4, 1, 2, 3)), Nx, Ny, Nz)
    S₃₂ = reshape(permutedims(cat(S₃₂, S₃₂, dims=4), (4, 1, 2, 3)), Nx, Ny, Nz)

    # The free surface is uniform within each pair, so that both cells of a pair are at the same height
    η₃₂ = uniform_sample((-maximum_displacement, maximum_displacement), Nx ÷ 2, Ny)
    η₃₂ = repeat(η₃₂, inner=(2, 1))

    grids = map((Float32, Float64)) do FT
        grid = sample_grid(FT, depth_range, vertical_coordinate)
        vertical_coordinate === :zstar ? displace!(grid, η₃₂) : grid
    end

    grid₃₂, grid₆₄ = grids

    teos10₃₂ = SeawaterBuoyancy(Float32, equation_of_state=TEOS10EquationOfState(Float32))
    teos10₆₄ = SeawaterBuoyancy(Float64, equation_of_state=TEOS10EquationOfState(Float64))

    # Reference state: the horizontal mean of the sample on each level
    recentered_eos = RecenteredTEOS10EquationOfState(grid₃₂, T₃₂, S₃₂)
    recentered₃₂ = SeawaterBuoyancy(Float32, equation_of_state=recentered_eos)
    b_ref = reference_buoyancy(recentered₃₂)

    b₆₄ = buoyancy_field(grid₆₄, teos10₆₄, T₃₂, S₃₂)
    b₃₂ = buoyancy_field(grid₃₂, teos10₃₂, T₃₂, S₃₂)
    b″₃₂ = buoyancy_field(grid₃₂, recentered₃₂, T₃₂, S₃₂)

    pair_difference(b) = b[2:2:end, :, :] .- b[1:2:end, :, :]

    Δb₆₄ = pair_difference(b₆₄)
    old_error = pair_difference(b₃₂) .- Δb₆₄
    new_error = pair_difference(b″₃₂) .- Δb₆₄

    old_buoyancy_error = b₃₂ .- b₆₄
    new_buoyancy_error = b″₃₂ .+ reshape(b_ref, 1, 1, Nz) .- b₆₄

    return Dict("temperature_range" => collect(temperature_range),
                "salinity_range" => collect(salinity_range),
                "depth_range" => collect(depth_range),
                "vertical_coordinate" => string(vertical_coordinate),
                "maximum_displacement" => vertical_coordinate === :zstar ? maximum_displacement : 0,
                "temperature_contrast" => temperature_contrast,
                "pairs" => length(Δb₆₄),
                "rms_contrast" => rms(Δb₆₄),
                "old_relative_rms_contrast_error" => rms(old_error) / rms(Δb₆₄),
                "new_relative_rms_contrast_error" => rms(new_error) / rms(Δb₆₄),
                "old_median_relative_contrast_error" => median(abs.(old_error) ./ abs.(Δb₆₄)),
                "new_median_relative_contrast_error" => median(abs.(new_error) ./ abs.(Δb₆₄)),
                "old_rms_buoyancy_error" => rms(old_buoyancy_error),
                "new_rms_buoyancy_error" => rms(new_buoyancy_error))
end

#####
##### Run and record
#####

deep = (temperature_range = (0, 4), salinity_range = (34.6, 35), depth_range = (-5000, -1000))
global_ocean = (temperature_range = (-2, 30), salinity_range = (30, 38), depth_range = (-5500, 0))

results = Dict{String, Any}(
    "deep" => neighbour_contrast_errors(; deep...),
    "deep_zstar" => neighbour_contrast_errors(; deep..., vertical_coordinate = :zstar),
    "global" => neighbour_contrast_errors(; global_ocean...),
    "global_zstar" => neighbour_contrast_errors(; global_ocean..., vertical_coordinate = :zstar))

for name in sort(collect(keys(results)))
    sample = results[name]
    @printf("%-13s 0.01 K contrast rms relative error: old %.2e, new %.2e (median %.2e, %.2e); rms buoyancy error old %.2e, new %.2e m/s²\n",
            name, sample["old_relative_rms_contrast_error"], sample["new_relative_rms_contrast_error"],
            sample["old_median_relative_contrast_error"], sample["new_median_relative_contrast_error"],
            sample["old_rms_buoyancy_error"], sample["new_rms_buoyancy_error"])
end

write_baseline("perturbation_buoyancy", results)
