using TOML

rms(x) = sqrt(sum(abs2, x) / length(x))

# Closures, buoyancy and Coriolis store parameters in `Oceananigans.defaults.FloatType`, not the grid's float type
function with_default_float_type(build, FT)
    previous_float_type = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT
    try
        return build()
    finally
        Oceananigans.defaults.FloatType = previous_float_type
    end
end

const baselines_directory = joinpath(@__DIR__, "baselines")

function write_baseline(name, results)
    mkpath(baselines_directory)
    filepath = joinpath(baselines_directory, name * ".toml")
    open(io -> TOML.print(io, results; sorted=true), filepath, "w")
    @info "Wrote $filepath"
    return filepath
end
