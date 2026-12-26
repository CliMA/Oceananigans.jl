include(joinpath(@__DIR__, "sharding_test_utils.jl"))
using Test

function time_step_sharded_model(arch)

    model = sharding_test_model(arch)
    Δt = model.clock.last_Δt
    compile_options = Base.get_extension(Oceananigans, :OceananigansReactantExt).reactant_compile_options(arch)

    @info "Compiling first_time_step..."
    r_first_time_step! = @compile compile_options=compile_options first_time_step!(model, Δt)

    @info "Compiling time_step..."
    r_time_step! = @compile compile_options=compile_options time_step!(model, Δt)

    @info "Running first time step..."
    r_first_time_step!(model, Δt)

    @info "Running time step..."
    for N in 2:100
        r_time_step!(model, Δt)
    end

    return model
end

function run_and_save(arch, filename)
    model = time_step_sharded_model(arch)

    u = interior(model.velocities.u, :, :, 10)
    v = interior(model.velocities.v, :, :, 10)
    c = interior(model.tracers.c, :, :, 10)
    η = interior(model.free_surface.displacement, :, :, 1)

    jldsave(filename; u=Array(u), v=Array(v), c=Array(c), η=Array(η))

    return nothing
end

# No Reactant.Distributed.initialize() needed for single-process
# sharding with virtual devices (--xla_force_host_platform_device_count).
# See GB-25 sharding_utils.jl.

arch = Distributed(ReactantState(), partition = Partition(2, 2))
run_and_save(arch, "distributed_pencil_llg.jld2")

distinct_shards(array) = length(unique(Reactant.ancestor(array).sharding.device_to_array_slices))

@testset "LatitudeLongitudeGrid moved to $(arch.ranks) devices, $label" for (label, longitude, latitude) in
        (("evenly spaced", (0, 360), (-90, 90)), ("stretched", collect(360 .* range(0, 1; length = 41) .^ 1.1), collect(80 .* sin.(range(-π/2, π/2; length = 41)))))

    host_grid = LatitudeLongitudeGrid(CPU(); size = (40, 40, 4), halo = (4, 4, 4), z = (0, 1), longitude, latitude)
    moved = on_architecture(arch, host_grid)
    built = LatitudeLongitudeGrid(arch; size = (40, 40, 4), halo = (4, 4, 4), z = (0, 1), longitude, latitude)

    for name in (:λᶜᵃᵃ, :φᵃᶜᵃ, :Δφᵃᶜᵃ, :Δxᶜᶜᵃ, :Δxᶠᶠᵃ, :Δyᶜᶠᵃ, :Azᶜᶜᵃ, :Az⁻¹ᶜᶜᵃ)
        getfield(host_grid, name) isa Number && continue
        a, b, c = (parent(getfield(grid, name)) for grid in (host_grid, moved, built))
        @test Array(b) == Array(a)
        a isa AbstractRange || @test distinct_shards(b) == distinct_shards(c)
    end
end
