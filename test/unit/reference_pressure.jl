include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans: prognostic_state
using Oceananigans.BuoyancyFormulations: LevelReferencePressure, reference_buoyancy,
    reference_pressure_x_gradient, reference_pressure_y_gradient
using Oceananigans.Grids: MutableVerticalDiscretization, peripheral_node
using Oceananigans.Models.HydrostaticFreeSurfaceModels: compute_momentum_tendencies!, update_zstar_scaling!
using Oceananigans.Models.NonhydrostaticModels: update_hydrostatic_pressure!
using Oceananigans.Operators: ∂xᶠᶜᶜ, ∂yᶜᶠᶜ
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Utils: getregion, regions
using SeawaterPolynomials.TEOS10: RecenteredTEOS10EquationOfState, TEOS10EquationOfState

#####
##### Float64 equivalence of the momentum tendencies of the re-centered (new) and the TEOS-10 (old)
##### equations of state on grids with a mutable vertical coordinate and a non-flat free surface
#####

const z_faces = [-2000, -1600, -1250, -950, -700, -480, -300, -150, 0]

# Initial conditions as functions of horizontal coordinates scaled to [0, 1]
T̂(ξ, ζ, z) = 4 + 12 * exp(z / 600) + 0.8 * sin(2π * ξ) * exp(z / 1000) + 0.3 * ζ
Ŝ(ξ, ζ, z) = 34.6 + 0.6 * exp(z / 800) - 0.1 * cos(2π * ξ) + 0.05 * ζ
η̂(ξ, ζ, z) = 0.2 + 0.7 * sin(2π * ξ) * cos(π * ζ)
û(ξ, ζ, z) = 0.1 * cos(2π * ξ) * exp(z / 500)
v̂(ξ, ζ, z) = 0.05 * sin(2π * ξ) * sin(π * ζ) * exp(z / 700)
seamount(ξ, ζ) = -2000 + 1200 * exp(-(ξ - 1/2)^2 * 16) + 150 * ζ

scaled(f, ::Val{:rectilinear}) = (x, y, z...) -> f(x / 60e3, y / 50e3, z...)
scaled(f, ::Val{:latitude_longitude}) = (λ, φ, z...) -> f(λ / 60, (φ - 15) / 30, z...)
scaled(f, ::Val{:cubed_sphere}) = (λ, φ, z...) -> f(λ / 360, (φ + 90) / 180, z...)

function reference_pressure_grid(arch, FT, horizontal, bottom; mutable=true)
    z = mutable ? MutableVerticalDiscretization(z_faces) : z_faces
    size = (6, 5, 8)
    halo = (4, 4, 4)
    topology = (Periodic, Bounded, Bounded)

    grid = if horizontal == :rectilinear
        RectilinearGrid(arch, FT; size, halo, topology, z, x=(0, 60e3), y=(0, 50e3))
    elseif horizontal == :latitude_longitude
        LatitudeLongitudeGrid(arch, FT; size, halo, topology, z, longitude=(0, 60), latitude=(15, 45))
    else
        ConformalCubedSphereGrid(arch, FT; panel_size=(6, 6, 8), z, horizontal_direction_halo=4)
    end

    bottom_height = scaled(seamount, Val(horizontal))
    bottom == :grid_fitted && return ImmersedBoundaryGrid(grid, GridFittedBottom(bottom_height))
    bottom == :partial_cell && return ImmersedBoundaryGrid(grid, PartialCellBottom(bottom_height))
    return grid
end

function equation_of_state(grid, horizontal, kind)
    kind == :recentered || return TEOS10EquationOfState(eltype(grid))
    # On a multi-region grid, the reference state is the horizontal mean over the first region
    return RecenteredTEOS10EquationOfState(getregion(grid, 1), scaled(T̂, Val(horizontal)), scaled(Ŝ, Val(horizontal)))
end

# A model with a non-flat free surface, stratification and flow; no warning is expected
function displaced_model(grid, horizontal, equation_of_state_kind; settings...)
    FT = eltype(grid)
    buoyancy = SeawaterBuoyancy(FT; equation_of_state = equation_of_state(grid, horizontal, equation_of_state_kind))
    coriolis = horizontal == :rectilinear ? FPlane(FT, f=1e-4) : HydrostaticSphericalCoriolis(FT)
    model = @test_logs HydrostaticFreeSurfaceModel(grid; buoyancy, coriolis, tracers=(:T, :S), settings...)

    initial_conditions = map(f -> scaled(f, Val(horizontal)), (T=T̂, S=Ŝ, η=η̂, u=û, v=v̂))
    set!(model; initial_conditions...)
    fill_halo_regions!(model.free_surface.displacement)
    @apply_regionally update_zstar_scaling!(model.grid, model.free_surface.displacement)
    update_state!(model)

    return model
end

evaluate(location, f, grid, arguments...) =
    Array(interior(compute!(Field(KernelFunctionOperation{location...}(f, grid, arguments...)))))

@inline activeᶠᶜᶜ(i, j, k, grid) = !peripheral_node(i, j, k, grid, Face(), Center(), Center())
@inline activeᶜᶠᶜ(i, j, k, grid) = !peripheral_node(i, j, k, grid, Center(), Face(), Center())

const u_location = (Face, Center, Center)
const v_location = (Center, Face, Center)

active_nodes(grid) = (u = evaluate(u_location, activeᶠᶜᶜ, grid) .== 1,
                      v = evaluate(v_location, activeᶜᶠᶜ, grid) .== 1)

function momentum_tendencies(model)
    compute_momentum_tendencies!(model, [])
    return (u = Array(interior(model.timestepper.Gⁿ.u)), v = Array(interior(model.timestepper.Gⁿ.v)))
end

reference_terms(model) = (u = evaluate(u_location, reference_pressure_x_gradient, model.grid, model.buoyancy),
                          v = evaluate(v_location, reference_pressure_y_gradient, model.grid, model.buoyancy))

minimum_horizontal_spacing(grid) = min(minimum_xspacing(grid), minimum_yspacing(grid))

"""
Return the maximum difference of the `u` and `v` tendencies of the old and the new model at active nodes,
the maximum magnitude of the reference pressure term of the new model, and the round-off of the old path.

The tendencies differ by the horizontal gradient of the difference between the old pressure and the
new pressure plus the reference pressure, which is the round-off of the old buoyancy integrated over
depth. The old buoyancy is `g r′ / ρᵣ - g`, whose terms are of magnitude `g`, with a round-off of up
to 5 eps(g) = 9e-15 m/s² (measured: 8.4e-15 m/s²). Integrated over the depth `H` this is 5 eps(g) H
at most, and a difference of two such pressures over the horizontal spacing `Δ` errs by up to
10 eps(g) H / Δ. The new path is exact to a much smaller round-off.
"""
function tendency_equivalence(old, new)
    grid = new.grid
    active = active_nodes(grid)
    old_tendencies = momentum_tendencies(old)
    new_tendencies = momentum_tendencies(new)
    terms = reference_terms(new)

    difference = maximum(maximum(abs, (new_tendencies[name] .- old_tendencies[name])[active[name]]) for name in (:u, :v))
    reference_term = maximum(maximum(abs, terms[name][active[name]]) for name in (:u, :v))

    g = old.buoyancy.formulation.gravitational_acceleration
    round_off = 10 * eps(g) * grid.Lz / minimum_horizontal_spacing(grid)

    return (; difference, reference_term, round_off)
end

"""
Return the maximum difference at active nodes between the reference pressure term and the gradient,
through the existing operators `∂xᶠᶜᶜ` and `∂yᶜᶠᶜ`, of the pressure of a buoyancy equal to
`b_ref[k]`, integrated by the existing hydrostatic pressure kernel. This isolates the reference
pressure term from the equation of state.

Each value of that pressure is a sum of `Nz` terms, rounded to within `Nz` eps(p) / 2, so that its
difference across the horizontal spacing `Δ` errs by up to `Nz` eps(p) / Δ.
"""
function reference_term_error(model)
    grid = model.grid
    arch = architecture(grid)
    Nz = size(grid, 3)
    active = active_nodes(grid)

    b = CenterField(grid)
    set!(b, repeat(reshape(reference_buoyancy(model.buoyancy), 1, 1, Nz), size(grid, 1), size(grid, 2), 1))
    fill_halo_regions!(b)

    p = CenterField(grid)
    update_hydrostatic_pressure!(p, arch, grid, BuoyancyForce(BuoyancyTracer()), (; b))
    fill_halo_regions!(p)

    gradients = (u = evaluate(u_location, ∂xᶠᶜᶜ, grid, p), v = evaluate(v_location, ∂yᶜᶠᶜ, grid, p))
    terms = reference_terms(model)

    error = maximum(maximum(abs, (terms[name] .- gradients[name])[active[name]]) for name in (:u, :v))
    reference_term = maximum(maximum(abs, terms[name][active[name]]) for name in (:u, :v))
    round_off = Nz * eps(maximum(abs, interior(p))) / minimum_horizontal_spacing(grid)

    return (; error, reference_term, round_off)
end

#####
##### Short runs on a z-star grid with the old and the new equation of state
#####

function run_differences(arch, bottom, timestepper)
    states = map((:teos10, :recentered, :initial)) do kind
        grid = reference_pressure_grid(arch, Float64, :rectilinear, bottom)
        model = displaced_model(grid, :rectilinear, kind == :recentered ? :recentered : :teos10; timestepper,
                                free_surface = SplitExplicitFreeSurface(grid; substeps=20),
                                closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), ν=1e-3, κ=1e-4))

        if kind != :initial
            for n in 1:20
                time_step!(model, 300)
            end
        end

        (u = Array(interior(model.velocities.u)), v = Array(interior(model.velocities.v)),
         T = Array(interior(model.tracers.T)), S = Array(interior(model.tracers.S)),
         η = Array(interior(model.free_surface.displacement)))
    end

    old, new, initial = states

    # Maximum difference relative to the maximum change since the initial condition
    return map((o, n, i) -> maximum(abs, n .- o) / maximum(abs, o .- i), old, new, initial)
end

#####
##### Float32 kernel safety
#####

contains_float64(x) = x isa Float64
contains_float64(x::Expr) = any(contains_float64, x.args)
contains_float64(x::Core.PiNode) = contains_float64(x.val)
contains_float64(x::Core.ReturnNode) = isdefined(x, :val) && contains_float64(x.val)

""" Return whether the optimized code of `f(arguments...)` computes or holds any `Float64`. """
function computes_in_float64(f, arguments...)
    code, return_type = only(Base.code_typed(f, typeof(arguments); optimize=true))
    types = [Core.Compiler.widenconst(type) for type in code.ssavaluetypes]
    return return_type == Float64 || Float64 in types || any(contains_float64, code.code)
end

const grid_kinds = ((:rectilinear, :flat), (:rectilinear, :grid_fitted), (:rectilinear, :partial_cell),
                    (:latitude_longitude, :flat), (:latitude_longitude, :partial_cell))

@testset "Reference pressure of the re-centered equation of state" begin
    for arch in archs
        @testset "Momentum tendencies on a $bottom $horizontal z-star grid [$(typeof(arch))]" for (horizontal, bottom) in grid_kinds
            old = displaced_model(reference_pressure_grid(arch, Float64, horizontal, bottom), horizontal, :teos10)
            new = displaced_model(reference_pressure_grid(arch, Float64, horizontal, bottom), horizontal, :recentered)

            @test new.buoyancy.reference_pressure isa LevelReferencePressure
            @test isnothing(old.buoyancy.reference_pressure)

            equivalence = tendency_equivalence(old, new)
            @test equivalence.difference < equivalence.round_off

            # The equivalence fails by orders of magnitude if the reference pressure term is absent
            @test equivalence.reference_term > 1e6 * equivalence.round_off

            isolated = reference_term_error(new)
            @test isolated.error < isolated.round_off
            @test isolated.reference_term > 1e6 * isolated.round_off
        end

        # The cubed sphere cases take about 12 minutes on the CPU
        # @testset "Momentum tendencies on a $bottom cubed sphere z-star grid [$(typeof(arch))]" for bottom in (:flat, :partial_cell)
        #     old = displaced_model(reference_pressure_grid(arch, Float64, :cubed_sphere, bottom), :cubed_sphere, :teos10; free_surface=ExplicitFreeSurface())
        #     new = displaced_model(reference_pressure_grid(arch, Float64, :cubed_sphere, bottom), :cubed_sphere, :recentered; free_surface=ExplicitFreeSurface())
        #
        #     @test new.buoyancy.reference_pressure isa LevelReferencePressure
        #     @test_throws ArgumentError RecenteredTEOS10EquationOfState(new.grid, scaled(T̂, Val(:cubed_sphere)), scaled(Ŝ, Val(:cubed_sphere)))
        #
        #     @testset "Region $r" for r in regions(new.grid)
        #         equivalence = tendency_equivalence(getregion(old, r), getregion(new, r))
        #         @test equivalence.difference < equivalence.round_off
        #         @test equivalence.reference_term > 1e6 * equivalence.round_off
        #     end
        # end

        @testset "Run on a $bottom z-star grid with $timestepper [$(typeof(arch))]" for (bottom, timestepper) in
                ((:partial_cell, :QuasiAdamsBashforth2), (:partial_cell, :SplitRungeKutta3),
                 (:partial_cell, :SSPRungeKutta3), (:flat, :QuasiAdamsBashforth2))

            differences = run_differences(arch, bottom, timestepper)
            @test all(difference -> difference < 1e-10, differences)
        end

        @testset "No reference pressure term on a $bottom static grid [$FT, $(typeof(arch))]" for FT in (Float64, Float32), bottom in (:flat, :partial_cell)
            grid = reference_pressure_grid(arch, FT, :rectilinear, bottom; mutable=false)
            buoyancy = SeawaterBuoyancy(FT; equation_of_state = equation_of_state(grid, :rectilinear, :recentered))
            model = @test_logs HydrostaticFreeSurfaceModel(grid; buoyancy, tracers=(:T, :S))
            set!(model, T=scaled(T̂, Val(:rectilinear)), S=scaled(Ŝ, Val(:rectilinear)), η=scaled(η̂, Val(:rectilinear)))

            @test isnothing(model.buoyancy.reference_pressure)

            terms = reference_terms(model)
            @test eltype(terms.u) == FT
            @test all(iszero, terms.u)
            @test all(iszero, terms.v)
        end

        @testset "No reference pressure term with $name [$FT, $(typeof(arch))]" for FT in (Float64, Float32),
                (name, buoyancy) in (("TEOS-10", SeawaterBuoyancy(FT; equation_of_state=TEOS10EquationOfState(FT))),
                                     ("a linear equation of state", SeawaterBuoyancy(FT; equation_of_state=LinearEquationOfState(FT))),
                                     ("a buoyancy tracer", BuoyancyTracer()),
                                     ("no buoyancy", nothing))

            grid = reference_pressure_grid(arch, FT, :rectilinear, :partial_cell)
            tracers = buoyancy isa BuoyancyTracer ? :b : (:T, :S)
            model = HydrostaticFreeSurfaceModel(grid; buoyancy, tracers)
            set!(model, η=scaled(η̂, Val(:rectilinear)))
            fill_halo_regions!(model.free_surface.displacement)
            update_zstar_scaling!(grid, model.free_surface.displacement)

            isnothing(buoyancy) || @test isnothing(model.buoyancy.reference_pressure)
            isnothing(buoyancy) || @test isnothing(prognostic_state(model).buoyancy)

            device_grid = Adapt.adapt(arch, grid)
            device_buoyancy = Adapt.adapt(arch, model.buoyancy)
            @test @inferred(reference_pressure_x_gradient(1, 1, 1, device_grid, device_buoyancy)) === zero(FT)
            @test @inferred(reference_pressure_y_gradient(1, 1, 1, device_grid, device_buoyancy)) === zero(FT)

            terms = reference_terms(model)
            @test eltype(terms.u) == FT
            @test all(iszero, terms.u)
            @test all(iszero, terms.v)
        end

        @testset "Reference pressure beneath an immersed top is not restored on a $horizontal grid [$(typeof(arch))]" for horizontal in (:rectilinear,) # :cubed_sphere
            grid = reference_pressure_grid(arch, Float64, horizontal, :flat)
            grid = ImmersedBoundaryGrid(grid, GridFittedVerticalBoundaries(bottom_height=-1800, top_height=-100))
            buoyancy = SeawaterBuoyancy(equation_of_state = equation_of_state(grid, horizontal, :recentered))
            # Levels without wet cells take the reference state of the nearest wet level, which is flagged too
            model = @test_logs((:warn, r"not stably stratified"), (:warn, r"Beneath an immersed top"),
                               HydrostaticFreeSurfaceModel(grid; buoyancy, tracers=(:T, :S), free_surface=ExplicitFreeSurface()))
            @test isnothing(model.buoyancy.reference_pressure)
        end

        @testset "Checkpointing the reference pressure [$(typeof(arch))]" begin
            dir = mktempdir()
            grid = reference_pressure_grid(arch, Float64, :rectilinear, :partial_cell)
            model = displaced_model(grid, :rectilinear, :recentered)
            simulation = Simulation(model, Δt=300, stop_iteration=2, verbose=false)
            simulation.output_writers[:checkpointer] = Checkpointer(model; schedule=IterationInterval(2), dir, prefix="reference_pressure")
            run!(simulation)

            # A model with another reference state is restored to the checkpointed one
            other_eos = RecenteredTEOS10EquationOfState(grid, (x, y, z) -> T̂(x / 60e3, y / 50e3, z) + 1, scaled(Ŝ, Val(:rectilinear)))
            new_grid = reference_pressure_grid(arch, Float64, :rectilinear, :partial_cell)
            new_model = HydrostaticFreeSurfaceModel(new_grid; buoyancy=SeawaterBuoyancy(equation_of_state=other_eos), tracers=(:T, :S))
            new_simulation = Simulation(new_model, Δt=300, stop_iteration=4, verbose=false)
            new_simulation.output_writers[:checkpointer] = Checkpointer(new_model; schedule=IterationInterval(2), dir, prefix="reference_pressure")

            original = model.buoyancy.reference_pressure
            restored = new_model.buoyancy.reference_pressure
            @test Array(restored.pressure) != Array(original.pressure)

            @test_logs (:info, r"^Picking up simulation from checkpoint") set!(new_simulation; checkpoint=:latest)

            @test Array(restored.pressure) == Array(original.pressure)
            @test Array(restored.pressure_increment) == Array(original.pressure_increment)
            @test reference_buoyancy(new_model.buoyancy) == reference_buoyancy(model.buoyancy)

            rm(dir; recursive=true)
        end

        @testset "Float32 kernel safety on a $bottom $horizontal grid [$(typeof(arch))]" for (horizontal, bottom) in
                ((:rectilinear, :grid_fitted), (:rectilinear, :partial_cell), (:latitude_longitude, :partial_cell))

            grid = reference_pressure_grid(arch, Float32, horizontal, bottom)
            model = displaced_model(grid, horizontal, :recentered)
            reference = model.buoyancy.reference_pressure

            @test eltype(reference.pressure) == Float32
            @test eltype(reference.pressure_increment) == Float32

            # Kernel arguments as they reach a kernel
            device_grid = Adapt.adapt(arch, grid)
            device_buoyancy = Adapt.adapt(arch, model.buoyancy)
            Nx, Ny, Nz = size(grid)

            for f in (reference_pressure_x_gradient, reference_pressure_y_gradient), k in (1, Nz)
                arguments = (Nx ÷ 2, Ny ÷ 2, k, device_grid, device_buoyancy)
                @test @inferred(f(arguments...)) isa Float32
                @test (@allocated f(arguments...)) == 0
                @test !computes_in_float64(f, arguments...)
            end
        end
    end
end
