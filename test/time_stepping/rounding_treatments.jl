include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans: prognostic_fields
using Oceananigans.BuoyancyFormulations: ∂z_b
using Oceananigans.Grids: MutableVerticalDiscretization
using Oceananigans.RoundingTreatments: Compensated, RoundToNearest, StochasticRounding, TwoSum, WidenedSum,
                                       materialize_rounding, random_bits, rounded_add, rounded_add!, rounding_key
using Oceananigans.TimeSteppers: AdaptiveVerticallyImplicitDiscretization, IMEXTimeDiscretization,
                                 QuasiAdamsBashforth2TimeStepper, SplitRungeKuttaTimeStepper, SSPRungeKutta3TimeStepper
using Oceananigans.TurbulenceClosures: CATKEVerticalDiffusivity, IsopycnalSkewSymmetricDiffusivity
using Oceananigans.Utils: launch!
using SeawaterPolynomials.TEOS10: RecenteredTEOS10EquationOfState

#####
##### Rounded sums
#####

@testset "Stochastically rounded sums [$FT, $(nameof(typeof(summation)))]" for FT in (Float32, Float64), summation in (TwoSum(), WidenedSum())
    a = FT(300)
    rounding = StochasticRounding(UInt32(7), summation)
    key = rounding_key(rounding, 3, 2, 1)

    # Exactly representable sums are not perturbed
    @test all(rounded_add(rounding, a, FT(1), i, 1, 1, key) == a + 1 for i in 1:1000)
    @test all(rounded_add(rounding, -a, FT(0), i, 1, 1, key) == -a for i in 1:1000)
    @test rounded_add(rounding, zero(FT), zero(FT), 1, 1, 1, key) == 0

    # A sub-ulp increment rounds to one of the two neighbors, with the right mean
    δ = eps(a) / 4
    sums = [rounded_add(rounding, a, δ, i, j, 1, key) for i in 1:200, j in 1:200]
    @test all(s -> s == a || s == nextfloat(a), sums)
    @test mean(Float64.(sums) .- Float64(a)) ≈ Float64(δ) rtol=0.05

    sums = [rounded_add(rounding, a, -δ, i, j, 1, key) for i in 1:200, j in 1:200]
    @test all(s -> s == a || s == prevfloat(a), sums)
    @test mean(Float64.(sums) .- Float64(a)) ≈ -Float64(δ) rtol=0.05

    # An increment larger than the state
    sums = [rounded_add(rounding, FT(1e-3), FT(-1) + eps(FT(1)) / 3, i, 1, 1, key) for i in 1:10000]
    exact = big(FT(1e-3)) + big(FT(-1) + eps(FT(1)) / 3)
    @test all(s -> abs(big(s) - exact) < eps(FT(1)), sums)
end

@testset "Rounding treatments" begin
    @test rounded_add(nothing, 300f0, 1f-5, 1, 1, 1, UInt32(0)) === 300f0 + 1f-5
    @test rounded_add(RoundToNearest(), 300f0, 1f-5, 1, 1, 1, UInt32(0)) === 300f0 + 1f-5

    keys = [rounding_key(StochasticRounding(seed = s), n, m, f) for s in 0:1, n in 0:3, m in 1:6, f in 0:4]
    @test allunique(keys)
    @test rounding_key(nothing, 5, 2, 1) === UInt32(0)
    @test rounding_key(Compensated(), 5, 2, 1) === UInt32(0)

    @test StochasticRounding(seed = -1).seed === typemax(UInt32)
    @test materialize_rounding(StochasticRounding(seed = 3), CPU()) === StochasticRounding(UInt32(3), TwoSum())
    @test materialize_rounding(StochasticRounding(seed = 3), GPU(nothing)) === StochasticRounding(UInt32(3), TwoSum())
    @test materialize_rounding(StochasticRounding(UInt32(3), WidenedSum()), CPU()) === StochasticRounding(UInt32(3), WidenedSum())
    @test materialize_rounding(Compensated(), CPU()) === Compensated()
    @test sprint(show, StochasticRounding(UInt32(3), TwoSum())) == "StochasticRounding(seed=3, summation=TwoSum())"
end

# Increments of a quarter of the gap between floats: round-to-nearest loses all of them
@testset "Compensated sums [$FT]" for FT in (Float32, Float64)
    a = FT(300)
    δ = eps(a) / 4
    Nsums = 1000
    residual = zeros(FT, 1, 1, 1)

    plain = a
    compensated = a
    for _ in 1:Nsums
        plain = rounded_add!(residual, nothing, plain, δ, 1, 1, 1, UInt32(0))
        compensated = rounded_add!(residual, Compensated(), compensated, δ, 1, 1, 1, UInt32(0))
    end

    @test plain == a
    @test compensated == a + Nsums * δ

    # A sum that is not representable leaves its rounding error in the residual
    residual .= 0
    s = rounded_add!(residual, Compensated(), a, δ, 1, 1, 1, UInt32(0))
    @test s == a
    @test residual[1, 1, 1] == δ
end

@kernel function _fill_random_bits!(bits, key)
    i, j, k = @index(Global, NTuple)
    @inbounds bits[i, j, k] = random_bits(i, j, k, key)
end

@testset "Random bits are independent of the architecture [$(typeof(arch))]" for arch in archs
    grid = RectilinearGrid(arch; size=(4, 3, 2), extent=(1, 1, 1))
    key = rounding_key(StochasticRounding(seed = 11), 123456, 5, 2)
    bits = on_architecture(arch, zeros(UInt32, size(grid)...))
    launch!(arch, grid, :xyz, _fill_random_bits!, bits, key)

    @test Array(bits) == [random_bits(i, j, k, key) for i in 1:4, j in 1:3, k in 1:2]
    @test allunique(Array(bits))
end

#####
##### Hydrostatic models
#####

@inline surface_flux(i, j, grid, clock, fields, p) = @inbounds p * fields.c[i, j, grid.Nz]

# Every piece of the vertically implicit system acts on c: diffusion, advection, a boundary flux and a relaxation
function rounding_test_model(arch, FT, timestepper; mutable_grid=true, cfl=0.01)
    Nx, Ny, Nz = 6, 6, 6
    faces = collect(range(-1000, 0, length=Nz+1))
    z = mutable_grid ? MutableVerticalDiscretization(faces) : faces
    underlying_grid = RectilinearGrid(arch, FT; size=(Nx, Ny, Nz), x=(0, 120e3), y=(0, 120e3), z, halo=(5, 5, 4),
                                      topology=(Periodic, Bounded, Bounded))

    ridge(x, y) = -1000 + 600 * exp(-((x - 60e3)^2 + (y - 50e3)^2) / 1e9)
    grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(ridge; minimum_fractional_cell_height=0.2))

    implicit = VerticallyImplicitTimeDiscretization()
    closure = (VerticalScalarDiffusivity(implicit, FT; ν=1e-3, κ=1e-4), HorizontalScalarDiffusivity(FT; ν=100, κ=50))
    tracer_advection = WENO(FT; order=5, time_discretization=AdaptiveVerticallyImplicitDiscretization(FT; cfl))
    c_top = FluxBoundaryCondition(surface_flux; discrete_form=true, parameters=FT(1e-4), time_discretization=IMEXTimeDiscretization())
    boundary_conditions = (; c = FieldBoundaryConditions(top=c_top))
    forcing = (; c = Relaxation(rate=FT(1e-4), target=FT(0.5), time_discretization=IMEXTimeDiscretization()))

    model = HydrostaticFreeSurfaceModel(grid; timestepper, closure, tracer_advection, boundary_conditions, forcing,
                                        tracers = (:b, :c, :s),
                                        buoyancy = BuoyancyTracer(),
                                        coriolis = FPlane(FT; f=1e-4),
                                        momentum_advection = WENOVectorInvariant(FT; order=5),
                                        free_surface = SplitExplicitFreeSurface(grid; substeps=20))

    ηᵢ(x, y, z) = 0.5 * exp(-((x - 40e3)^2 + (y - 70e3)^2) / 4e8)
    bᵢ(x, y, z) = 1e-2 * (1 + z / 1000) + 1e-4 * sin(2π * x / 120e3) * cos(π * y / 120e3)
    cᵢ(x, y, z) = 1 + 0.3 * sin(2π * y / 120e3) * (1 + z / 1000)
    set!(model.free_surface.displacement, ηᵢ)
    set!(model, b=bᵢ, c=cᵢ, s=35)

    return model
end

template(::Val{:QuasiAdamsBashforth2}, rounding) = QuasiAdamsBashforth2TimeStepper(; rounding)
template(::Val{:SplitRungeKutta3}, rounding) = SplitRungeKuttaTimeStepper(; rounding)

function time_step_and_snapshot(arch, FT, timestepper; Nsteps=6, Δt=120, kw...)
    model = rounding_test_model(arch, FT, timestepper; kw...)
    for _ in 1:Nsteps
        time_step!(model, Δt)
    end
    return snapshot(model), model
end

snapshot(model) = map(field -> Array(interior(field)), prognostic_fields(model))
bitwise_equal(a, b) = all(map(isequal, a, b))
largest_difference(a, b) = maximum(map((x, y) -> maximum(abs, x .- y) / maximum(abs, y), a, b))

@testset "Rounding treatments agree to round-off in Float64 [$name, $(mutable_grid ? "z-star" : "static") grid, $(typeof(arch))]" for
    arch in archs, name in (:QuasiAdamsBashforth2, :SplitRungeKutta3), mutable_grid in (true, false)

    reference, _ = time_step_and_snapshot(arch, Float64, name; mutable_grid)
    unrounded, model = time_step_and_snapshot(arch, Float64, template(Val(name), nothing); mutable_grid)

    @test bitwise_equal(unrounded, reference)
    @test isnothing(model.timestepper.rounding)
    @test isnothing(model.timestepper.residuals)
    @test isnothing(model.timestepper.implicit_increment)

    for rounding in (RoundToNearest(), Compensated(), StochasticRounding(seed = 1), StochasticRounding(UInt32(1), WidenedSum()))
        rounded, model = time_step_and_snapshot(arch, Float64, template(Val(name), rounding); mutable_grid)
        @test model.timestepper.rounding === materialize_rounding(rounding, arch)
        @test !bitwise_equal(rounded, reference)
        @test largest_difference(rounded, reference) < 1e-12
    end

    # The compensation is not optimized away
    _, model = time_step_and_snapshot(arch, Float64, template(Val(name), Compensated()); mutable_grid)
    for tracer_name in (:b, :c)
        residual = Array(interior(model.timestepper.residuals[tracer_name]))
        tracer = Array(interior(model.tracers[tracer_name]))
        @test any(!=(0), residual)
        @test all(abs.(residual) .<= eps.(tracer) ./ 2)
    end
end

@testset "Stochastic rounding is reproducible [$name, $(typeof(arch))]" for arch in archs, name in (:QuasiAdamsBashforth2, :SplitRungeKutta3)
    stochastic, _ = time_step_and_snapshot(arch, Float32, template(Val(name), StochasticRounding(UInt32(1), TwoSum())))
    repeated, _   = time_step_and_snapshot(arch, Float32, template(Val(name), StochasticRounding(UInt32(1), TwoSum())))
    reseeded, _   = time_step_and_snapshot(arch, Float32, template(Val(name), StochasticRounding(UInt32(2), TwoSum())))

    @test bitwise_equal(stochastic, repeated)
    @test !bitwise_equal(stochastic, reseeded)
end

@testset "Rounding treatments restart from a checkpoint [$name, $(nameof(typeof(rounding))), $(typeof(arch))]" for
    arch in archs, name in (:QuasiAdamsBashforth2, :SplitRungeKutta3), rounding in (Compensated(), StochasticRounding(seed = 4))

    dir = mktempdir()
    Δt = 120

    simulation = Simulation(rounding_test_model(arch, Float32, template(Val(name), rounding)); Δt, stop_iteration=6, verbose=false)
    simulation.output_writers[:checkpointer] = Checkpointer(simulation.model; dir, prefix="rounding", schedule=IterationInterval(3))
    run!(simulation)

    restarted = Simulation(rounding_test_model(arch, Float32, template(Val(name), rounding)); Δt, stop_iteration=6, verbose=false)
    pickup_log = (:info, r"^Picking up simulation from checkpoint file .+\.jld2; last modified \(UTC\): ")
    @test_logs pickup_log set!(restarted; checkpoint=joinpath(dir, "rounding_iteration3.jld2"))

    if rounding isa Compensated
        checkpoint = jldopen(file -> file["simulation/model/timestepper/residuals/c/data"], joinpath(dir, "rounding_iteration3.jld2"))
        @test any(!=(0), checkpoint)
        @test Array(parent(restarted.model.timestepper.residuals.c)) == checkpoint
    end

    run!(restarted)

    @test bitwise_equal(snapshot(restarted.model), snapshot(simulation.model))

    rm(dir; recursive=true)
end

#####
##### Advection of a uniform tracer
#####

# The largest departure of the tracer `s`, which starts uniform at 35 and has no sources, in units of its spacing
function uniform_tracer_departure(arch, timestepper; kw...)
    _, model = time_step_and_snapshot(arch, Float32, timestepper; Nsteps=30, kw...)
    s = Float64.(Array(interior(model.tracers.s)))
    residuals = model.timestepper.residuals
    isnothing(residuals) || (s .+= Array(interior(residuals.s)))
    wet = Array(interior(model.tracers.s)) .!= 0
    return maximum(abs, s[wet] .- 35) / eps(35f0)
end

@testset "A uniform tracer stays uniform with compensated sums [$(mutable_grid ? "z-star" : "static") grid, $(typeof(arch))]" for
    arch in archs, mutable_grid in (true, false)

    compensated = template(Val(:SplitRungeKutta3), Compensated())

    # The tracer is advected relative to each cell, and nothing is left of its size
    @test uniform_tracer_departure(arch, compensated; mutable_grid, cfl=100) == 0
    @test uniform_tracer_departure(arch, :SplitRungeKutta3; mutable_grid, cfl=100) > 1

    # With the vertical advection implicit almost everywhere
    @test uniform_tracer_departure(arch, compensated; mutable_grid, cfl=1e-5) < 0.01
end

@testset "Advection relative to the cell agrees with the flux form in Float64 with implicit vertical advection [$(typeof(arch))]" for arch in archs
    reference, _ = time_step_and_snapshot(arch, Float64, :SplitRungeKutta3; cfl=1e-5)
    explicit, _ = time_step_and_snapshot(arch, Float64, :SplitRungeKutta3; cfl=100)
    relative, _ = time_step_and_snapshot(arch, Float64, template(Val(:SplitRungeKutta3), Compensated()); cfl=1e-5)

    @test largest_difference(explicit, reference) > 1e-6
    @test largest_difference(relative, reference) < 1e-12
end

#####
##### Salinity below the spacing of its sum
#####

# Convection of salinity that increases upward by less than the spacing of a Float32 near 35 g kg⁻¹ per level
function salinity_convection_model(arch, FT, timestepper)
    grid = RectilinearGrid(arch, FT; size=(4, 4, 16), x=(0, 4e5), y=(0, 4e5), z=(-160, 0), topology=(Periodic, Periodic, Bounded))
    closure = ConvectiveAdjustmentVerticalDiffusivity(VerticallyImplicitTimeDiscretization(), FT; convective_κz=1, background_κz=1e-5)
    buoyancy = SeawaterBuoyancy(FT; equation_of_state=LinearEquationOfState(FT))
    model = HydrostaticFreeSurfaceModel(grid; timestepper, closure, buoyancy, tracers = (:T, :S),
                                        momentum_advection = nothing, tracer_advection = nothing)

    S = [35 + 1e-6 * sin(π * z / 320) + 1e-8 * sin(i + 2j) for i in 1:4, j in 1:4, z in znodes(grid, Center())]
    set!(model, T=10, S=S)
    residuals = model.timestepper.residuals

    if !isnothing(residuals)
        @test all(==(0), interior(residuals.S))
        set!(residuals.S, S .- Float64.(Array(interior(model.tracers.S))))
        update_state!(model)
    end

    return model
end

salinity_with_residual(model, ::Nothing) = Float64.(Array(interior(model.tracers.S)))
salinity_with_residual(model, residuals) = Float64.(Array(interior(model.tracers.S))) .+ Array(interior(residuals.S))

function buoyancy_frequency_and_surface_salinity_change(arch, FT, timestepper)
    model = salinity_convection_model(arch, FT, timestepper)
    N² = [@allowscalar(∂z_b(2, 2, k, model.grid, model.buoyancy, model.tracers)) for k in 2:16]
    Sᵢ = salinity_with_residual(model, model.timestepper.residuals)

    for _ in 1:8
        time_step!(model, 600)
    end

    δS = salinity_with_residual(model, model.timestepper.residuals) .- Sᵢ

    return N², δS[:, :, 16]
end

@testset "Compensated salinity below its spacing drives the mixing [$name, $(typeof(arch))]" for
    arch in archs, name in (:QuasiAdamsBashforth2, :SplitRungeKutta3)

    N², δS = buoyancy_frequency_and_surface_salinity_change(arch, Float64, name)
    compensated_N², compensated_δS = buoyancy_frequency_and_surface_salinity_change(arch, Float32, template(Val(name), Compensated()))
    rounded_N², rounded_δS = buoyancy_frequency_and_surface_salinity_change(arch, Float32, name)

    @test all(<(0), N²)
    @test maximum(abs, compensated_N² .- N²) < 1e-4 * maximum(abs, N²)
    @test maximum(abs, rounded_N² .- N²) > 0.5 * maximum(abs, N²)

    @test maximum(abs, compensated_δS .- δS) < 1e-3 * maximum(abs, δS)
    @test maximum(abs, rounded_δS .- δS) > 0.5 * maximum(abs, δS)

    # Without Float32 rounding the residuals change the result at round-off only
    _, double_δS = buoyancy_frequency_and_surface_salinity_change(arch, Float64, template(Val(name), Compensated()))
    @test maximum(abs, double_δS .- δS) < 1e-12
end

#####
##### Isopycnal diffusion of salinity below the spacing of its sum
#####

# Salinity that varies by less than the spacing of a Float32 near 35 g kg⁻¹, across isopycnals that temperature tilts
function isopycnal_salinity_change(arch, FT, timestepper)
    grid = RectilinearGrid(arch, FT; size=(8, 4, 16), x=(0, 8e5), y=(0, 4e5), z=(-1600, 0), topology=(Periodic, Periodic, Bounded))
    closure = IsopycnalSkewSymmetricDiffusivity(FT; κ_skew=500, κ_symmetric=800)
    buoyancy = SeawaterBuoyancy(FT; equation_of_state=LinearEquationOfState(FT; haline_contraction=0))
    model = HydrostaticFreeSurfaceModel(grid; timestepper, closure, buoyancy, tracers = (:T, :S),
                                        momentum_advection = nothing, tracer_advection = nothing)

    x, y, z = nodes(grid, Center(), Center(), Center())
    T = [10 + 5e-3 * z + 0.5 * sin(2π * x / 8e5) for x in x, y in y, z in z]
    S = [35 + 1e-6 * sin(2π * x / 8e5) * cos(π * z / 1600) + 1e-8 * sin(i + 2j) for (i, x) in enumerate(x), j in 1:4, z in z]
    set!(model, T=T, S=S)
    residuals = model.timestepper.residuals

    if !isnothing(residuals)
        set!(residuals.S, S .- Float64.(Array(interior(model.tracers.S))))
        update_state!(model)
    end

    Sᵢ = salinity_with_residual(model, residuals)

    for _ in 1:8
        time_step!(model, 3600)
    end

    return salinity_with_residual(model, residuals) .- Sᵢ
end

@testset "Compensated salinity below its spacing diffuses along isopycnals [$name, $(typeof(arch))]" for
    arch in archs, name in (:QuasiAdamsBashforth2, :SplitRungeKutta3)

    δS = isopycnal_salinity_change(arch, Float64, name)
    compensated_δS = isopycnal_salinity_change(arch, Float32, template(Val(name), Compensated()))
    rounded_δS = isopycnal_salinity_change(arch, Float32, name)

    @test maximum(abs, δS) > 1e-9
    @test maximum(abs, compensated_δS .- δS) < 1e-2 * maximum(abs, δS)
    @test maximum(abs, rounded_δS .- δS) > 0.5 * maximum(abs, δS)

    double_δS = isopycnal_salinity_change(arch, Float64, template(Val(name), Compensated()))
    @test maximum(abs, double_δS .- δS) < 1e-12
end

#####
##### The hydrostatic pressure of salinity below its spacing
#####

# The pressure anomaly at the bottom of two columns whose salinities differ by less than the spacing of a Float32
# near 35 g kg⁻¹, less each other
function pressure_difference_below_salinity_spacing(arch, FT, timestepper)
    grid = RectilinearGrid(arch, FT; size=(4, 1, 8), x=(0, 4e5), y=(0, 1e5), z=(-800, 0), topology=(Periodic, Periodic, Bounded))
    equation_of_state = RecenteredTEOS10EquationOfState(grid, (x, y, z) -> 10, (x, y, z) -> 35)
    buoyancy = SeawaterBuoyancy(FT; equation_of_state)
    model = HydrostaticFreeSurfaceModel(grid; timestepper, buoyancy, tracers = (:T, :S),
                                        momentum_advection = nothing, tracer_advection = nothing)

    S = [35 + 1e-7 * i for i in 1:4, j in 1:1, k in 1:8]
    set!(model, T=10, S=S)
    residuals = model.timestepper.residuals

    if !isnothing(residuals)
        set!(residuals.S, S .- Float64.(Array(interior(model.tracers.S))))
        update_state!(model)
    end

    p = Float64.(Array(interior(model.pressure.pHY′)))

    return p[3, 1, 1] - p[2, 1, 1]
end

@testset "Compensated salinity below its spacing reaches the hydrostatic pressure [$name, $(typeof(arch))]" for
    arch in archs, name in (:QuasiAdamsBashforth2, :SplitRungeKutta3)

    δp = pressure_difference_below_salinity_spacing(arch, Float64, name)
    compensated_δp = pressure_difference_below_salinity_spacing(arch, Float32, template(Val(name), Compensated()))
    rounded_δp = pressure_difference_below_salinity_spacing(arch, Float32, name)

    @test abs(δp) > 1e-7
    @test abs(compensated_δp - δp) < 1e-2 * abs(δp)
    @test rounded_δp == 0

    double_δp = pressure_difference_below_salinity_spacing(arch, Float64, template(Val(name), Compensated()))
    @test abs(double_δp - δp) < 1e-12 * abs(δp)
end

#####
##### The stratification that CATKE sees
#####

# The tracer diffusivity of CATKE in a column whose salinity is stably stratified by less than the spacing of a
# Float32 near 35 g kg⁻¹, or uniform when `stratified = false`
function catke_diffusivity_below_salinity_spacing(arch, FT, timestepper; stratified = true)
    grid = RectilinearGrid(arch, FT; size=16, z=(-160, 0), topology=(Flat, Flat, Bounded))
    buoyancy = SeawaterBuoyancy(FT; equation_of_state=LinearEquationOfState(FT))
    model = HydrostaticFreeSurfaceModel(grid; timestepper, buoyancy, closure = CATKEVerticalDiffusivity(FT), tracers = (:T, :S),
                                        momentum_advection = nothing, tracer_advection = nothing)

    S = [35 - stratified * 2e-8 * z for i in 1:1, j in 1:1, z in znodes(grid, Center())]
    set!(model, T=10, S=S, e=1e-8)
    residuals = model.timestepper.residuals

    if !isnothing(residuals)
        set!(residuals.S, S .- Float64.(Array(interior(model.tracers.S))))
        update_state!(model)
    end

    return Float64.(Array(interior(model.closure_fields.κc, 1, 1, 2:16)))
end

@testset "Compensated salinity below its spacing stratifies CATKE [$name, $(typeof(arch))]" for
    arch in archs, name in (:QuasiAdamsBashforth2, :SplitRungeKutta3)

    κ = catke_diffusivity_below_salinity_spacing(arch, Float64, name)
    unstratified_κ = catke_diffusivity_below_salinity_spacing(arch, Float64, name; stratified = false)
    compensated_κ = catke_diffusivity_below_salinity_spacing(arch, Float32, template(Val(name), Compensated()))
    rounded_κ = catke_diffusivity_below_salinity_spacing(arch, Float32, name)

    @test maximum(abs, unstratified_κ .- κ) > 0.1 * maximum(κ)
    @test maximum(abs, compensated_κ .- κ) < 1e-2 * maximum(κ)
    @test maximum(abs, rounded_κ .- κ) > 0.1 * maximum(κ)
end

@testset "SSPRungeKutta3TimeStepper rejects a rounding treatment in HydrostaticFreeSurfaceModel" begin
    grid = RectilinearGrid(CPU(); size=(2, 2, 2), extent=(1, 1, 1), topology=(Periodic, Periodic, Bounded))
    timestepper = SSPRungeKutta3TimeStepper(grid, (; c = CenterField(grid)); rounding = Compensated())
    @test_throws ArgumentError HydrostaticFreeSurfaceModel(grid; timestepper)
end
