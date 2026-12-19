include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Random

using Oceananigans.TurbulenceClosures: shear_production
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: explicit_buoyancy_flux

using Oceananigans.Grids: znode
using Oceananigans.Grids: ZDirection
using Oceananigans.ImmersedBoundaries: immersed_cell
using Oceananigans.Operators: Δz
using Oceananigans.Solvers: get_coefficient
using Oceananigans.TimeSteppers: implicit_step!
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: CATKEMixingLength
using Oceananigans.TurbulenceClosures: VerticallyImplicitDiffusionLowerDiagonal,
                                       VerticallyImplicitDiffusionDiagonal,
                                       VerticallyImplicitDiffusionUpperDiagonal, implicit_diffusion_solver
using Oceananigans.TurbulenceClosures: CATKEVerticalDiffusivity, RiBasedVerticalDiffusivity, DiscreteDiffusionFunction,
                                       viscosity_location, diffusivity_location,
                                       required_halo_size_x, required_halo_size_y, required_halo_size_z,
                                       cell_diffusion_timescale, formulation, min_Δxyz,
                                       diffusive_flux_x, diffusive_flux_y, diffusive_flux_z,
                                       viscous_flux_ux, viscous_flux_uy, viscous_flux_uz, ∂ⱼ_τ₃ⱼ,
                                       ScalarDiffusivity, ScalarBiharmonicDiffusivity,
                                       TwoDimensionalLeith, ConvectiveAdjustmentVerticalDiffusivity,
                                       Smagorinsky, DynamicSmagorinsky, SmagorinskyLilly,
                                       LagrangianAveraging,
                                       AnisotropicMinimumDissipation,
                                       IsopycnalSkewSymmetricDiffusivity,
                                       DiffusiveFormulation, AdvectiveFormulation, ThreeDimensionalFormulation,
                                       VerticalFormulation

ConstantSmagorinsky(FT=Float64) = Smagorinsky(FT, coefficient=0.16)
DirectionallyAveragedDynamicSmagorinsky(FT=Float64) = DynamicSmagorinsky(FT, averaging=(1, 2))
LagrangianAveragedDynamicSmagorinsky(FT=Float64) = DynamicSmagorinsky(FT, averaging=LagrangianAveraging())

function tracer_specific_horizontal_diffusivity(T=Float64; νh=T(0.3), κh=T(0.7))
    closure = HorizontalScalarDiffusivity(κ=(T=κh, S=κh), ν=νh)
    return closure.ν == νh && closure.κ.T == κh && closure.κ.T == κh
end

function run_constant_isotropic_diffusivity_fluxdiv_tests(FT=Float64; ν=FT(0.3), κ=FT(0.7))
    arch       = CPU()
    closure    = ScalarDiffusivity(FT, κ=(T=κ, S=κ), ν=ν)
    grid       = RectilinearGrid(FT, size=(3, 1, 4), extent=(3, 1, 4))
    velocities = VelocityFields(grid)
    tracers    = TracerFields((:T, :S), grid)
    clock      = Clock(time=0.0)

    u, v, w = velocities
    T, S = tracers

    for k in 1:4
        interior(u)[:, 1, k] .= [0, -1/2, 0]
        interior(v)[:, 1, k] .= [0, -2,   0]
        interior(w)[:, 1, k] .= [0, -3,   0]
        interior(T)[:, 1, k] .= [0, -1,   0]
    end

    model_fields = merge(datatuple(velocities), datatuple(tracers))
    fill_halo_regions!(merge(velocities, tracers), nothing, model_fields)

    K, b = nothing, nothing
    closure_args = (clock, model_fields, b)

    @test ∇_dot_qᶜ(2, 1, 3, grid, closure, K, Val(1), tracers[1], closure_args...) == - 2κ
    @test ∂ⱼ_τ₁ⱼ(2, 1, 3, grid, closure, K, closure_args...) == - 2ν
    @test ∂ⱼ_τ₂ⱼ(2, 1, 3, grid, closure, K, closure_args...) == - 4ν
    @test ∂ⱼ_τ₃ⱼ(2, 1, 3, grid, closure, K, closure_args...) == - 6ν

    return nothing
end

function horizontal_diffusivity_fluxdiv(FT=Float64; νh=FT(0.3), κh=FT(0.7), νz=FT(0.1), κz=FT(0.5))
    arch       = CPU()
    closureh   = HorizontalScalarDiffusivity(FT, ν=νh, κ=(T=κh, S=κh))
    closurez   = VerticalScalarDiffusivity(FT, ν=νz, κ=(T=κz, S=κz))
    grid       = RectilinearGrid(arch, FT, size=(3, 1, 4), extent=(3, 1, 4))
    eos        = LinearEquationOfState(FT)
    buoyancy   = SeawaterBuoyancy(FT, gravitational_acceleration=1, equation_of_state=eos)
    velocities = VelocityFields(grid)
    tracers    = TracerFields((:T, :S), grid)
    clock      = Clock(time=0.0)

    u, v, w, T, S = merge(velocities, tracers)

    interior(u)[:, 1, 2] .= [0,  1, 0]
    interior(u)[:, 1, 3] .= [0, -1, 0]
    interior(u)[:, 1, 4] .= [0,  1, 0]

    interior(v)[:, 1, 2] .= [0,  1, 0]
    interior(v)[:, 1, 3] .= [0, -2, 0]
    interior(v)[:, 1, 4] .= [0,  1, 0]

    interior(w)[:, 1, 2] .= [0,  1, 0]
    interior(w)[:, 1, 3] .= [0, -3, 0]
    interior(w)[:, 1, 4] .= [0,  1, 0]

    interior(T)[:, 1, 2] .= [0,  1, 0]
    interior(T)[:, 1, 3] .= [0, -4, 0]
    interior(T)[:, 1, 4] .= [0,  1, 0]

    model_fields = merge(datatuple(velocities), datatuple(tracers))
    fill_halo_regions!(merge(velocities, tracers), nothing, model_fields)

    K, b = nothing, nothing
    closure_args = (clock, model_fields, b)

    return (∇_dot_qᶜ(2, 1, 3, grid, closureh, K, Val(1), T, closure_args...) == -  8κh &&
            ∇_dot_qᶜ(2, 1, 3, grid, closurez, K, Val(1), T, closure_args...) == - 10κz &&
              ∂ⱼ_τ₁ⱼ(2, 1, 3, grid, closureh, K, closure_args...) == - 2νh &&
              ∂ⱼ_τ₁ⱼ(2, 1, 3, grid, closurez, K, closure_args...) == - 4νz &&
              ∂ⱼ_τ₂ⱼ(2, 1, 3, grid, closureh, K, closure_args...) == - 4νh &&
              ∂ⱼ_τ₂ⱼ(2, 1, 3, grid, closurez, K, closure_args...) == - 6νz &&
              ∂ⱼ_τ₃ⱼ(2, 1, 3, grid, closureh, K, closure_args...) == - 6νh &&
              ∂ⱼ_τ₃ⱼ(2, 1, 3, grid, closurez, K, closure_args...) == - 8νz)
end

function time_step_with_variable_isotropic_diffusivity(arch)
    grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 2, 3))
    closure = ScalarDiffusivity(ν = (x, y, z, t) -> exp(z) * cos(x) * cos(y) * cos(t),
                                κ = (x, y, z, t) -> exp(z) * cos(x) * cos(y) * cos(t))

    model = NonhydrostaticModel(grid; closure)
    time_step!(model, 1)
    return true
end

function time_step_with_field_isotropic_diffusivity(arch)
    grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 2, 3))
    ν = CenterField(grid)
    κ = CenterField(grid)
    closure = ScalarDiffusivity(; ν, κ)
    model = NonhydrostaticModel(grid; closure)
    time_step!(model, 1)
    return true
end

function time_step_with_variable_anisotropic_diffusivity(arch)
    clov = VerticalScalarDiffusivity(ν = (x, y, z, t) -> exp(z) * cos(x) * cos(y) * cos(t),
                                     κ = (x, y, z, t) -> exp(z) * cos(x) * cos(y) * cos(t))

    cloh = HorizontalScalarDiffusivity(ν = (x, y, z, t) -> exp(z) * cos(x) * cos(y) * cos(t),
                                       κ = (x, y, z, t) -> exp(z) * cos(x) * cos(y) * cos(t))
    grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 2, 3))

    for clo in (clov, cloh)
        model = NonhydrostaticModel(grid, closure=clo)
        time_step!(model, 1)
    end

    return true
end

function time_step_with_variable_discrete_diffusivity(arch)
    @inline νd(i, j, k, grid, clock, fields) = 1 + fields.u[i, j, k] * 5
    @inline κd(i, j, k, grid, clock, fields) = 1 + fields.v[i, j, k] * 5

    closure_ν = ScalarDiffusivity(ν = νd, discrete_form=true, loc = (Face, Center, Center))
    closure_κ = ScalarDiffusivity(κ = κd, discrete_form=true, loc = (Center, Face, Center))

    grid = RectilinearGrid(arch, size=(1, 1, 1), extent=(1, 2, 3))
    model = NonhydrostaticModel(grid, tracers = (:T, :S), closure = (closure_ν, closure_κ))

    time_step!(model, 1)
    return true
end

function time_step_with_variable_AMD_coefficient(arch; use_field_coefficient=false)
    grid = RectilinearGrid(arch, size=(4, 5, 6), extent=(1, 2, 3))

    Cν_func(x, y, z) = exp(z) * cos(x) * cos(y)
    Cκ_func(x, y, z) = exp(z) * cos(x) * cos(y)

    if use_field_coefficient
        Cν = CenterField(grid)
        Cκ = CenterField(grid)
        set!(Cν, Cν_func)
        set!(Cκ, Cκ_func)
    else
        Cν = Cν_func
        Cκ = Cκ_func
    end

    closure = AnisotropicMinimumDissipation(; Cν, Cκ)
    model = NonhydrostaticModel(grid; closure)
    time_step!(model, 1)
    return true
end

function time_step_with_tupled_closure(FT, arch, additional_closures...)
    closure_tuple = (AnisotropicMinimumDissipation(FT), ScalarDiffusivity(FT), additional_closures...)
    grid = RectilinearGrid(arch, FT, size=(2, 2, 2), extent=(1, 2, 3))

    model = NonhydrostaticModel(grid; closure=closure_tuple)

    time_step!(model, 1)
    return true
end

# The explicit path additionally exercises the R₃₃ vertical term in diffusive_flux_z,
# which is omitted from the tendency under the vertically-implicit default.
function time_step_with_isopycnal_skew_symmetric_diffusivity(arch, FT, time_discretization, skew_flux_formulation)
    grid = RectilinearGrid(arch, FT; size=(4, 4, 8), extent=(100, 100, 100))

    closure = IsopycnalSkewSymmetricDiffusivity(time_discretization, FT;
                                                κ_skew = 100,
                                                κ_symmetric = 100,
                                                skew_flux_formulation)

    model = HydrostaticFreeSurfaceModel(grid; closure,
                                        buoyancy = BuoyancyTracer(),
                                        tracers = :b)

    set!(model, b=(x, y, z) -> 1e-5 * z + 1e-7 * (x + y))

    for n in 1:3
        time_step!(model, 1)
    end

    return !any(isnan, interior(model.tracers.b))
end

@inline positive_buoyancy_flux(i, j, k, grid, args...) = max(0, explicit_buoyancy_flux(i, j, k, grid, args...))

function run_catke_tke_substepping_tests(arch, closure)
    # A large domain to make sure we do not have viscous CFL problems
    # with the explicit CATKE time-stepping necessary for this test
    grid = RectilinearGrid(arch, size=(2, 2, 2), extent=(100, 200, 300))

    model = HydrostaticFreeSurfaceModel(grid;
                                        momentum_advection = nothing,
                                        tracer_advection = nothing,
                                        closure,
                                        buoyancy = BuoyancyTracer(),
                                        tracers = (:b))

    # set random velocities
    Random.seed!(1234)
    set!(model, u = (x, y, z) -> rand(), v = (x, y, z) -> rand())

    # Shear production and positive buoyancy flux, which enter the TKE with a forward-Euler weight,
    # from the diffusivities of the coming step and the velocities and tracers after it
    closures = model.closure isa Tuple ? model.closure : (model.closure,)
    closure_fields = model.closure isa Tuple ? model.closure_fields : (model.closure_fields,)
    catke_index = findfirst(c -> c isa CATKEVerticalDiffusivity, closures)
    catke, catke_fields = closures[catke_index], closure_fields[catke_index]
    κu = ZFaceField(grid)
    κc = ZFaceField(grid)
    u, v, w = model.velocities
    P = KernelFunctionOperation{Center, Center, Center}(shear_production, grid, κu, u, u, v, v)
    wb⁺ = KernelFunctionOperation{Center, Center, Center}(positive_buoyancy_flux, grid, catke, model.velocities,
                                                          model.tracers, model.buoyancy, (; κc))
    conversion = Field(P + wb⁺)

    function time_step_and_compute_conversion!(model)
        parent(κu) .= parent(catke_fields.κu)
        parent(κc) .= parent(catke_fields.κc)
        time_step!(model, 1)
        return compute!(conversion)
    end

    time_step_and_compute_conversion!(model)

    # Check that eⁿ⁺¹ == Δt * (Gⁿ.e + conversion) with Δt = 1 (euler step)
    @test model.tracers.e ≈ compute!(Field(model.timestepper.G⁻.e + conversion))

    eⁿ  = deepcopy(model.tracers.e)
    G⁻⁻ = deepcopy(model.timestepper.G⁻.e)

    # time step the model again
    time_step_and_compute_conversion!(model)
    G⁻ = model.timestepper.G⁻.e

    C₁ = 1.5 + model.timestepper.χ
    C₂ = 0.5 + model.timestepper.χ

    eⁿ⁺¹ = compute!(Field(eⁿ + C₁ * G⁻ - C₂ * G⁻⁻ + conversion))

    # Check that eⁿ⁺¹ == eⁿ + Δt * (C₁ Gⁿ.e - C₂ G⁻.e + conversion)
    @test model.tracers.e ≈ eⁿ⁺¹

    return model
end

function run_time_step_with_catke_tests(arch, closure, timestepper)
    grid = RectilinearGrid(arch, size=(2, 2, 2), extent=(1, 2, 3))
    buoyancy = BuoyancyTracer()

    @test HydrostaticFreeSurfaceModel(grid; closure, buoyancy, tracers = :b) isa HydrostaticFreeSurfaceModel
    @test HydrostaticFreeSurfaceModel(grid; closure, buoyancy, tracers = (:b, :E)) isa HydrostaticFreeSurfaceModel

    # CATKE isn't supported with NonhydrostaticModel (we don't diffuse vertical velocity)
    @test_throws ErrorException NonhydrostaticModel(grid; closure, buoyancy, tracers = (:b, :c, :e))

    # Supplying closure tracers explicitly should error
    @test_throws ArgumentError HydrostaticFreeSurfaceModel(grid; closure, buoyancy, tracers = (:b, :c, :e))

    model = HydrostaticFreeSurfaceModel(grid; closure, buoyancy, tracers = (:b, :c))

    # Default boundary condition is Flux, Nothing... with CATKE this has to change.
    @test !(model.tracers.e.boundary_conditions.top.condition isa BoundaryCondition{Flux, Nothing})

    # Can we time-step?
    time_step!(model, 1)
    @test true

    # Once more for good measure
    time_step!(model, 1)
    @test true

    # Return model if we want to do more tests
    return model
end

function run_catke_closure_tuple_surface_tke_flux_tests(arch)
    grid = RectilinearGrid(arch, size=(2, 2, 4), extent=(1, 2, 3))

    # Wind stress and surface buoyancy loss make both the shear-driven and the
    # convective contributions to the surface TKE flux nonzero
    u★ = 1e-2
    Jᵇ = 1e-8
    boundary_conditions = (u = FieldBoundaryConditions(top=FluxBoundaryCondition(-u★^2)),
                           b = FieldBoundaryConditions(top=FluxBoundaryCondition(Jᵇ)))

    catke = CATKEVerticalDiffusivity()
    Cᵂu★ = catke.turbulent_kinetic_energy_equation.Cᵂu★
    CᵂwΔ = catke.turbulent_kinetic_energy_equation.CᵂwΔ
    Δz = grid.Lz / grid.Nz
    expected_surface_tke_flux = - Cᵂu★ * u★^3 - CᵂwΔ * Jᵇ * Δz

    build_model(closure) = HydrostaticFreeSurfaceModel(grid; closure, boundary_conditions,
                                                       buoyancy = BuoyancyTracer(), tracers = :b)

    reference_model = build_model(catke)
    time_step!(reference_model, 1)
    reference_tke = Array(interior(reference_model.tracers.e))

    # Padding with closures that do nothing must not change the surface TKE flux
    padding = VerticalScalarDiffusivity(ν=0, κ=0)

    for N in 1:6
        closure = (catke, ntuple(_ -> padding, N-1)...)
        model = build_model(closure)

        # Evaluate the boundary condition with the arguments the tendency kernel passes to it
        surface_tke_flux = getbc(model.tracers.e.boundary_conditions.top, 1, 1, grid,
                                 model.clock, fields(model), model.closure, model.buoyancy)
        @test surface_tke_flux ≈ expected_surface_tke_flux

        time_step!(model, 1)
        @test Array(interior(model.tracers.e)) ≈ reference_tke
    end

    return nothing
end

function compute_closure_specific_diffusive_cfl(arch, closure)
    grid = RectilinearGrid(arch, size=(2, 2, 2), extent=(1, 2, 3))

    model = NonhydrostaticModel(grid;  closure,  buoyancy = BuoyancyTracer(),  tracers = :b)
    args = (model.closure, model.closure_fields, Val(1), model.tracers.b, model.clock, fields(model), model.buoyancy)
    dcfl = DiffusiveCFL(0.1)
    @test dcfl(model) isa Number

    @allowscalar begin
        @test diffusive_flux_x(1, 1, 1, grid, args...) == 0
        @test diffusive_flux_y(1, 1, 1, grid, args...) == 0
        @test diffusive_flux_z(1, 1, 1, grid, args...) == 0
    end

    tracerless_model = NonhydrostaticModel(grid; closure)
    args = (model.closure, model.closure_fields, model.clock, fields(model), model.buoyancy)
    dcfl = DiffusiveCFL(0.2)
    @test dcfl(tracerless_model) isa Number
    @allowscalar begin
        @test viscous_flux_ux(1, 1, 1, grid, args...) == 0
        @test viscous_flux_uy(1, 1, 1, grid, args...) == 0
        @test viscous_flux_uz(1, 1, 1, grid, args...) == 0
    end

    return nothing
end

function test_function_scalar_diffusivity()

    depth_scale = 120
    @inline ν(x, y, z, t) = 2000 * exp(z / depth_scale)
    @inline κ(x, y, z, t) = 2000 * exp(z / depth_scale)

    closure = ScalarDiffusivity(; ν, κ)

    grid = RectilinearGrid(CPU(), size=(2, 2, 2), extent=(1, 2, 3))
    model = NonhydrostaticModel(grid; closure, tracers = :b, buoyancy = BuoyancyTracer())
    max_diffusivity = maximum(2000 * exp.(znodes(model.grid, Center()) / depth_scale))
    Δ = min_Δxyz(model.grid, formulation(model.closure))

    τκ = Δ^2 / max_diffusivity
    return cell_diffusion_timescale(model) == τκ
end

function test_discrete_function_scalar_diffusivity()

    @inline function ν(i, j, k, grid, clock, fields, p)
        z = znode(i, j, k, grid, Center(), Center(), Center())
        return 2000 * exp(z / p.depth_scale_ν)
    end
    @inline function κ(i, j, k, grid, clock, fields, p)
        z = znode(i, j, k, grid, Center(), Center(), Center())
        return 2000 * exp(z / p.depth_scale_κ)
    end

    closure = ScalarDiffusivity(; ν, κ, discrete_form=true,
                                  loc=(Center, Center, Center),
                                  parameters = (;depth_scale_ν = 100, depth_scale_κ = 100))

    grid = RectilinearGrid(CPU(), size=(2, 2, 2), extent=(1, 2, 3))
    model = NonhydrostaticModel(grid; closure, tracers = :b, buoyancy = BuoyancyTracer())
    max_diffusivity = maximum(2000 * exp.(znodes(model.grid, Center()) / 100))
    Δ = min_Δxyz(model.grid, formulation(model.closure))
    τκ = Δ^2 / max_diffusivity
    return cell_diffusion_timescale(model) == τκ
end

function catke_entrainment_face_diffusivity_ratio(arch, mixing_length)
    # Surface cooling with wind over a uniformly stratified interior.
    grid = RectilinearGrid(arch, size=128, z=(-256, 0), topology=(Flat, Flat, Bounded))
    closure = CATKEVerticalDiffusivity(; mixing_length)
    b_bcs = FieldBoundaryConditions(top=FluxBoundaryCondition(4e-8))
    u_bcs = FieldBoundaryConditions(top=FluxBoundaryCondition(-1e-4))
    model = HydrostaticFreeSurfaceModel(grid; closure, tracers=:b, buoyancy=BuoyancyTracer(),
                                        coriolis=FPlane(f=1e-4), boundary_conditions=(b=b_bcs, u=u_bcs))
    set!(model, b = z -> 1e-5 * z)

    # Largest ratio of κc at a face to the larger of its two neighbours within the mixed layer,
    # over the third day. A smooth profile gives ≈ 1; a one-face spike at the base of the
    # convecting layer gives a ratio well above 1.
    Nz = size(grid, 3)
    max_ratio = Ref(0.0)

    function record_ratio!(sim)
        κc = Array(interior(sim.model.closure_fields.κc, 1, 1, :))
        for k in 3:Nz
            κc[k] > 1e-4 && (max_ratio[] = max(max_ratio[], κc[k] / max(κc[k-1], κc[k+1])))
        end
        return nothing
    end

    simulation = Simulation(model, Δt=600, stop_time=2 * 86400, verbose=false)
    run!(simulation)
    simulation.stop_time = 3 * 86400
    add_callback!(simulation, record_ratio!)
    run!(simulation)

    return max_ratio[]
end

@testset "Turbulence closures" begin
    @testset "Closure instantiation" begin
        for closurename in closures
            closure = @eval $closurename()
            @test closure isa TurbulenceClosures.AbstractTurbulenceClosure

            @testset "NonhydrostaticModel with $closurename [$(typeof(arch))]" for arch in archs
                grid = RectilinearGrid(arch, size=(2, 2, 2), extent=(1, 2, 3))
                model = NonhydrostaticModel(grid; closure, tracers = :c)
                c = model.tracers.c
                u = model.velocities.u

                κ = diffusivity(model.closure, model.closure_fields, Val(:c))
                @test diffusivity(model, Val(:c)) == diffusivity(model.closure, model.closure_fields, Val(:c))

                ν = viscosity(model.closure, model.closure_fields)
                @test viscosity(model) == viscosity(model.closure, model.closure_fields)

                # Closures constructed with default `ν = nothing` or `κ = nothing` have no viscosity or diffusivity
                if !isnothing(κ)
                    κ_dx_c = κ * ∂x(c)
                    @test κ_dx_c[1, 1, 1] == 0
                end

                if !isnothing(ν)
                    ν_dx_u = ν * ∂x(u)
                    @test ν_dx_u[1, 1, 1] == 0
                end
            end
        end

        mixed_float_types = ((Float64, Float32), (Float32, Float64))

        @testset "SmagorinskyLilly($closure_FT) on $grid_FT [$(typeof(arch))]" for arch in archs, (closure_FT, grid_FT) in mixed_float_types
            grid =RectilinearGrid(arch, grid_FT; size=(2, 2, 2), extent=(1, 1, 1))

            function eddy_viscosity(closure)
                model = NonhydrostaticModel(grid; closure, buoyancy=BuoyancyTracer(), tracers=:b)
                set!(model, u=(x, y, z) -> z, b=(x, y, z) -> z / 10)
                return Array(interior(model.closure_fields.νₑ))
            end

            νₑ = eddy_viscosity(SmagorinskyLilly(closure_FT))
            @test νₑ ≈ eddy_viscosity(SmagorinskyLilly(grid_FT)) rtol=sqrt(eps(Float32))
            @test all(0 .< νₑ .< eddy_viscosity(SmagorinskyLilly(closure_FT, Cb=0)))
        end

        c = Center()
        f = Face()
        ri_based = @test_logs (:warn, r"^RiBasedVerticalDiffusivity is an experimental turbulence closure") RiBasedVerticalDiffusivity()
        @test viscosity_location(ri_based) == (c, c, f)
        @test diffusivity_location(ri_based) == (c, c, f)

        catke = CATKEVerticalDiffusivity()
        @test viscosity_location(catke) == (c, c, f)
        @test diffusivity_location(catke) == (c, c, f)
    end

    @testset "ScalarDiffusivity" begin
        for FT in float_types
            ν, κ = 0.3, 0.7
            closure = ScalarDiffusivity(FT; κ=(T=κ, S=κ), ν=ν)
            @test closure.ν == FT(ν)
            @test closure.κ.T == FT(κ)
            run_constant_isotropic_diffusivity_fluxdiv_tests(FT)
        end

        closure = ScalarDiffusivity(ν=0.3)
        @test required_halo_size_x(closure) == 1
        @test required_halo_size_y(closure) == 1
        @test required_halo_size_z(closure) == 1

        # The time discretization and formulation type parameters of a `ScalarDiffusivity`
        discretization_and_formulation(::ScalarDiffusivity{TD, F}) where {TD, F} = (TD, F)

        @testset "ScalarDiffusivity architecture conversion preserves halo size" begin
            time_discretization = VerticallyImplicitTimeDiscretization()
            diffusivity_formulation = VerticalFormulation()
            ν = (x, y, z, t) -> 0.3
            κ = (x, y, z, t) -> 0.7
            for tracer_diffusivities in (κ, (T=κ, S=κ))
                closure = ScalarDiffusivity(time_discretization, diffusivity_formulation, Float32;
                                            ν, κ=tracer_diffusivities, required_halo_size=3)
                converted_closures = (Adapt.adapt_structure(identity, closure),
                                      on_architecture(CPU(), closure))

                for converted in converted_closures
                    @test required_halo_size_x(converted) == 3
                    @test required_halo_size_y(converted) == 3
                    @test required_halo_size_z(converted) == 3
                    @test converted.ν == closure.ν
                    @test converted.κ == closure.κ
                    @test discretization_and_formulation(converted) == discretization_and_formulation(closure)
                end
            end
        end

        closure = ScalarBiharmonicDiffusivity(ν=0.3)
        @test required_halo_size_x(closure) == 2
        @test required_halo_size_y(closure) == 2
        @test required_halo_size_z(closure) == 2

        @inline ν(i, j, k, grid, ℓx, ℓy, ℓz, clock, fields) = ℑxᶠᵃᵃ(i, j, k, grid, ℑxᶜᵃᵃ, fields.u)
        closure = ScalarDiffusivity(; ν, discrete_form=true, required_halo_size=2)

        @test closure.ν isa DiscreteDiffusionFunction
        @test required_halo_size_x(closure) == 2
        @test required_halo_size_y(closure) == 2
        @test required_halo_size_z(closure) == 2

        @testset "cell_diffusion_timescale for ScalarDiffusivity with FunctionDiffusion" begin
            @test test_function_scalar_diffusivity()
            @test test_discrete_function_scalar_diffusivity()
        end

        @testset "Continuous-form diffusivities reject `parameters`" begin
            ν(x, y, z, t) = 1
            @test_throws ArgumentError ScalarDiffusivity(; ν, parameters=(; ν₀=1))
            @test_throws ArgumentError ScalarDiffusivity(; κ=(; c=ν), parameters=(; ν₀=1))
            @test_throws ArgumentError ScalarBiharmonicDiffusivity(; ν, parameters=(; ν₀=1))
        end
    end

    @testset "HorizontalScalarDiffusivity" begin
        for FT in float_types
            @test tracer_specific_horizontal_diffusivity(FT)
            @test horizontal_diffusivity_fluxdiv(FT, νz=zero(FT), νh=zero(FT))
            @test horizontal_diffusivity_fluxdiv(FT)
        end
    end

    @testset "Time-stepping with variable diffusivities" begin
        for arch in archs
            @test time_step_with_variable_isotropic_diffusivity(arch)
            @test time_step_with_field_isotropic_diffusivity(arch)
            @test time_step_with_variable_anisotropic_diffusivity(arch)
            @test time_step_with_variable_discrete_diffusivity(arch)
        end
    end

    @testset "AnisotropicMinimumDissipation with variable coefficients" begin
        for arch in archs
            @test time_step_with_variable_AMD_coefficient(arch, use_field_coefficient=false)
            @test time_step_with_variable_AMD_coefficient(arch, use_field_coefficient=true)
        end
    end

    @testset "Dynamic Smagorinsky closures" begin
        for arch in archs
            grid = RectilinearGrid(arch, size=(2, 3, 4), extent=(1, 2, 3))

            closure = Smagorinsky(coefficient=DynamicCoefficient(averaging=1))
            model = NonhydrostaticModel(grid; closure)
            @test size(model.closure_fields.𝒥ᴸᴹ) == (1, grid.Ny, grid.Nz)
            @test size(model.closure_fields.𝒥ᴹᴹ) == (1, grid.Ny, grid.Nz)
            @test size(model.closure_fields.LM)  == size(grid)
            @test size(model.closure_fields.MM)  == size(grid)
            @test size(model.closure_fields.Σ)   == size(grid)
            @test size(model.closure_fields.Σ̄)   == size(grid)

            closure = DynamicSmagorinsky(averaging=(1, 2))
            model = NonhydrostaticModel(grid; closure)
            @test size(model.closure_fields.𝒥ᴸᴹ) == (1, 1, grid.Nz)
            @test size(model.closure_fields.𝒥ᴹᴹ) == (1, 1, grid.Nz)

            closure = DynamicSmagorinsky(averaging=(2, 3))
            model = NonhydrostaticModel(grid; closure)
            @test size(model.closure_fields.𝒥ᴸᴹ) == (grid.Nx, 1, 1)
            @test size(model.closure_fields.𝒥ᴹᴹ) == (grid.Nx, 1, 1)

            closure = DynamicSmagorinsky(averaging=Colon())
            model = NonhydrostaticModel(grid; closure)
            @test size(model.closure_fields.𝒥ᴸᴹ) == (1, 1, 1)
            @test size(model.closure_fields.𝒥ᴹᴹ) == (1, 1, 1)

            closure = DynamicSmagorinsky(averaging=LagrangianAveraging())
            model = NonhydrostaticModel(grid; closure)
            @test size(model.closure_fields.𝒥ᴸᴹ)  == size(grid)
            @test size(model.closure_fields.𝒥ᴹᴹ)  == size(grid)
            @test size(model.closure_fields.𝒥ᴸᴹ⁻) == size(grid)
            @test size(model.closure_fields.𝒥ᴹᴹ⁻) == size(grid)
            @test size(model.closure_fields.Σ)    == size(grid)
            @test size(model.closure_fields.Σ̄)    == size(grid)
        end
    end

    @testset "Lagrangian averaged Smagorinsky produces non-zero eddy viscosity" begin
        for arch in archs
            grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 1, 1))
            model = NonhydrostaticModel(grid, closure=DynamicSmagorinsky(averaging=LagrangianAveraging()))
            set!(model, u = (x, y, z) -> randn())
            νₑ = Array(interior(model.closure_fields.νₑ))
            @test any(νₑ .> 0)
        end
    end

    @testset "Dynamic Smagorinsky strain-rate magnitude" begin
        for arch in archs
            # For u = γz, ΣᵢⱼΣᵢⱼ = γ²/2, so that the strain-rate magnitude |S| equals γ.
            γ = 2.0
            grid = RectilinearGrid(arch, size=(4, 4, 8), extent=(1, 1, 1), topology=(Periodic, Periodic, Bounded))
            model = NonhydrostaticModel(grid, closure=DynamicSmagorinsky(averaging=LagrangianAveraging()))
            set!(model, u = (x, y, z) -> γ * z)

            Σ = interior(model.closure_fields.Σ, :, :, 3:6)
            Σ̄ = interior(model.closure_fields.Σ̄, :, :, 3:6)

            @test all(Σ .≈ γ)
            @test all(Σ̄ .≈ γ)
        end
    end

    @testset "Strain is computed at constant z on MutableVerticalDiscretization" begin
        # For u = z, (∂u/∂x)_z = 0 but (∂u/∂x)_r ≠ 0 when the free surface is sloped.
        z = MutableVerticalDiscretization(collect(range(-100, 0, length=17)))
        grid = RectilinearGrid(CPU(); size=(16, 4, 16), x=(0, 1000), y=(0, 1000), z,
                               topology=(Periodic, Periodic, Bounded))

        free_surface = SplitExplicitFreeSurface(grid; substeps=10)
        model = HydrostaticFreeSurfaceModel(grid; free_surface)
        set!(model, η = (x, y, z) -> 20 * sin(2π * x / 1000))

        u = XFaceField(grid)
        set!(u, (x, y, z) -> z)
        fill_halo_regions!(u)

        r_derivative = maximum(abs(Oceananigans.Operators.∂xᵣᶜᶜᶜ(i, 1, k, grid, u)) for i in 1:16, k in 3:14)
        strain = maximum(abs(Oceananigans.TurbulenceClosures.Σ₁₁(i, 1, k, grid, u)) for i in 1:16, k in 3:14)

        @test r_derivative > 0.01
        @test strain < 1e-12
    end

    @testset "AMD tracer and buoyancy gradients are computed at constant z on MutableVerticalDiscretization" begin
        # For c = b = z, horizontal gradients at constant z vanish, but those at constant r
        # do not when the free surface is sloped in x and y.
        z = MutableVerticalDiscretization(collect(range(-100, 0, length=17)))
        grid = RectilinearGrid(CPU(); size=(16, 16, 16), x=(0, 1000), y=(0, 1000), z,
                               topology=(Periodic, Periodic, Bounded))

        free_surface = SplitExplicitFreeSurface(grid; substeps=10)
        model = HydrostaticFreeSurfaceModel(grid; free_surface, buoyancy=BuoyancyTracer(), tracers=:b)
        set!(model, η = (x, y, z) -> 20 * sin(2π * x / 1000) + 20 * sin(2π * y / 1000))

        c = CenterField(grid)
        set!(c, (x, y, z) -> z)
        set!(model.tracers.b, (x, y, z) -> z)

        # w varies only horizontally, so ∂w/∂z = 0 and AMD's buoyancy term reduces to
        # the horizontal products (∂w/∂x)(∂b/∂x) + (∂w/∂y)(∂b/∂y), which vanish for b = z.
        w = ZFaceField(grid)
        set!(w, (x, y, z) -> 1e-3 * (sin(2π * x / 1000) + cos(2π * y / 1000)))

        fill_halo_regions!(c)
        fill_halo_regions!(model.tracers.b)
        fill_halo_regions!(w)

        TC = Oceananigans.TurbulenceClosures
        indices = [(i, j, k) for i in 1:16, j in 1:16, k in 3:14]

        r_derivative = maximum(abs(Oceananigans.Operators.∂xᵣᶠᶜᶜ(i, j, k, grid, c)) +
                               abs(Oceananigans.Operators.∂yᵣᶜᶠᶜ(i, j, k, grid, c)) for (i, j, k) in indices)

        tracer_gradient = maximum(abs(TC.norm_∂x_c(i, j, k, grid, c)) +
                                  abs(TC.norm_∂y_c(i, j, k, grid, c)) for (i, j, k) in indices)

        closure = AnisotropicMinimumDissipation()
        buoyancy_term = maximum(abs(TC.Cb_norm_wᵢ_bᵢᶜᶜᶜ(i, j, k, grid, 1, closure, model.buoyancy, w, model.tracers))
                                for (i, j, k) in indices)

        @test r_derivative > 0.01
        @test tracer_gradient < 1e-10
        @test buoyancy_term < 1e-12
    end

    @testset "Time-stepping with CATKE closure" begin
        for arch in archs
            catke = CATKEVerticalDiffusivity()
            explicit_catke = CATKEVerticalDiffusivity(ExplicitTimeDiscretization())

            @testset "CATKE by itself [$(typeof(arch))]" begin
                for timestepper in (:QuasiAdamsBashforth2, :SplitRungeKutta3)
                    run_time_step_with_catke_tests(arch, catke, timestepper)
                end

                run_catke_tke_substepping_tests(arch, explicit_catke)
            end

            @testset "CATKE in a 2-tuple with HorizontalScalarDiffusivity [$(typeof(arch))]" begin
                closure = (catke, HorizontalScalarDiffusivity())
                model = run_time_step_with_catke_tests(arch, closure, :QuasiAdamsBashforth2)
                @test first(model.closure) === closure[1]
                closure = (explicit_catke, HorizontalScalarDiffusivity())
                run_catke_tke_substepping_tests(arch, closure)

                # Test that closure tuples with CATKE are correctly reordered
                closure = (HorizontalScalarDiffusivity(), catke)
                model = run_time_step_with_catke_tests(arch, closure, :QuasiAdamsBashforth2)
                @test first(model.closure) === closure[2]
                closure = (HorizontalScalarDiffusivity(), explicit_catke)
                run_catke_tke_substepping_tests(arch, closure)
            end

            # These are slow to compile...
            @testset "CATKE in a 3-tuple [$(typeof(arch))]" begin
                closure = (HorizontalScalarDiffusivity(), catke, VerticalScalarDiffusivity())
                model = run_time_step_with_catke_tests(arch, closure, :QuasiAdamsBashforth2)
                @test first(model.closure) === closure[2]
                closure = (HorizontalScalarDiffusivity(), explicit_catke, VerticalScalarDiffusivity())
                run_catke_tke_substepping_tests(arch, closure)
            end

            @testset "CATKE penetration length bound removes the entrainment-face spike [$(typeof(arch))]" begin
                @info "  Testing the bound on CATKE's penetration length [$(typeof(arch))]..."
                unbounded = CATKEMixingLength()
                bounded = CATKEMixingLength(Cᵉʰ=1.0)
                @test catke_entrainment_face_diffusivity_ratio(arch, unbounded) > 1.5
                @test catke_entrainment_face_diffusivity_ratio(arch, bounded) < 1.1
            end

            @testset "Surface TKE flux with CATKE in closure tuples of length 1 to 6 [$(typeof(arch))]" begin
                run_catke_closure_tuple_surface_tke_flux_tests(arch)
            end

            @testset "CATKE with ImmersedBoundaryGrid and active_cells_map [$(typeof(arch))]" begin
                underlying_grid = RectilinearGrid(arch, size=(4, 4, 4), extent=(1, 2, 3))
                bottom(x, y) = -2
                grid_acm = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom), active_cells_map=true)
                catke_closure = CATKEVerticalDiffusivity()
                model_acm = HydrostaticFreeSurfaceModel(grid_acm; closure=catke_closure, buoyancy=BuoyancyTracer(), tracers=:b)
                time_step!(model_acm, 1)
                time_step!(model_acm, 1)
                @test model_acm isa HydrostaticFreeSurfaceModel
            end
        end
    end

    @testset "Vertical diffusive CFL diagnostics" begin
        grid = RectilinearGrid(CPU(); size=(20, 30, 4), x=(-10, 10), y=(-10, 10), z=(-10, 0), halo=(6, 6, 5))

        implicit_catke = CATKEVerticalDiffusivity()
        explicit_catke = CATKEVerticalDiffusivity(ExplicitTimeDiscretization())

        model = HydrostaticFreeSurfaceModel(grid;
                                            free_surface = SplitExplicitFreeSurface(grid; substeps=5),
                                            closure = implicit_catke)

        @test Oceananigans.Diagnostics.cell_diffusion_timescale(model) == Inf
        @test Oceananigans.Diagnostics.DiffusiveCFL(0.1)(model) == 0

        model = HydrostaticFreeSurfaceModel(grid;
                                            free_surface = SplitExplicitFreeSurface(grid; substeps=5),
                                            closure = explicit_catke)

        @test Oceananigans.Diagnostics.cell_diffusion_timescale(model) ≈ 19764.23537605237
        @test Oceananigans.Diagnostics.DiffusiveCFL(0.1)(model) ≈ 5.0596442562694076e-6

        model = NonhydrostaticModel(grid;
                                    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=1, κ=1),
                                    tracers = :b,
                                    buoyancy = BuoyancyTracer())

        @test Oceananigans.Diagnostics.cell_diffusion_timescale(model) == Inf
        @test Oceananigans.Diagnostics.DiffusiveCFL(0.1)(model) == 0

        model = NonhydrostaticModel(grid;
                                    closure = RiBasedVerticalDiffusivity(warning=false),
                                    tracers = :b,
                                    buoyancy = BuoyancyTracer())

        @test Oceananigans.Diagnostics.cell_diffusion_timescale(model) == Inf
        @test Oceananigans.Diagnostics.DiffusiveCFL(0.1)(model) == 0

        model = HydrostaticFreeSurfaceModel(grid;
                                            free_surface = SplitExplicitFreeSurface(grid; substeps=5),
                                            closure = TKEDissipationVerticalDiffusivity())

        @test Oceananigans.Diagnostics.cell_diffusion_timescale(model) == Inf
        @test Oceananigans.Diagnostics.DiffusiveCFL(0.1)(model) == 0

        model = NonhydrostaticModel(grid;
                                    closure = ConvectiveAdjustmentVerticalDiffusivity(ExplicitTimeDiscretization()),
                                    tracers = :b,
                                    buoyancy = BuoyancyTracer())

        @test Oceananigans.Diagnostics.cell_diffusion_timescale(model) isa Number
        @test Oceananigans.Diagnostics.DiffusiveCFL(0.1)(model) isa Number

        model = NonhydrostaticModel(grid;
                                    closure = RiBasedVerticalDiffusivity(ExplicitTimeDiscretization(); warning=false),
                                    tracers = :b,
                                    buoyancy = BuoyancyTracer())

        @test Oceananigans.Diagnostics.cell_diffusion_timescale(model) isa Number
        @test Oceananigans.Diagnostics.DiffusiveCFL(0.1)(model) isa Number

        model = HydrostaticFreeSurfaceModel(grid;
                                            free_surface = SplitExplicitFreeSurface(grid; substeps=5),
                                            closure = TKEDissipationVerticalDiffusivity(ExplicitTimeDiscretization()))

        @test Oceananigans.Diagnostics.cell_diffusion_timescale(model) isa Number
        @test Oceananigans.Diagnostics.DiffusiveCFL(0.1)(model) isa Number
    end


    @testset "Vertically-implicit diffusion operator" begin
        function implicit_operator_rows(arch, closure_constructor, LX, LZ, Nz, z, Lz, immersed_boundary)
            underlying_grid = RectilinearGrid(arch, size=(1, 1, Nz), x=(0, 1), y=(0, 1), z=z,
                                              topology=(Periodic, Periodic, Bounded))

            grid = isnothing(immersed_boundary) ? underlying_grid : ImmersedBoundaryGrid(underlying_grid, immersed_boundary)

            ν(x, y, z, t) = 1 + 0.8 * sinpi(2z / Lz)
            closure = closure_constructor(VerticallyImplicitTimeDiscretization(); ν)
            clock = Clock(time=0.0)
            Δt = 1

            # The trailing arguments are advection, w, density, the top, bottom and immersed boundary
            # conditions, the field being stepped, and the forcing; none of them contribute here.
            coefficient(marker, k) =
                get_coefficient(1, 1, k, grid, marker, nothing, ZDirection(),
                                closure, nothing, nothing, LX(), Center(), LZ(),
                                Δt, clock, NamedTuple(),
                                nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing)

            # Assembling the rows on the host reads grid metrics one level at a time, which on a
            # stretched GPU grid are device arrays. `runtests.jl` happens to wrap the whole suite in
            # `CUDA.allowscalar`, but say so locally rather than lean on that.
            dl, d, du, Δzᶜ, Δzᶠ = @allowscalar begin
                ([coefficient(VerticallyImplicitDiffusionLowerDiagonal(), k) for k in 1:Nz],
                 [coefficient(VerticallyImplicitDiffusionDiagonal(),      k) for k in 1:Nz],
                 [coefficient(VerticallyImplicitDiffusionUpperDiagonal(), k) for k in 1:Nz],
                 [Δz(1, 1, k, grid, LX(), Center(), Center()) for k in 1:Nz],  # of cell k, which a partial cell shortens
                 [Δz(1, 1, k, grid, LX(), Center(), Face())   for k in 2:Nz])  # around face k, indexed k-1
            end

            L = zeros(Nz, Nz) # the coefficients are linear in Δt, so Δt = 1 gives L = I - A exactly
            for k in 1:Nz
                L[k, k] = 1 - d[k]
                k < Nz && (L[k, k+1] = -du[k]; L[k+1, k] = -dl[k])
            end

            zᶜ = Array(znodes(grid, Center()))
            zᶠ = Array(znodes(grid, Face()))

            immersed_cells = compute!(Field(KernelFunctionOperation{Center, Center, Center}(immersed_cell, grid)))
            immersed = Array(interior(immersed_cells))[1, 1, :] .== 1
            wet(k) = 1 <= k <= Nz && !immersed[k]

            # The vertical flux of w under a three-dimensional closure is -2ν ∂z w, so the solver's νz for w is 2ν,
            # while -2ν Σ₁₃ = -ν ∂z u - ν ∂x w leaves only ν ∂z u to the solver
            νz(x, y, z, t) = (formulation(closure) isa ThreeDimensionalFormulation && LZ === Face ? 2 : 1) * ν(x, y, z, t)

            # An inactive cell, or a face on a domain or immersed boundary where w = 0, gets an identity row (L̂ = 0).
            # Elsewhere the row carries the flux to each neighbor: for ϕ at centers the flux through face k or k+1 is
            # absent when that face is a boundary, while ϕ at an interior face exchanges flux through both cells k-1 and k.
            L̂ = zeros(Nz, Nz)
            for k in 1:Nz
                if LZ === Face      # νz and Δzᶜ at centers, row spacing Δzᶠ
                    wet(k-1) && wet(k) || continue
                    a = νz(0, 0, zᶜ[k-1], 0) / (Δzᶠ[k-1] * Δzᶜ[k-1])
                    b = νz(0, 0, zᶜ[k],   0) / (Δzᶠ[k-1] * Δzᶜ[k])
                else                # νz and Δzᶠ at faces, row spacing Δzᶜ
                    wet(k) || continue
                    a = wet(k-1) ? νz(0, 0, zᶠ[k],   0) / (Δzᶜ[k] * Δzᶠ[k-1]) : 0
                    b = wet(k+1) ? νz(0, 0, zᶠ[k+1], 0) / (Δzᶜ[k] * Δzᶠ[k])   : 0
                end
                k > 1  && (L̂[k, k-1] = a)
                k < Nz && (L̂[k, k+1] = b)
                L̂[k, k] = -(a + b)
            end

            return maximum(abs, L .- L̂) / maximum(abs, L̂)
        end

        Nz, Lz = 32, 1000.0
        uniform = (0, Lz)
        stretched = [Lz * (k / Nz)^1.3 for k in 0:Nz]

        immersed_boundaries = (nothing,
                               GridFittedBottom((x, y) -> 0.3 * Lz),
                               PartialCellBottom((x, y) -> 0.3 * Lz),
                               GridFittedBoundary((x, y, z) -> z > 0.7 * Lz))

        for arch in archs,
            closure_constructor in (VerticalScalarDiffusivity, ScalarDiffusivity),
            (LX, LZ) in ((Face, Center), (Center, Face)),
            z in (uniform, stretched),
            immersed_boundary in immersed_boundaries

            grid_kind = z isa Tuple ? "uniform" : "stretched"
            boundary_kind = isnothing(immersed_boundary) ? "" : ", $(nameof(typeof(immersed_boundary)))"
            @testset "[$(typeof(arch)), $(nameof(closure_constructor)), ($(nameof(LX)), Center, $(nameof(LZ))), $grid_kind$boundary_kind]" begin
                @test implicit_operator_rows(arch, closure_constructor, LX, LZ, Nz, z, Lz, immersed_boundary) < 1e-12
            end
        end
    end

    @testset "Vertically-implicit viscous stress on w" begin
        # The viscous tendency of w: the explicit −∂ⱼτ₃ⱼ plus the increment of the implicit solve
        function w_viscous_tendency(grid, closure, u₀, v₀, w₀, Δt)
            model = NonhydrostaticModel(grid; closure, advection=nothing)
            set!(model, u=u₀, v=v₀, w=w₀)
            w = model.velocities.w
            w⁰ = Array(interior(w))

            ∂ⱼτ₃ⱼ = KernelFunctionOperation{Center, Center, Face}(∂ⱼ_τ₃ⱼ, grid, model.closure, model.closure_fields,
                                                                 model.clock, fields(model), model.buoyancy)

            explicit_tendency = - Array(interior(compute!(Field(∂ⱼτ₃ⱼ))))

            implicit_step!(w, model.timestepper.implicit_solver, model.closure, model.closure_fields,
                           nothing, model.clock, fields(model), Δt)

            implicit_tendency = (Array(interior(w)) .- w⁰) ./ Δt

            return explicit_tendency .+ implicit_tendency, w⁰
        end

        for arch in archs
            Nx, Ny, Nz = 8, 8, 8
            Lx, Ly, Lz = 2, 2, 1
            grid = RectilinearGrid(arch, size=(Nx, Ny, Nz), x=(0, Lx), y=(0, Ly), z=(0, Lz),
                                   topology=(Periodic, Periodic, Bounded))
            Δx, Δy, Δz = Lx / Nx, Ly / Ny, Lz / Nz

            # A vortex between free-slip walls whose amplitudes use the discrete wavenumbers, so that it is
            # exactly divergence-free on the C-grid and an eigenmode of the discrete Laplacian with eigenvalue -(k² + l² + m²)
            kx, ky, kz = 2π / Lx, 2π / Ly, π / Lz
            k, l, m = 2sin(kx * Δx / 2) / Δx, 2sin(ky * Δy / 2) / Δy, 2sin(kz * Δz / 2) / Δz
            u₀(x, y, z) = - m / (2k) * sin(kx * x) * cos(ky * y) * cos(kz * z)
            v₀(x, y, z) = - m / (2l) * cos(kx * x) * sin(ky * y) * cos(kz * z)
            w₀(x, y, z) =              cos(kx * x) * cos(ky * y) * sin(kz * z)

            ν = 1
            Δt = 1e-5 * Δz^2 / ν    # small enough that the implicit increment is the implicit operator to O(Δt)
            VITD = VerticallyImplicitTimeDiscretization()

            G, w⁰ = w_viscous_tendency(grid, ScalarDiffusivity(; ν), u₀, v₀, w₀, Δt)
            @test view(G, :, :, 2:Nz) ≈ -ν * (k^2 + l^2 + m^2) .* view(w⁰, :, :, 2:Nz)

            # Face 1 is the boundary, where w vanishes and no tendency is computed
            faces = 2:Nz
            @testset "$name [$(typeof(arch))]" for (name, explicit, implicit) in (("ScalarDiffusivity",             ScalarDiffusivity(; ν),          ScalarDiffusivity(VITD; ν)),
                                               ("SmagorinskyLilly",              SmagorinskyLilly(),              SmagorinskyLilly(VITD)),
                                               ("AnisotropicMinimumDissipation", AnisotropicMinimumDissipation(), AnisotropicMinimumDissipation(VITD)))
                Gₑ, _ = w_viscous_tendency(grid, explicit, u₀, v₀, w₀, Δt)
                Gᵢ, _ = w_viscous_tendency(grid, implicit, u₀, v₀, w₀, Δt)
                Gₑ, Gᵢ = view(Gₑ, :, :, faces), view(Gᵢ, :, :, faces)
                @test maximum(abs, Gᵢ .- Gₑ) < 1e-4 * maximum(abs, Gₑ)
            end
        end
    end

    @testset "Vertically-implicit diffusion of a vortex between free-slip walls" begin
        for arch in archs
            Nx, Nz = 16, 16
            Lx, Lz = 2, 1
            grid = RectilinearGrid(arch, size=(Nx, Nz), x=(0, Lx), z=(0, Lz), topology=(Periodic, Flat, Bounded))
            Δx, Δz = Lx / Nx, Lz / Nz

            # Built from the discrete wavenumbers, the vortex is an exact eigenmode of the discrete Laplacian with
            # w = 0 and ∂z u = 0 at the walls, so it stays divergence-free and the pressure correction does nothing
            kx, kz = 2π / Lx, π / Lz
            k, m = 2sin(kx * Δx / 2) / Δx, 2sin(kz * Δz / 2) / Δz
            u₀(x, z) = - m / k * sin(kx * x) * cos(kz * z)
            w₀(x, z) =           cos(kx * x) * sin(kz * z)

            ν = 1
            closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν)

            for c in (1, 10)  # νΔt/Δz²
                Δt = c * Δz^2 / ν
                model = NonhydrostaticModel(grid; closure, advection=nothing, timestepper=:QuasiAdamsBashforth2)
                set!(model, u=u₀, w=w₀)
                u⁰, w⁰ = Array(interior(model.velocities.u)), Array(interior(model.velocities.w))
                time_step!(model, Δt)
                u¹, w¹ = Array(interior(model.velocities.u)), Array(interior(model.velocities.w))

                # Nothing is stepped explicitly, so the step is backward Euler on ∂t ϕ = ν ∂z² ϕ: ϕ¹ = ϕ⁰ / (1 + Δt ν m²) everywhere
                factor = 1 / (1 + Δt * ν * m^2)
                @test maximum(abs, w¹ .- factor .* w⁰) < 1e-10 * maximum(abs, w⁰)
                @test maximum(abs, u¹ .- factor .* u⁰) < 1e-10 * maximum(abs, u⁰)
            end
        end
    end

    @testset "Vertically-implicit diffusion of w with a nonzero top face velocity [$(typeof(arch))]" for arch in archs
        grid = RectilinearGrid(arch, size=4, z=(0, 1), topology=(Flat, Flat, Bounded))
        VITD = VerticallyImplicitTimeDiscretization()
        w = ZFaceField(grid)
        set!(w, z -> z) # ∂z² w = 0 with w = 1 on the top face, as under a free surface or an open top
        w⁰ = Array(interior(w))
        implicit_step!(w, implicit_diffusion_solver(VITD, grid), VerticalScalarDiffusivity(VITD; ν=1), nothing, nothing, Clock(grid), (;), 1)
        @test Array(interior(w)) ≈ w⁰
    end

    @testset "Vertically-implicit diffusion beneath an immersed bottom" begin
        # As a forcing or auxiliary field evaluated beneath the bottom would leave there
        nan_in_immersed_cells(i, j, k, grid, clock, fields) =
            ifelse(immersed_cell(i, j, k, grid), convert(eltype(grid), NaN), zero(grid))

        no_forcing(i, j, k, grid, clock, fields) = zero(grid)

        function implicitly_diffused_tracer(grid, forcing)
            closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), eltype(grid); κ=0.3)
            model = HydrostaticFreeSurfaceModel(grid; closure, tracers=:c, buoyancy=nothing,
                                                forcing=(; c=Forcing(forcing, discrete_form=true)))
            set!(model, c=(x, y, z) -> z)
            for _ in 1:3
                time_step!(model, 0.5)
            end
            return Array(interior(model.tracers.c))
        end

        @testset "[$(typeof(arch)), $FT]" for arch in archs, FT in float_types
            Nx, Ny, Nz = 3, 2, 8
            underlying_grid = RectilinearGrid(arch, FT, size=(Nx, Ny, Nz), x=(0, Nx), y=(0, Ny), z=(-Nz, 0),
                                              topology=(Periodic, Periodic, Bounded))

            # Columns without immersed cells, with their lower halves immersed, and entirely immersed
            bottom(x, y) = ifelse(x < 1, -Nz - 1, ifelse(x < 2, -(Nz ÷ 2), 0))
            grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom))

            immersed = compute!(Field(KernelFunctionOperation{Center, Center, Center}(immersed_cell, grid)))
            wet = Array(interior(immersed)) .== 0
            @test sum(wet) == Ny * (Nz + Nz ÷ 2)

            c_nan = implicitly_diffused_tracer(grid, nan_in_immersed_cells)
            c_ref = implicitly_diffused_tracer(grid, no_forcing)
            @test all(isfinite, c_nan[wet])
            @test c_nan[wet] == c_ref[wet]

            # The half-immersed column sees the same diffusion problem as a grid whose bottom lies at its immersed bottom
            half_grid = RectilinearGrid(arch, FT, size=(1, 1, Nz ÷ 2), x=(0, 1), y=(0, 1), z=(-(Nz ÷ 2), 0),
                                        topology=(Periodic, Periodic, Bounded))
            c_half = implicitly_diffused_tracer(half_grid, no_forcing)
            @test c_ref[2, 1, Nz÷2+1:Nz] ≈ c_half[1, 1, :]
        end
    end

    @testset "Closure tuples" begin
        for arch in archs, FT in float_types
            @test time_step_with_tupled_closure(FT, arch)
            # Test up to 6 closures in a tuple
            additional_closures = (VerticalScalarDiffusivity(κ=1e-6), VerticalScalarDiffusivity(κ=2e-5), ScalarDiffusivity(ν=1e-5), HorizontalScalarDiffusivity(κ=1e-5))
            @test time_step_with_tupled_closure(FT, arch, additional_closures...)
        end
    end

    @testset "IsopycnalSkewSymmetricDiffusivity" begin
        time_discretizations = [ExplicitTimeDiscretization(), VerticallyImplicitTimeDiscretization()]
        skew_flux_formulations = [DiffusiveFormulation(), AdvectiveFormulation()]
        for arch in archs, FT in float_types
            @testset "$(nameof(typeof(time_discretization))) and $(nameof(typeof(skew_flux_formulation))) [$(typeof(arch)), $FT]" for time_discretization in time_discretizations,
                                                                                                                                     skew_flux_formulation in skew_flux_formulations
                @test time_step_with_isopycnal_skew_symmetric_diffusivity(arch, FT, time_discretization, skew_flux_formulation)
            end
        end
    end

    @testset "Closures with nothing for ν or κ" begin
        grid = RectilinearGrid(CPU(), size=(6, 6, 6), extent=(1, 1, 1), halo=(3, 3, 3), topology=(Periodic, Periodic, Bounded))

        function step_with_closure(closure)
            model = NonhydrostaticModel(grid; closure, tracers=:c)
            set!(model, u=(x, y, z) -> sin(2π * x) * cos(2π * z), v=(x, y, z) -> cos(2π * y),
                        w=(x, y, z) -> sin(2π * y) * z, c=(x, y, z) -> exp(-20 * ((x - 1/2)^2 + (y - 1/2)^2)))
            time_step!(model, 1e-4)
            return map(Array ∘ interior, (model.velocities.u, model.velocities.v, model.velocities.w, model.tracers.c))
        end

        constructors = (ScalarDiffusivity, HorizontalScalarDiffusivity, VerticalScalarDiffusivity,
                        ScalarBiharmonicDiffusivity, HorizontalScalarBiharmonicDiffusivity, VerticalScalarBiharmonicDiffusivity)

        for constructor in constructors, (ν, κ) in ((nothing, 1e-3), (1e-3, nothing), (nothing, nothing))
            zero_ν = isnothing(ν) ? 0 : ν
            zero_κ = isnothing(κ) ? 0 : κ
            fields_with_nothing = step_with_closure(constructor(; ν, κ))
            fields_with_zero = step_with_closure(constructor(; ν=zero_ν, κ=zero_κ))
            @test all(fields_with_nothing .== fields_with_zero)
        end

        for (ν, κ) in ((nothing, 1e-3), (1e-3, nothing))
            zero_ν = isnothing(ν) ? 0 : ν
            zero_κ = isnothing(κ) ? 0 : κ
            fields_with_nothing = step_with_closure(ScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν, κ))
            fields_with_zero = step_with_closure(ScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=zero_ν, κ=zero_κ))
            @test all(fields_with_nothing .== fields_with_zero)
        end

        closure = ScalarDiffusivity(ν=nothing, κ=nothing)
        @test required_halo_size_x(on_architecture(CPU(), closure)) == 1
    end

    @testset "Diagnostics" begin
        for arch in archs
            @testset "$closurename [$(typeof(arch))]" for closurename in closures
                closure = @eval $closurename()
                compute_closure_specific_diffusive_cfl(arch, closure)
            end

            @testset "Tuple closure [$(typeof(arch))]" begin
                compute_closure_specific_diffusive_cfl(arch, (ScalarDiffusivity(),
                                                              ScalarBiharmonicDiffusivity(),
                                                              SmagorinskyLilly(),
                                                              AnisotropicMinimumDissipation()))
            end
        end
    end
end
