include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans: prognostic_state, restore_prognostic_state!
using Oceananigans.BuoyancyFormulations: reference_buoyancy, z_dot_g_bᶜᶜᶠ,
    thermal_expansionᶜᶜᶜ, thermal_expansionᶠᶜᶜ, thermal_expansionᶜᶠᶜ, thermal_expansionᶜᶜᶠ,
    haline_contractionᶜᶜᶜ, haline_contractionᶠᶜᶜ, haline_contractionᶜᶠᶜ, haline_contractionᶜᶜᶠ
using Oceananigans.Grids: MutableVerticalDiscretization, inactive_node, rnodes, znode
using Oceananigans.Models.HydrostaticFreeSurfaceModels: update_zstar_scaling!
using Oceananigans.Models.NonhydrostaticModels: update_hydrostatic_pressure!
using Oceananigans.Operators: Δzᶜᶜᶜ, Δzᶜᶜᶠ
using Oceananigans.ImmersedBoundaries: PartialCellVerticalBoundaries
using Oceananigans.Operators: δxᶠᵃᵃ, δyᵃᶠᵃ, δzᵃᵃᶠ, ∂xᶠᶜᶜ, ∂yᶜᶠᶜ, ∂zᶜᶜᶠ, ∂xᵣᶠᶜᶜ, ∂yᵣᶜᶠᶜ
using SeawaterPolynomials: BoussinesqEquationOfState, ρ′
using SeawaterPolynomials.TEOS10: RecenteredTEOS10EquationOfState, RecenteredTEOS10SeawaterPolynomial, TEOS10EquationOfState

#####
##### Float64 equivalence of the re-centered (new) and the TEOS-10 (old) buoyancy
#####

const z_faces = [-2000, -1600, -1250, -950, -700, -480, -300, -150, 0]
const Lx = 60e3
const Ly = 50e3

Tᵢ(x, y, z) = 4 + 12 * exp(z / 600) + 0.8 * sin(2π * x / Lx) * exp(z / 1000) + 0.3 * y / Ly
Sᵢ(x, y, z) = 34.6 + 0.6 * exp(z / 800) - 0.1 * cos(2π * x / Lx) + 0.05 * y / Ly
ηᵢ(x, y, z) = 0.2 + 0.7 * sin(2π * x / Lx) * cos(π * y / Ly)
seamount(x, y) = -2000 + 1200 * exp(-(x - Lx / 2)^2 / (Lx / 4)^2)

function equivalence_grid(arch, kind)
    z = kind == :static ? z_faces : MutableVerticalDiscretization(z_faces)
    grid = RectilinearGrid(arch; size=(6, 5, 8), x=(0, Lx), y=(0, Ly), z, halo=(3, 3, 3),
                           topology=(Periodic, Bounded, Bounded))

    kind == :immersed_zstar && return ImmersedBoundaryGrid(grid, GridFittedBottom(seamount))
    kind == :partial_cell_zstar && return ImmersedBoundaryGrid(grid, PartialCellBottom(seamount))
    return grid
end

function recentered_model(grid)
    equation_of_state = RecenteredTEOS10EquationOfState(grid, Tᵢ, Sᵢ)
    buoyancy = SeawaterBuoyancy(; equation_of_state)
    return @test_logs HydrostaticFreeSurfaceModel(grid; buoyancy, tracers=(:T, :S))
end

# Grids with a mutable vertical coordinate are displaced by a non-flat free surface
function set_initial_state!(model)
    set!(model, T=Tᵢ, S=Sᵢ)
    fill_halo_regions!(model.tracers)

    if model.grid isa Oceananigans.ImmersedBoundaries.MutableGridOfSomeKind
        set!(model, η=ηᵢ)
        fill_halo_regions!(model.free_surface.displacement)
        update_zstar_scaling!(model.grid, model.free_surface.displacement)
    end

    return nothing
end

maximum_relative_error(new, old) = maximum(abs(n - o) / abs(o) for (n, o) in zip(new, old) if o != 0)

"""
Compare buoyancy, buoyancy differences and sensitivities of the re-centered (new) and TEOS-10
(old) equations of state at every cell center and z-interface of the interior and of the first
halo cell below and above, `k = 0` and `k = Nz + 1` (`k = Nz + 2` for interfaces).
"""
function equivalence_errors(model)
    grid = model.grid
    C = model.tracers
    Nx, Ny, Nz = size(grid)
    new = model.buoyancy.formulation
    old = SeawaterBuoyancy(equation_of_state=TEOS10EquationOfState())
    b_ref = reference_buoyancy(model.buoyancy)
    kᵣ(k) = clamp(k, 1, Nz)

    centers = [(i, j, k) for i in 1:Nx, j in 1:Ny, k in 0:Nz+1]
    interfaces = [(i, j, k) for i in 1:Nx, j in 1:Ny, k in 0:Nz+2]

    # Immersed cells hold T = S = 0, far outside the range of the polynomial fits
    # (interpolations to x- and y-interfaces read the neighbouring cells to the west and south)
    wet(i, j, k) = !inactive_node(i, j, clamp(k, 1, Nz), grid, Center(), Center(), Center())
    wet_stencil(i, j, k) = wet(i, j, k) & wet(i-1, j, k) & wet(i, j-1, k)
    wet_centers = filter(p -> wet_stencil(p...), centers)
    wet_interfaces = filter(p -> wet_stencil(p...) && wet_stencil(p[1], p[2], p[3] - 1), interfaces)

    b_old = [buoyancy_perturbationᶜᶜᶜ(i, j, k, grid, old, C) for (i, j, k) in centers]
    b_new = [buoyancy_perturbationᶜᶜᶜ(i, j, k, grid, new, C) + b_ref[kᵣ(k)] for (i, j, k) in centers]

    # Normalized by the range of buoyancy across the wet cells. Both paths agree with each other to
    # the round-off of the old path, which forms g r′ / ρᵣ ≈ 10 m/s² before subtracting g, and so
    # errs by a few times 1e-15 m/s² (the re-centered path is exact to 1e-18 m/s²). With buoyancy
    # varying by 1.5e-2 m/s² across the domain, that is ≈ 1e-12 of the buoyancy range.
    b_wet = [buoyancy_perturbationᶜᶜᶜ(i, j, k, grid, old, C) for (i, j, k) in wet_centers if 1 ≤ k ≤ Nz]
    Δb = maximum(b_wet) - minimum(b_wet)
    buoyancy_error = maximum(abs, b_new .- b_old) / Δb

    old_force = BuoyancyForce(old)

    interface_buoyancy_error = maximum(1:Nz+1) do k
        maximum(Iterators.product(1:Nx, 1:Ny)) do (i, j)
            b̄_old = z_dot_g_bᶜᶜᶠ(i, j, k, grid, old_force, C)
            b̄_new = z_dot_g_bᶜᶜᶠ(i, j, k, grid, model.buoyancy, C) + (b_ref[kᵣ(k-1)] + b_ref[kᵣ(k)]) / 2
            abs(b̄_new - b̄_old) / Δb
        end
    end

    # Differences between adjacent cells, which involve no sensitivity
    δx_error = maximum(abs(δxᶠᵃᵃ(i, j, k, grid, buoyancy_perturbationᶜᶜᶜ, new, C) -
                           δxᶠᵃᵃ(i, j, k, grid, buoyancy_perturbationᶜᶜᶜ, old, C)) for (i, j, k) in centers) / Δb

    δy_error = maximum(abs(δyᵃᶠᵃ(i, j, k, grid, buoyancy_perturbationᶜᶜᶜ, new, C) -
                           δyᵃᶠᵃ(i, j, k, grid, buoyancy_perturbationᶜᶜᶜ, old, C)) for (i, j, k) in centers) / Δb

    δz_error = maximum(abs(δzᵃᵃᶠ(i, j, k, grid, buoyancy_perturbationᶜᶜᶜ, new, C) + b_ref[kᵣ(k)] - b_ref[kᵣ(k-1)] -
                           δzᵃᵃᶠ(i, j, k, grid, buoyancy_perturbationᶜᶜᶜ, old, C)) for (i, j, k) in interfaces if k ≤ Nz+1) / Δb

    T, S = C.T, C.S
    new_eos = new.equation_of_state
    old_eos = old.equation_of_state

    sensitivity_error = maximum((
        maximum_relative_error([thermal_expansionᶜᶜᶜ(i, j, k, grid, new_eos, T, S) for (i, j, k) in wet_centers],
                               [thermal_expansionᶜᶜᶜ(i, j, k, grid, old_eos, T, S) for (i, j, k) in wet_centers]),
        maximum_relative_error([thermal_expansionᶠᶜᶜ(i, j, k, grid, new_eos, T, S) for (i, j, k) in wet_centers],
                               [thermal_expansionᶠᶜᶜ(i, j, k, grid, old_eos, T, S) for (i, j, k) in wet_centers]),
        maximum_relative_error([thermal_expansionᶜᶠᶜ(i, j, k, grid, new_eos, T, S) for (i, j, k) in wet_centers],
                               [thermal_expansionᶜᶠᶜ(i, j, k, grid, old_eos, T, S) for (i, j, k) in wet_centers]),
        maximum_relative_error([thermal_expansionᶜᶜᶠ(i, j, k, grid, new_eos, T, S) for (i, j, k) in wet_interfaces],
                               [thermal_expansionᶜᶜᶠ(i, j, k, grid, old_eos, T, S) for (i, j, k) in wet_interfaces]),
        maximum_relative_error([haline_contractionᶜᶜᶜ(i, j, k, grid, new_eos, T, S) for (i, j, k) in wet_centers],
                               [haline_contractionᶜᶜᶜ(i, j, k, grid, old_eos, T, S) for (i, j, k) in wet_centers]),
        maximum_relative_error([haline_contractionᶠᶜᶜ(i, j, k, grid, new_eos, T, S) for (i, j, k) in wet_centers],
                               [haline_contractionᶠᶜᶜ(i, j, k, grid, old_eos, T, S) for (i, j, k) in wet_centers]),
        maximum_relative_error([haline_contractionᶜᶠᶜ(i, j, k, grid, new_eos, T, S) for (i, j, k) in wet_centers],
                               [haline_contractionᶜᶠᶜ(i, j, k, grid, old_eos, T, S) for (i, j, k) in wet_centers]),
        maximum_relative_error([haline_contractionᶜᶜᶠ(i, j, k, grid, new_eos, T, S) for (i, j, k) in wet_interfaces],
                               [haline_contractionᶜᶜᶠ(i, j, k, grid, old_eos, T, S) for (i, j, k) in wet_interfaces])))

    # Buoyancy gradients g (α ∂T - β ∂S), normalized by g (|α ∂T| + |β ∂S|)
    g = old.gravitational_acceleration

    function gradient_error(∂b, α, β, ∂, points)
        return maximum(points) do (i, j, k)
            scale = g * (abs(α(i, j, k, grid, old_eos, T, S) * ∂(i, j, k, grid, T)) +
                         abs(β(i, j, k, grid, old_eos, T, S) * ∂(i, j, k, grid, S)))
            error = abs(∂b(i, j, k, grid, new, C) - ∂b(i, j, k, grid, old, C))
            scale == 0 ? zero(error) : error / scale
        end
    end

    interior_interfaces = filter(p -> 1 ≤ p[3] ≤ Nz+1, wet_interfaces)
    interior_centers = filter(p -> 1 ≤ p[3] ≤ Nz, wet_centers)

    gradient_errors = (
        ∂z_b  = gradient_error(∂z_b,  thermal_expansionᶜᶜᶠ, haline_contractionᶜᶜᶠ, ∂zᶜᶜᶠ,  interior_interfaces),
        ∂x_b  = gradient_error(∂x_b,  thermal_expansionᶠᶜᶜ, haline_contractionᶠᶜᶜ, ∂xᶠᶜᶜ,  interior_centers),
        ∂y_b  = gradient_error(∂y_b,  thermal_expansionᶜᶠᶜ, haline_contractionᶜᶠᶜ, ∂yᶜᶠᶜ,  interior_centers),
        ∂xᵣ_b = gradient_error(∂xᵣ_b, thermal_expansionᶠᶜᶜ, haline_contractionᶠᶜᶜ, ∂xᵣᶠᶜᶜ, interior_centers),
        ∂yᵣ_b = gradient_error(∂yᵣ_b, thermal_expansionᶜᶠᶜ, haline_contractionᶜᶠᶜ, ∂yᵣᶜᶠᶜ, interior_centers))

    return (; buoyancy_error, interface_buoyancy_error, δx_error, δy_error, δz_error, sensitivity_error, gradient_errors)
end

"""
Compare the hydrostatic pressure of the re-centered (new) and TEOS-10 (old) equations of state on
the wet cells. The new pressure plus the pressure of `b_ref`, integrated with the same quadrature,
equals the old pressure. With partial cells, the pressure is integrated on the underlying grid.
"""
function hydrostatic_pressure_error(model)
    grid = model.grid
    C = model.tracers
    Nx, Ny, Nz = size(grid)
    arch = architecture(grid)
    old = BuoyancyForce(SeawaterBuoyancy(equation_of_state=TEOS10EquationOfState()))
    b_ref = reference_buoyancy(model.buoyancy)

    p_old = CenterField(grid)
    p_new = CenterField(grid)
    update_hydrostatic_pressure!(p_old, arch, grid, old, C)
    update_hydrostatic_pressure!(p_new, arch, grid, model.buoyancy, C)

    partial_cells = grid isa ImmersedBoundaryGrid && grid.immersed_boundary isa PartialCellVerticalBoundaries
    integration_grid = partial_cells ? grid.underlying_grid : grid

    error = 0.0
    wet_buoyancy = Float64[]

    for i in 1:Nx, j in 1:Ny
        p_ref = - b_ref[Nz] * Δzᶜᶜᶜ(i, j, Nz, integration_grid) / 2
        for k in Nz:-1:1
            k < Nz && (p_ref -= (b_ref[k] + b_ref[k+1]) / 2 * Δzᶜᶜᶠ(i, j, k+1, integration_grid))
            inactive_node(i, j, k, grid, Center(), Center(), Center()) && continue
            error = max(error, abs(p_new[i, j, k] + p_ref - p_old[i, j, k]))
            push!(wet_buoyancy, buoyancy_perturbationᶜᶜᶜ(i, j, k, grid, old.formulation, C))
        end
    end

    # Normalized by the range of buoyancy across the wet cells times the depth of the domain
    return error / ((maximum(wet_buoyancy) - minimum(wet_buoyancy)) * grid.Lz)
end

#####
##### Short hydrostatic runs with the old and the new equation of state
#####

function run_difference(arch, grid_kind)
    grid = RectilinearGrid(arch; size=(8, 8, 8), x=(0, Lx), y=(0, Ly), z=z_faces, halo=(3, 3, 3),
                           topology=(Periodic, Bounded, Bounded))

    grid = grid_kind == :immersed ? ImmersedBoundaryGrid(grid, GridFittedBottom(seamount)) : grid

    models = map((TEOS10EquationOfState(), RecenteredTEOS10EquationOfState(grid, Tᵢ, Sᵢ))) do equation_of_state
        model = HydrostaticFreeSurfaceModel(grid; buoyancy = SeawaterBuoyancy(; equation_of_state),
                                            tracers = (:T, :S), coriolis = FPlane(f=1e-4))
        set!(model, T=Tᵢ, S=Sᵢ)
        for n in 1:20
            time_step!(model, 600)
        end
        model
    end

    old, new = models
    state(model) = (u = interior(model.velocities.u), v = interior(model.velocities.v),
                     T = interior(model.tracers.T), S = interior(model.tracers.S),
                     η = interior(model.free_surface.displacement))

    # Maximum difference relative to the maximum change since the initial condition
    initial = HydrostaticFreeSurfaceModel(grid; tracers=(:T, :S), buoyancy=SeawaterBuoyancy(equation_of_state=TEOS10EquationOfState()))
    set!(initial, T=Tᵢ, S=Sᵢ)

    return map(state(old), state(new), state(initial)) do o, n, i
        change = maximum(abs, Array(o) .- Array(i))
        maximum(abs, Array(n) .- Array(o)) / change
    end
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

@testset "Recentered TEOS-10 equation of state" begin
    for arch in archs
        @testset "Buoyancy equivalence on $grid_kind grid [$(typeof(arch))]" for grid_kind in (:static, :zstar, :immersed_zstar, :partial_cell_zstar)
            model = recentered_model(equivalence_grid(arch, grid_kind))
            set_initial_state!(model)

            errors = equivalence_errors(model)

            @test hydrostatic_pressure_error(model) < 2e-12

            @test errors.buoyancy_error < 2e-12
            @test errors.interface_buoyancy_error < 2e-12
            @test errors.δx_error < 2e-12
            @test errors.δy_error < 2e-12
            @test errors.δz_error < 2e-12

            # The re-centered sensitivities are exact derivatives of the polynomial, while those of
            # TEOS10EquationOfState are separately tabulated polynomials (relative difference ≲ 4.5e-9)
            @test errors.sensitivity_error < 5e-9
            @test all(error -> error < 5e-9, errors.gradient_errors)
        end

        @testset "Hydrostatic model run with $grid_kind static grid [$(typeof(arch))]" for grid_kind in (:rectilinear, :immersed)
            differences = run_difference(arch, grid_kind)
            @test all(difference -> difference < 1e-10, differences)
        end

        @testset "The new path uses the re-centered polynomial [$(typeof(arch))]" begin
            # Doubling every coefficient of the re-centered polynomial exactly doubles ρ″ and the
            # re-centered sensitivities, but leaves every function of (θ, Sᴬ, Z) unchanged
            model = recentered_model(equivalence_grid(arch, :immersed_zstar))
            set_initial_state!(model)

            grid = model.grid
            C = model.tracers
            buoyancy = model.buoyancy.formulation
            eos = buoyancy.equation_of_state
            polynomial = eos.seawater_polynomial

            doubled_polynomial = RecenteredTEOS10SeawaterPolynomial(2 .* polynomial.coefficients,
                                                                    polynomial.reference_temperature,
                                                                    polynomial.reference_salinity,
                                                                    polynomial.reference_scaled_salinity,
                                                                    polynomial.reference_geopotential_height)

            doubled_eos = BoussinesqEquationOfState(doubled_polynomial, eos.reference_density)
            doubled = SeawaterBuoyancy(equation_of_state = doubled_eos)

            Nz = size(grid, 3)
            T, S = C.T, C.S

            for i in 1:6, j in 1:5, k in 0:Nz+1
                @test buoyancy_perturbationᶜᶜᶜ(i, j, k, grid, doubled, C) == 2 * buoyancy_perturbationᶜᶜᶜ(i, j, k, grid, buoyancy, C)
                @test ∂x_b(i, j, k, grid, doubled, C) == 2 * ∂x_b(i, j, k, grid, buoyancy, C)
                @test ∂y_b(i, j, k, grid, doubled, C) == 2 * ∂y_b(i, j, k, grid, buoyancy, C)
                @test ∂xᵣ_b(i, j, k, grid, doubled, C) == 2 * ∂xᵣ_b(i, j, k, grid, buoyancy, C)
                @test ∂yᵣ_b(i, j, k, grid, doubled, C) == 2 * ∂yᵣ_b(i, j, k, grid, buoyancy, C)
                @test ∂z_b(i, j, k, grid, doubled, C) == 2 * ∂z_b(i, j, k, grid, buoyancy, C)
                @test thermal_expansionᶜᶜᶜ(i, j, k, grid, doubled_eos, T, S) == 2 * thermal_expansionᶜᶜᶜ(i, j, k, grid, eos, T, S)
                @test haline_contractionᶜᶜᶠ(i, j, k, grid, doubled_eos, T, S) == 2 * haline_contractionᶜᶜᶠ(i, j, k, grid, eos, T, S)
            end

            # The top buoyancy flux used by closures goes through the re-centered sensitivities too
            heat_flux_bcs = (T = FluxBoundaryCondition(1e-4), S = FluxBoundaryCondition(1e-6))
            model_fields = merge(model.velocities, C)
            for i in 1:6, j in 1:5
                @test top_buoyancy_flux(i, j, grid, doubled, heat_flux_bcs, model.clock, model_fields) ==
                        2 * top_buoyancy_flux(i, j, grid, buoyancy, heat_flux_bcs, model.clock, model_fields)
            end
        end

        @testset "Other equations of state are unchanged [$(typeof(arch))]" begin
            grid = equivalence_grid(arch, :static)
            teos10 = SeawaterBuoyancy(equation_of_state=TEOS10EquationOfState())
            model = HydrostaticFreeSurfaceModel(grid; buoyancy=teos10, tracers=(:T, :S))
            set!(model, T=Tᵢ, S=Sᵢ)

            @test model.buoyancy.formulation === teos10
            @test isnothing(prognostic_state(model).buoyancy)

            T, S = model.tracers
            g = teos10.gravitational_acceleration
            eos = teos10.equation_of_state
            for i in 1:6, j in 1:5, k in 1:8
                Z = znode(i, j, k, grid, Center(), Center(), Center())
                @test buoyancy_perturbationᶜᶜᶜ(i, j, k, grid, teos10, model.tracers) ==
                        - (g * ρ′(T[i, j, k], S[i, j, k], Z, eos) / eos.reference_density)
            end
        end

        @testset "Reference state construction and validation [$(typeof(arch))]" begin
            grid = equivalence_grid(arch, :immersed_zstar)
            eos = RecenteredTEOS10EquationOfState(grid, Tᵢ, Sᵢ)
            polynomial = eos.seawater_polynomial

            # The reference state is the area-weighted mean of the wet cells of each level
            T = CenterField(grid)
            set!(T, Tᵢ)
            T_cpu = on_architecture(CPU(), interior(T))
            cpu_grid = on_architecture(CPU(), grid)
            Nx, Ny, Nz = size(grid)
            for k in 1:Nz
                wet = [!inactive_node(i, j, k, cpu_grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny]
                @test polynomial.reference_temperature[k] ≈ sum(T_cpu[:, :, k] .* wet) / sum(wet)
            end

            @test any(k -> !all(j -> all(i -> !inactive_node(i, j, k, cpu_grid, Center(), Center(), Center()), 1:Nx), 1:Ny), 1:Nz)
            @test polynomial.reference_geopotential_height == rnodes(grid, Center())

            # Equations of state are converted to the float type of the buoyancy
            float32_buoyancy = SeawaterBuoyancy(Float32, equation_of_state=eos)
            @test eltype(float32_buoyancy.equation_of_state) == Float32
            @test eltype(float32_buoyancy.equation_of_state.seawater_polynomial.coefficients) == Float32

            # The number of reference levels must match the grid
            short_eos = RecenteredTEOS10EquationOfState(polynomial.reference_temperature[1:end-1],
                                                        polynomial.reference_salinity[1:end-1],
                                                        polynomial.reference_geopotential_height[1:end-1])

            @test_throws ArgumentError HydrostaticFreeSurfaceModel(equivalence_grid(arch, :static);
                                                                   buoyancy = SeawaterBuoyancy(equation_of_state=short_eos),
                                                                   tracers = (:T, :S))

            # Statically unstable reference profiles are flagged
            unstable_eos = RecenteredTEOS10EquationOfState(reverse(polynomial.reference_temperature),
                                                           polynomial.reference_salinity,
                                                           polynomial.reference_geopotential_height)

            @test_logs (:warn, r"not stably stratified") HydrostaticFreeSurfaceModel(equivalence_grid(arch, :static);
                                                                                    buoyancy = SeawaterBuoyancy(equation_of_state=unstable_eos),
                                                                                    tracers = (:T, :S))
        end

        @testset "Checkpointing the reference state [$(typeof(arch))]" begin
            dir = mktempdir()
            grid = equivalence_grid(arch, :static)
            model = recentered_model(grid)
            set!(model, T=Tᵢ, S=Sᵢ)
            simulation = Simulation(model, Δt=600, stop_iteration=2, verbose=false)
            simulation.output_writers[:checkpointer] = Checkpointer(model; schedule=IterationInterval(2), dir, prefix="recentered")
            run!(simulation)

            # A model with another reference state is restored to the checkpointed one
            other_eos = RecenteredTEOS10EquationOfState(grid, (x, y, z) -> Tᵢ(x, y, z) + 1, Sᵢ)
            new_model = HydrostaticFreeSurfaceModel(grid; buoyancy=SeawaterBuoyancy(equation_of_state=other_eos), tracers=(:T, :S))
            new_simulation = Simulation(new_model, Δt=600, stop_iteration=4, verbose=false)
            new_simulation.output_writers[:checkpointer] = Checkpointer(new_model; schedule=IterationInterval(2), dir, prefix="recentered")

            @test_logs (:info, r"^Picking up simulation from checkpoint") set!(new_simulation; checkpoint=:latest)

            for name in propertynames(model.buoyancy.formulation.equation_of_state.seawater_polynomial)
                restored = getproperty(new_model.buoyancy.formulation.equation_of_state.seawater_polynomial, name)
                original = getproperty(model.buoyancy.formulation.equation_of_state.seawater_polynomial, name)
                @test Array(restored) == Array(original)
            end

            @test reference_buoyancy(new_model.buoyancy) == reference_buoyancy(model.buoyancy)

            rm(dir; recursive=true)
        end

        @testset "Float32 kernel safety with $bottom [$(typeof(arch))]" for bottom in (:grid_fitted, :partial_cell)
            grid = RectilinearGrid(arch, Float32; size=(6, 5, 8), x=(0, Lx), y=(0, Ly),
                                   z=MutableVerticalDiscretization(z_faces), halo=(3, 3, 3),
                                   topology=(Periodic, Bounded, Bounded))

            grid = ImmersedBoundaryGrid(grid, bottom == :partial_cell ? PartialCellBottom(seamount) : GridFittedBottom(seamount))

            equation_of_state = RecenteredTEOS10EquationOfState(grid, Tᵢ, Sᵢ)
            buoyancy = SeawaterBuoyancy(Float32; equation_of_state)
            model = @test_logs HydrostaticFreeSurfaceModel(grid; buoyancy, tracers=(:T, :S))
            set_initial_state!(model)

            formulation = model.buoyancy.formulation
            eos = formulation.equation_of_state
            C = model.tracers
            T, S = C

            @test eltype(eos.seawater_polynomial.coefficients) == Float32

            # Kernel arguments as they reach a kernel
            device_grid = Adapt.adapt(arch, grid)
            device_formulation = Adapt.adapt(arch, formulation)
            device_C = Adapt.adapt(arch, C)
            device_eos = device_formulation.equation_of_state
            device_T, device_S = device_C

            buoyancy_functions = ((buoyancy_perturbationᶜᶜᶜ, (2, 2, 0, device_grid, device_formulation, device_C)),
                                  (∂x_b,  (2, 2, 3, device_grid, device_formulation, device_C)),
                                  (∂y_b,  (2, 2, 3, device_grid, device_formulation, device_C)),
                                  (∂xᵣ_b, (2, 2, 3, device_grid, device_formulation, device_C)),
                                  (∂yᵣ_b, (2, 2, 3, device_grid, device_formulation, device_C)),
                                  (∂z_b,  (2, 2, 3, device_grid, device_formulation, device_C)),
                                  (thermal_expansionᶜᶜᶜ,  (2, 2, 9, device_grid, device_eos, device_T, device_S)),
                                  (thermal_expansionᶜᶜᶠ,  (2, 2, 10, device_grid, device_eos, device_T, device_S)),
                                  (haline_contractionᶠᶜᶜ, (2, 2, 3, device_grid, device_eos, device_T, device_S)),
                                  (haline_contractionᶜᶠᶜ, (2, 2, 3, device_grid, device_eos, device_T, device_S)))

            for (f, arguments) in buoyancy_functions
                @test @inferred(f(arguments...)) isa Float32
                f(arguments...)
                @test (@allocated f(arguments...)) == 0
                @test !computes_in_float64(f, arguments...)
            end

            # The hydrostatic pressure kernel, which evaluates buoyancy on the immersed grid with partial cells
            update_hydrostatic_pressure!(model.pressure.pHY′, arch, grid, model.buoyancy, C)
            @test eltype(model.pressure.pHY′) == Float32

            if arch isa CPU
                pressure_kernel = Oceananigans.Models.NonhydrostaticModels.cpu__update_hydrostatic_pressure!
                is_float32_recentered(mi) = occursin("RecenteredTEOS10SeawaterPolynomial{Float32", string(mi.specTypes))
                compiled = filter(is_float32_recentered, [mi for m in methods(pressure_kernel) for mi in Base.specializations(m)])
                @test !isempty(compiled)

                for mi in compiled, (code, return_type) in Base.code_typed_by_type(mi.specTypes; optimize=true)
                    types = [Core.Compiler.widenconst(type) for type in code.ssavaluetypes]
                    @test !(Float64 in types || any(contains_float64, code.code))
                end
            end
        end
    end
end
