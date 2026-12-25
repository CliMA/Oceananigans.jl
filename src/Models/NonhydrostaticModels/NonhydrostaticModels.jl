module NonhydrostaticModels

export NonhydrostaticModel, BackgroundField, BackgroundFields, TopPressure, top_pressure_potential

using Adapt: Adapt, adapt
using KernelAbstractions: @index, @kernel

using Oceananigans: Oceananigans, fields, prognostic_fields
using Oceananigans.Advection: Advection, cell_advection_timescale
using Oceananigans.Architectures: Architectures
using Oceananigans.DistributedComputations: DistributedComputations, Distributed, DistributedFFTBasedPoissonSolver,
                                            DistributedFourierTridiagonalPoissonSolver, reconstruct_global_grid
using Oceananigans.Fields: Fields
using Oceananigans.Grids: Center, Face, Flat, Periodic, XYZRegularRG, grid, halo_size
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Models: Models
using Oceananigans.Simulations: Simulations, timestepper
using Oceananigans.Solvers: ConjugateGradientPoissonSolver, FFTBasedPoissonSolver, FourierTridiagonalPoissonSolver,
                            GridWithFFTSolver, GridWithFourierTridiagonalSolver, HomogeneousZFormulation,
                            InhomogeneousFormulation, ZDirection
using Oceananigans.TimeSteppers: TimeSteppers, substep_lagrangian_particles!, update_lagrangian_particle_state!,
                                 update_state!
using Oceananigans.TurbulenceClosures: TurbulenceClosures
using Oceananigans.Utils: foreach_name, named_tuple, sum_of_velocities, SIGNATURES, TYPEDSIGNATURES

using ..Models: enforce_net_zero_transport!, initialize_boundary_transport

function nonhydrostatic_pressure_solver(::Distributed, local_grid::XYZRegularRG, ::Nothing)
    global_grid = reconstruct_global_grid(local_grid)
    return DistributedFFTBasedPoissonSolver(global_grid, local_grid)
end

function nonhydrostatic_pressure_solver(::Distributed, local_grid::GridWithFourierTridiagonalSolver, ::Nothing)
    global_grid = reconstruct_global_grid(local_grid)
    return DistributedFourierTridiagonalPoissonSolver(global_grid, local_grid)
end

nonhydrostatic_pressure_solver(arch, grid::XYZRegularRG, ::Nothing) = FFTBasedPoissonSolver(grid)

function nonhydrostatic_pressure_solver(arch, grid::GridWithFourierTridiagonalSolver, ::Nothing)
    return FourierTridiagonalPoissonSolver(grid)
end

function nonhydrostatic_pressure_solver(arch, grid::Union{GridWithFourierTridiagonalSolver, XYZRegularRG}, free_surface)
    tridiagonal_formulation = InhomogeneousFormulation(ZDirection())
    return FourierTridiagonalPoissonSolver(grid; tridiagonal_formulation)
end

# fallback
nonhydrostatic_pressure_solver(arch, grid, ::Nothing) = ConjugateGradientPoissonSolver(grid)

const IBGWithFFT = ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:GridWithFFTSolver}
nonhydrostatic_pressure_solver(arch, ibg::IBGWithFFT, ::Nothing) = naive_solver_with_warning(arch, ibg, nothing)
nonhydrostatic_pressure_solver(arch, ibg::IBGWithFFT, fs) = naive_solver_with_warning(arch, ibg, fs)

function naive_solver_with_warning(arch, ibg, free_surface)
    msg = """The FFT-based pressure_solver for NonhydrostaticModels on ImmersedBoundaryGrid
          is approximate and will probably produce velocity fields that are divergent
          adjacent to the immersed boundary. An experimental but improved pressure_solver
          is available which may be used by writing

              using Oceananigans.Solvers: ConjugateGradientPoissonSolver
              pressure_solver = ConjugateGradientPoissonSolver(grid)
              model = NonhydrostaticModel(grid; pressure_solver)

          Please report issues to https://github.com/CliMA/Oceananigans.jl/issues.
          """
    @warn msg

    return nonhydrostatic_pressure_solver(arch, ibg.underlying_grid, free_surface)
end


nonhydrostatic_pressure_solver(grid, free_surface) = nonhydrostatic_pressure_solver(architecture(grid), grid, free_surface)

const HomogeneousZPreconditioner = Union{FFTBasedPoissonSolver, FourierTridiagonalPoissonSolver{<:Any, <:HomogeneousZFormulation}}

free_surface_preconditioner(preconditioner::HomogeneousZPreconditioner, free_surface) = nonhydrostatic_pressure_solver(preconditioner.grid, free_surface)
free_surface_preconditioner(preconditioner, free_surface) = preconditioner

#####
##### NonhydrostaticModel definition
#####

include("background_fields.jl")
include("nonhydrostatic_model.jl")
include("pressure_field.jl")
include("show_nonhydrostatic_model.jl")
include("set_nonhydrostatic_model.jl")

#####
##### AbstractModel interface
#####

function Advection.cell_advection_timescale(model::NonhydrostaticModel)
    grid = model.grid
    velocities = total_velocities(model)
    return cell_advection_timescale(grid, velocities)
end

"""
$(TYPEDSIGNATURES)

Return a flattened `NamedTuple` of the fields in `model.velocities`, `model.tracers`, and any
auxiliary fields for a `NonhydrostaticModel` model.
"""
Oceananigans.fields(model::NonhydrostaticModel) = merge(model.velocities,
                                                        model.tracers,
                                                        model.auxiliary_fields,
                                                        biogeochemical_auxiliary_fields(model.biogeochemistry))

"""
$(TYPEDSIGNATURES)

Return a flattened `NamedTuple` of the prognostic fields associated with `NonhydrostaticModel`.
"""
Oceananigans.prognostic_fields(model::NonhydrostaticModel) = merge(model.velocities, model.tracers)

# Unpack model.particles to update particle properties. See Models/LagrangianParticleTracking/LagrangianParticleTracking.jl
TimeSteppers.substep_lagrangian_particles!(model::NonhydrostaticModel, Δt, stage) = substep_lagrangian_particles!(model.particles, model, Δt, stage)
TimeSteppers.update_lagrangian_particle_state!(model::NonhydrostaticModel) = update_lagrangian_particle_state!(model.particles, model)

include("cache_nonhydrostatic_tendencies.jl")
include("nonhydrostatic_ab2_step.jl")
include("nonhydrostatic_rk3_substep.jl")
include("solve_for_pressure.jl")
include("update_hydrostatic_pressure.jl")
include("immersed_top_hydrostatic_pressure.jl")
include("top_pressure.jl")
include("update_nonhydrostatic_model_state.jl")
include("pressure_correction.jl")
include("nonhydrostatic_pressure_projection_rk3_substep.jl")
include("nonhydrostatic_tendency_kernel_functions.jl")
include("compute_nonhydrostatic_tendencies.jl")
include("compute_nonhydrostatic_buffer_tendencies.jl")

end # module
