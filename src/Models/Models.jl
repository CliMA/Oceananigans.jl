module Models

export
    NonhydrostaticModel, BackgroundField, BackgroundFields,
    ShallowWaterModel, ConservativeFormulation, VectorInvariantFormulation,
    HydrostaticFreeSurfaceModel, ZStarCoordinate, ZCoordinate,
    ExplicitFreeSurface, ImplicitFreeSurface, SplitExplicitFreeSurface,
    PrescribedVelocityFields, PressureField,
    LagrangianParticles, DroguedParticleDynamics, CountingSort, ComparisonSort,
    ParticleBoundaryConditions, ReflectingBoundary, AbsorbingBoundary,
    BoundaryConditionOperation, ForcingOperation,
    seawater_density,
    BulkDrag, BulkDragFunction, BulkDragBoundaryCondition,
    XDirectionBulkDragFunction, YDirectionBulkDragFunction, ZDirectionBulkDragFunction,
    LinearFormulation, QuadraticFormulation,
    BoundaryAdjacentMean, boundary_total_area,
    initialize_boundary_transport, enforce_net_zero_transport!,
    TopPressure, top_pressure_potential

using Adapt: Adapt, adapt
using GPUArraysCore: GPUArraysCore
using JLD2: JLD2, jldopen

using Oceananigans: Oceananigans, AbstractModel, fields, prognostic_fields
using Oceananigans.AbstractOperations: AbstractOperation
using Oceananigans.Advection: AbstractAdvectionScheme, Centered
using Oceananigans.Architectures: on_architecture,
                                  Architectures
using Oceananigans.BoundaryConditions: BoundaryConditions
using Oceananigans.Diagnostics: Diagnostics, NaNChecker
using Oceananigans.DistributedComputations: DistributedComputations
using Oceananigans.Fields: Fields, Field, TracerFields, ZeroField, set!
using Oceananigans.Grids: Grids, AbstractGrid, grid, halo_size, inflate_halo_size
using Oceananigans.OutputReaders: extract_field_time_series, update_field_time_series!
using Oceananigans.OutputWriters: OutputWriters, checkpointer_address
using Oceananigans.Solvers: Solvers
using Oceananigans.TimeSteppers: TimeSteppers, Clock, MultiStageTimeStepper, clock_convert, kernel_time_type, reset!
using Oceananigans.Units: Time
using Oceananigans.Utils: @apply_regionally, TYPEDSIGNATURES

# A prototype interface for AbstractModel.
#
# We assume that model has some properties:
#   - model.clock::Clock
#
# Models with grids should override `architecture` and `eltype`.

Solvers.iteration(model::AbstractModel) = model.clock.iteration
Base.time(model::AbstractModel) = model.clock.time
Base.eltype(model::AbstractModel) = Float64
Grids.grid(model::AbstractModel) = model.grid
Architectures.architecture(model::AbstractModel) = nothing
Oceananigans.initialize!(model::AbstractModel) = nothing
total_velocities(model::AbstractModel) = nothing

# Fallback for any abstract model that does not contain `FieldTimeSeries`es
update_model_field_time_series!(model::AbstractModel, clock::Clock) = nothing
update_model_field_time_series!(model::AbstractModel, first_time::Time, last_time::Time) = nothing

#####
##### Model-building utilities
#####

function validate_model_halo(grid, tendency_terms...)
    user_halo = halo_size(grid)
    required_halo = inflate_halo_size(1, 1, 1, grid, tendency_terms...)

    any(user_halo .< required_halo) &&
        throw(ArgumentError("The grid halo $user_halo must be at least equal to $required_halo. \n \
                            Note that an ImmersedBoundaryGrid requires an extra halo point in all \n \
                            non-flat directions compared to a non-immersed boundary grid."))
end

#
# Recursive util for building NamedTuples of boundary conditions from NamedTuples of fields
#
# Note: ignores tuples, including tuples of Symbols (tracer names) and
# tuples of DiffusivityFields (which occur for tupled closures)

extract_boundary_conditions(::Nothing) = NamedTuple()
extract_boundary_conditions(::Tuple) = NamedTuple()

function extract_boundary_conditions(field_tuple::NamedTuple)
    names = propertynames(field_tuple)
    bcs = Tuple(extract_boundary_conditions(field) for field in field_tuple)
    return NamedTuple{names}(bcs)
end

extract_boundary_conditions(field::Field) = field.boundary_conditions

# Util for validation tracer advection schemes

""" Returns a default_tracer_advection, tracer_advection `tuple`. """
validate_tracer_advection(invalid_tracer_advection, grid) = error("$invalid_tracer_advection is invalid tracer_advection!")
validate_tracer_advection(tracer_advection_tuple::NamedTuple, grid) = Centered(), tracer_advection_tuple
validate_tracer_advection(tracer_advection::AbstractAdvectionScheme, grid) = tracer_advection, NamedTuple()
validate_tracer_advection(tracer_advection::Nothing, grid) = nothing, NamedTuple()

# Tracer names are passed separately so that they are compile-time constants
materialize_tracers(tracers::NamedTuple, tracer_names, grid, boundary_conditions) = TracerFields(tracers, grid, boundary_conditions)
materialize_tracers(tracers, tracer_names, grid, boundary_conditions) = TracerFields(tracer_names, grid, boundary_conditions)

timestepper_name(timestepper::Symbol) = Val(timestepper)
timestepper_name(timestepper) = timestepper

# Used in both NonhydrostaticModels and HydrostaticFreeSurfaceModels
function materialize_free_surface end

default_free_surface_boundary_conditions(free_surface, user_boundary_conditions) = NamedTuple()

# Communication - Computation overlap in distributed models
include("interleave_communication_and_computation.jl")

# Open-boundary transport: per-boundary integrals, initialization, and the
# net-zero transport correction `enforce_net_zero_transport!` that enforces the
# solvability condition of a Neumann pressure problem. NonhydrostaticModel uses
# it for velocities; anelastic models can use it for momentum (ρu, ρv, ρw).
include("boundary_transport.jl")

# Boundary mean / area utilities used by model submodules. Must come after
# `boundary_transport.jl` because `boundary_total_area` dispatches to the
# `get_*_area` helpers defined there.
include("boundary_mean.jl")

#####
##### All the code
#####

include("NonhydrostaticModels/NonhydrostaticModels.jl")
include("HydrostaticFreeSurfaceModels/HydrostaticFreeSurfaceModels.jl")
include("ShallowWaterModels/ShallowWaterModels.jl")
include("LagrangianParticleTracking/LagrangianParticleTracking.jl")

using .NonhydrostaticModels: NonhydrostaticModel, PressureField, BackgroundField, BackgroundFields, TopPressure, top_pressure_potential

using .HydrostaticFreeSurfaceModels:
    HydrostaticFreeSurfaceModel,
    ExplicitFreeSurface, ImplicitFreeSurface, SplitExplicitFreeSurface,
    PrescribedVelocityFields, ZStarCoordinate, ZCoordinate

using .ShallowWaterModels: ShallowWaterModel, ConservativeFormulation, VectorInvariantFormulation
using .LagrangianParticleTracking: LagrangianParticles, DroguedParticleDynamics, CountingSort, ComparisonSort,
                                   ParticleBoundaryConditions, ReflectingBoundary, AbsorbingBoundary

# BulkDrag for quadratic drag boundary conditions
include("BulkDragBoundaryConditions.jl")
using .BulkDragBoundaryConditions: BulkDrag, BulkDragFunction, BulkDragBoundaryCondition,
                                  XDirectionBulkDragFunction, YDirectionBulkDragFunction, ZDirectionBulkDragFunction,
                                  LinearFormulation, QuadraticFormulation

const OceananigansModels = Union{HydrostaticFreeSurfaceModel,
                                 NonhydrostaticModel,
                                 ShallowWaterModel}

# OceananigansModels have grids, so we can use grid-based implementations
Base.eltype(model::OceananigansModels) = eltype(model.grid)
Architectures.architecture(model::OceananigansModels) = model.grid.architecture

Fields.set!(model::OceananigansModels, new_clock::Clock) = set!(model.clock, new_clock)

"""
$(TYPEDSIGNATURES)

Return a `Tuple` containing properties of and `OceananigansModel` that could contain `FieldTimeSeries`.
"""
function possible_field_time_series(model::OceananigansModels)
    forcing = model.forcing
    model_fields = fields(model)
    # Note: we may need to include other objects in the tuple below,
    # such as model.closure_fields
    return tuple(model_fields, forcing)
end

# Update _all_ `FieldTimeSeries`es in an `OceananigansModel` to the correct time range.
# `extract_field_time_series` already returns a flat, type-stable tuple of every FieldTimeSeries;
# a series reachable through more than one path is updated more than once, which is a harmless no-op.
function update_model_field_time_series!(model::OceananigansModels, clock::Clock)
    # Page at the time kernels see: with a Float32 grid, `clock.time` is rounded when passed to kernels,
    # and near a record a rounded time can need a different pair of records than `clock.time` does.
    # `clock_convert` is the conversion `Adapt` uses, which the Reactant extension specializes for traced times.
    time = Time(clock_convert(kernel_time_type(clock), clock.time))

    possible_fts = possible_field_time_series(model)
    time_series_tuple = extract_field_time_series(possible_fts)

    for fts in time_series_tuple
        update_field_time_series!(fts, time)
    end

    return nothing
end

# Update every `FieldTimeSeries` to hold all times between `first_time` and `last_time`, e.g. the barotropic substeps
function update_model_field_time_series!(model::OceananigansModels, first_time::Time, last_time::Time)
    possible_fts = possible_field_time_series(model)
    time_series_tuple = extract_field_time_series(possible_fts)

    for fts in time_series_tuple
        update_field_time_series!(fts, first_time, last_time)
    end

    return nothing
end

zero_field!(field) = fill!(field, 0)
zero_field!(::ZeroField) = nothing # eg the vertical velocity of single column models

# Multi-stage time steppers have no tendencies from the previous time step
previous_tendencies(timestepper) = timestepper.G⁻
previous_tendencies(::MultiStageTimeStepper) = ()

function TimeSteppers.reset!(model::OceananigansModels)

    for field in fields(model)
        zero_field!(field)
    end

    for field in previous_tendencies(model.timestepper)
        zero_field!(field)
    end

    for field in model.timestepper.Gⁿ
        zero_field!(field)
    end

    reset!(model.closure_fields, model.closure)

    return nothing
end

# Check for NaNs in the first prognostic field (generalizes to prescribed velocities).
function Diagnostics.default_nan_checker(model::OceananigansModels)
    model_fields = prognostic_fields(model)

    if isempty(model_fields)
        return nothing
    end

    first_name = first(keys(model_fields))
    field_to_check_nans = NamedTuple{tuple(first_name)}(model_fields)
    nan_checker = NaNChecker(field_to_check_nans)
    return nan_checker
end

using Oceananigans.Models.HydrostaticFreeSurfaceModels: OnlyParticleTrackingModel

# Particle tracking models with prescribed velocities (and no tracers)
# have no prognostic fields and no chance to producing a NaN.
Diagnostics.default_nan_checker(::OnlyParticleTrackingModel) = nothing

# Extend output writer functionality to custom Oceananigans.Models

OutputWriters.default_included_properties(::NonhydrostaticModel) = [:coriolis, :buoyancy, :closure]
OutputWriters.default_included_properties(::HydrostaticFreeSurfaceModel) = [:coriolis, :buoyancy, :closure]
OutputWriters.default_included_properties(::ShallowWaterModel) = [:coriolis, :closure]

OutputWriters.checkpointer_address(::ShallowWaterModel) = "ShallowWaterModel"
OutputWriters.checkpointer_address(::NonhydrostaticModel) = "NonhydrostaticModel"
OutputWriters.checkpointer_address(::HydrostaticFreeSurfaceModel) = "HydrostaticFreeSurfaceModel"

OutputWriters.default_included_properties(::OceananigansModels) = Symbol[]

# Specialized output attributes for velocity and tracer fields
include("output_attributes.jl")

# Implementation of diagnostics applicable to both `NonhydrostaticModel` and `HydrostaticFreeSurfaceModel`
include("seawater_density.jl")
include("buoyancy_operation.jl")
include("boundary_condition_operation.jl")
include("forcing_operation.jl")
include("set_model.jl")

# Implementation of the diagnostic for computing the dissipation rate
include("VarianceDissipationComputations/VarianceDissipationComputations.jl")

using .VarianceDissipationComputations: VarianceDissipationComputations

end # module
