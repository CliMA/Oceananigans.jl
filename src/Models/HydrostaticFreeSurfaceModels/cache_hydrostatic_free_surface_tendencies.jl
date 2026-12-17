using KernelAbstractions: @index, @kernel

using Oceananigans: prognostic_fields
using Oceananigans.Grids: AbstractGrid
using Oceananigans.Utils: launch!

#####
##### Storing previous tendencies for the AB2 update
#####

""" Store source terms for `η`. """
@kernel function _cache_free_surface_tendency!(Gη⁻, grid, Gη⁰)
    i, j = @index(Global, NTuple)
    @inbounds Gη⁻[i, j, grid.Nz+1] = Gη⁰[i, j, grid.Nz+1]
end

cache_free_surface_tendency!(free_surface, model) = nothing

"""
$(TYPEDSIGNATURES)

Store the current free surface tendency `Gⁿ.η` into `G⁻.η` for AB2 time stepping.
Only applicable to `ExplicitFreeSurface` where `η` is a prognostic variable
advanced with the AB2 scheme.
"""
function cache_free_surface_tendency!(::ExplicitFreeSurface, model)
    launch!(model.architecture, model.grid, :xy,
            _cache_free_surface_tendency!,
            model.timestepper.G⁻.η,
            model.grid,
            model.timestepper.Gⁿ.η)
end

@kernel function _cache_field_tendencies!(G⁻, G⁰)
    i, j, k = @index(Global, NTuple)
    @inbounds G⁻[i, j, k] = G⁰[i, j, k]
end

"""
$(TYPEDSIGNATURES)

Store the current tendencies `Gⁿ` into `G⁻` for all prognostic fields.

This function is called after advancing the model state but before computing new tendencies,
preserving the tendencies needed for the AB2 time-stepping scheme.

If CATKE or TD closures are active, their prognostic tracers (`e`, `ϵ`) are skipped.
For `ExplicitFreeSurface`, the free surface tendency is also cached.
"""
function TimeSteppers.cache_previous_tendencies!(model::HydrostaticFreeSurfaceModel)
    cache_prognostic_field_tendencies!(model, Val(keys(prognostic_fields(model))))
    cache_free_surface_tendency!(model.free_surface, model)
    return nothing
end

@inline cache_prognostic_field_tendencies!(model, ::Val{()}) = nothing

@inline function cache_prognostic_field_tendencies!(model, ::Val{names}) where names
    cache_prognostic_field_tendency!(model, Val(first(names)))
    cache_prognostic_field_tendencies!(model, Val(Base.tail(names)))
    return nothing
end

@inline function cache_prognostic_field_tendency!(model, ::Val{field_name}) where field_name
    closure = model.closure
    skip = field_name == :η ||
           (hasclosure(closure, FlavorOfCATKE) && field_name == :e) ||
           (hasclosure(closure, FlavorOfTD) && (field_name == :ϵ || field_name == :e))
    skip && return nothing
    launch!(model.architecture, model.grid, :xyz,
            _cache_field_tendencies!,
            model.timestepper.G⁻[field_name],
            model.timestepper.Gⁿ[field_name])
    return nothing
end

#####
##### Storing previous fields for the RK3 update
#####

"""
$(TYPEDSIGNATURES)

Cache the current prognostic fields at the beginning of a split Runge-Kutta time step.

The cached fields are stored in `model.timestepper.Ψ⁻` and serve as the base state `U⁰`
for all substeps within a single time step. Each substep computes `U = U⁰ + Δτ * G`.

On a mutable vertical coordinate (z-star), the stretching perturbation `ε` of the grid
is cached along with them, and so are the residuals of `Compensated` rounding.
"""
function TimeSteppers.cache_current_fields!(model::HydrostaticFreeSurfaceModel)
    cache_current_fields!(model, Val(keys(prognostic_fields(model))))
    cache_stretching_perturbation!(model.grid)
    cache_residuals!(model.timestepper)
    return nothing
end

cache_residuals!(timestepper) = nothing
cache_residuals!(timestepper::SplitRungeKuttaTimeStepper) = copy_residuals!(timestepper.residuals⁻, timestepper.residuals)

copy_residuals!(::Nothing, residuals) = nothing
copy_residuals!(to, from) = foreach((a, b) -> parent(a) .= parent(b), to, from)

cache_stretching_perturbation!(grid) = nothing
cache_stretching_perturbation!(grid::MutableGridOfSomeKind) = parent(grid.z.εᶜᶜ⁰) .= parent(grid.z.εᶜᶜⁿ)

@inline TimeSteppers.cache_current_fields!(model, ::Val{()}) = nothing

@inline function TimeSteppers.cache_current_fields!(model, ::Val{names}) where names
    cache_current_field!(model, Val(first(names)))
    cache_current_fields!(model, Val(Base.tail(names)))
    return nothing
end

@inline function cache_current_field!(model, ::Val{name}) where name
    Ψ⁻ = model.timestepper.Ψ⁻[name]
    Ψⁿ = prognostic_fields(model)[name]
    parent(Ψ⁻) .= parent(Ψⁿ)
    return nothing
end
