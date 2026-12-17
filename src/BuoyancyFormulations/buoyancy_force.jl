using Oceananigans.Architectures: architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: XFaceField, YFaceField, ZFaceField
using Oceananigans.Grids: NegativeZDirection, validate_unit_vector
using Oceananigans.Utils: launch!

using KernelAbstractions: @kernel, @index
using Adapt: Adapt

struct BuoyancyForce{M, G, B, R}
    formulation :: M
    gravity_unit_vector :: G
    gradients :: B
    reference_pressure :: R
end

# `reference_pressure` is `nothing` except for the formulations and grids of `materialize_reference_pressure`
BuoyancyForce(formulation, gravity_unit_vector, gradients) = BuoyancyForce(formulation, gravity_unit_vector, gradients, nothing)

"""
    BuoyancyForce(grid, formulation::AbstractBuoyancyFormulation; gravity_unit_vector=NegativeZDirection(), materialize_gradients=false)

Construct a `buoyancy` given a buoyancy `formulation`. Optional keyword argument `gravity_unit_vector`
can be used to specify the direction of gravity (default `NegativeZDirection()`).
The buoyancy acceleration acts in the direction opposite to gravity.
If `materialize_gradients` is true (default is false), the buoyancy gradients will be precomputed and stored in fields for
performance reasons. For `materialize_gradients=true`, the `grid` argument must be provided.

Example
=======

```jldoctest
using Oceananigans

grid = RectilinearGrid(size=(1, 8, 8), extent=(1, 1, 1))

θ = 45 # degrees
g̃ = (0, -sind(θ), -cosd(θ))

buoyancy = BuoyancyForce(BuoyancyTracer(), gravity_unit_vector=g̃)

model = NonhydrostaticModel(grid; buoyancy, tracers=:b)

# output

NonhydrostaticModel{CPU, RectilinearGrid}(time = 0 seconds, iteration = 0)
├── grid: 1×8×8 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 1×3×3 halo
├── timestepper: RungeKutta3TimeStepper
├── advection scheme:
│   ├── momentum: Centered(order=2)
│   └── b: Centered(order=2)
├── tracers: b
├── closure: Nothing
├── buoyancy: BuoyancyTracer with ĝ = (0.0, -0.707107, -0.707107)
└── coriolis: Nothing
```
"""
Base.@constprop :aggressive function BuoyancyForce(grid, formulation::AbstractBuoyancyFormulation; gravity_unit_vector=NegativeZDirection(), materialize_gradients=false)
    gravity_unit_vector = validate_unit_vector(gravity_unit_vector)

    if materialize_gradients
        ∂xᵣ_b = XFaceField(grid)
        ∂yᵣ_b = YFaceField(grid)
        ∂z_b = ZFaceField(grid)

        gradients = (; ∂xᵣ_b, ∂yᵣ_b, ∂z_b)
    else
        gradients = nothing
    end

    return BuoyancyForce(formulation, gravity_unit_vector, gradients)
end

# Fallback for when no grid is available, we overwrite `materialize_gradients` to false
BuoyancyForce(formulation::AbstractBuoyancyFormulation; materialize_gradients=false, kwargs...) =
    BuoyancyForce(nothing, formulation; materialize_gradients=false, kwargs...)

Adapt.adapt_structure(to, bf::BuoyancyForce) =
    BuoyancyForce(Adapt.adapt(to, bf.formulation),
                  Adapt.adapt(to, bf.gravity_unit_vector),
                  Adapt.adapt(to, bf.gradients),
                  Adapt.adapt(to, bf.reference_pressure))

@inline ĝ_x(bf) = @inbounds - bf.gravity_unit_vector[1]
@inline ĝ_y(bf) = @inbounds - bf.gravity_unit_vector[2]
@inline ĝ_z(bf) = @inbounds - bf.gravity_unit_vector[3]

@inline ĝ_x(::BuoyancyForce{M, NegativeZDirection}) where M = 0
@inline ĝ_y(::BuoyancyForce{M, NegativeZDirection}) where M = 0
@inline ĝ_z(::BuoyancyForce{M, NegativeZDirection}) where M = 1

#####
##### For convenience
#####

@inline required_tracers(bf::BuoyancyForce) = required_tracers(bf.formulation)

@inline get_temperature_and_salinity(bf::BuoyancyForce, C) = get_temperature_and_salinity(bf.formulation, C)

@inline ∂xᵣ_b(i, j, k, grid, b::BuoyancyForce{<:Any, <:Any, Nothing}, C) = ∂xᵣ_b(i, j, k, grid, b.formulation, C)
@inline ∂yᵣ_b(i, j, k, grid, b::BuoyancyForce{<:Any, <:Any, Nothing}, C) = ∂yᵣ_b(i, j, k, grid, b.formulation, C)
@inline  ∂z_b(i, j, k, grid, b::BuoyancyForce{<:Any, <:Any, Nothing}, C) =  ∂z_b(i, j, k, grid, b.formulation, C)

@inline  ∂x_b(i, j, k, grid, b::BuoyancyForce, C) = ∂x_b(i, j, k, grid, b.formulation, C)
@inline  ∂y_b(i, j, k, grid, b::BuoyancyForce, C) = ∂y_b(i, j, k, grid, b.formulation, C)

@inline top_buoyancy_flux(i, j, grid, b::BuoyancyForce, args...) = top_buoyancy_flux(i, j, grid, b.formulation, args...)

materialize_buoyancy(bf, grid; kw...) = bf
materialize_buoyancy(formulation::AbstractBuoyancyFormulation, grid; kw...) =
    materialize_buoyancy(BuoyancyForce(grid, formulation; kw...), grid)

function materialize_buoyancy(bf::BuoyancyForce, grid; kw...)
    formulation = materialize_formulation(bf.formulation, grid)
    reference_pressure = materialize_reference_pressure(formulation, bf.gravity_unit_vector, grid)
    return BuoyancyForce(formulation, bf.gravity_unit_vector, bf.gradients, reference_pressure)
end

# Extended by formulations that must be checked against the grid or moved to its architecture
materialize_formulation(formulation, grid) = formulation

with_tracer_residuals(bf::BuoyancyForce, residuals) =
    BuoyancyForce(with_tracer_residuals(bf.formulation, residuals), bf.gravity_unit_vector, bf.gradients, bf.reference_pressure)

# Extended by formulations whose buoyancy perturbation omits a pressure that must be restored on `grid`
materialize_reference_pressure(formulation, gravity_unit_vector, grid) = nothing

# Fallback
compute_buoyancy_gradients!(::BuoyancyForce{<:Any, <:Any, <:Nothing}, grid, tracers; kw...) = nothing
compute_buoyancy_gradients!(::Nothing, grid, tracers; kw...) = nothing

Base.summary(bf::BuoyancyForce) = string(summary(bf.formulation),
                                         " with ĝ = ",
                                         summarize_vector(bf.gravity_unit_vector))

summarize_vector(n) = string("(", prettysummary(n[1]), ", ",
                                  prettysummary(n[2]), ", ",
                                  prettysummary(n[3]), ")")

summarize_vector(::NegativeZDirection) = "NegativeZDirection()"

function Base.show(io::IO, bf::BuoyancyForce)
    print(io, "BuoyancyForce:", '\n',
              "├── formulation: ", prettysummary(bf.formulation), '\n',
              "└── gravity_unit_vector: ", summarize_vector(bf.gravity_unit_vector))
end

#####
##### Some performance optimizations for models that compute gradients over and over...
#####

@inline ∂xᵣ_b(i, j, k, grid, b::BuoyancyForce, C) = @inbounds b.gradients.∂xᵣ_b[i, j, k]
@inline ∂yᵣ_b(i, j, k, grid, b::BuoyancyForce, C) = @inbounds b.gradients.∂yᵣ_b[i, j, k]
@inline  ∂z_b(i, j, k, grid, b::BuoyancyForce, C) = @inbounds b.gradients.∂z_b[i, j, k]

function compute_buoyancy_gradients!(buoyancy, grid, tracers; parameters=:xyz)
    gradients = buoyancy.gradients
    formulation = buoyancy.formulation
    launch!(architecture(grid), grid, parameters, _compute_buoyancy_gradients!, gradients, grid, formulation, tracers)
    fill_halo_regions!(gradients, only_local_halos=true)

    return nothing
end

@kernel function _compute_buoyancy_gradients!(g, grid, b, C)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        g.∂xᵣ_b[i, j, k] = ∂xᵣ_b(i, j, k, grid, b, C)
        g.∂yᵣ_b[i, j, k] = ∂yᵣ_b(i, j, k, grid, b, C)
         g.∂z_b[i, j, k] =  ∂z_b(i, j, k, grid, b, C)
    end
end
