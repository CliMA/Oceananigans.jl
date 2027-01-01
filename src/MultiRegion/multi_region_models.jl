using Oceananigans.Advection: Advection, WENO, VectorInvariant, adapt_advection_order, cell_advection_timescale, materialize_advection,
                              BoundsPreservation, FluxLimiter, OnlySelfUpwinding, CrossAndSelfUpwinding
using Oceananigans.BuoyancyFormulations: BuoyancyFormulations, BuoyancyForce, NegativeZDirection, AbstractBuoyancyFormulation, validate_unit_vector
using Oceananigans.Fields: XFaceField, YFaceField
using Oceananigans.Forcings: MultipleForcings, DiscreteForcing
using Oceananigans.ImmersedBoundaries: GridFittedVerticalBoundaries, PartialCellVerticalBoundaries, GridFittedBoundary
using Oceananigans.Models: Models, ExplicitFreeSurface, HydrostaticFreeSurfaceModel, ImplicitFreeSurface, PrescribedVelocityFields
using Oceananigans.Models.HydrostaticFreeSurfaceModels: HydrostaticFreeSurfaceModels
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: SplitExplicitFreeSurfaces,
                                                                                  FillHaloSplitExplicit
using Oceananigans.Operators: rotation_angle
using Oceananigans.Solvers: ConjugateGradientSolver
using Oceananigans.TimeSteppers: TimeSteppers, QuasiAdamsBashforth2TimeStepper, SplitRungeKuttaTimeStepper, SSPRungeKutta3TimeStepper
using Oceananigans.TurbulenceClosures: TurbulenceClosures, VerticallyImplicitTimeDiscretization, implicit_diffusion_solver,
                                       add_closure_specific_boundary_conditions, closure_required_tracers, step_closure_prognostics!,
                                       ScalarDiffusivity, DiscreteDiffusionFunction
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: FlavorOfCATKE, FlavorOfTD,
                                                                     CATKEVerticalDiffusivity, TKEDissipationVerticalDiffusivity,
                                                                     CATKEClosureFields, TKEDissipationClosureFields

const MultiRegionModel = HydrostaticFreeSurfaceModel{<:Any, <:Any, <:AbstractArchitecture, <:Any, <:MultiRegionGrids}

# Grids whose panels fill their halos with the horizontal velocity components as pairs
const CubedSphereOrYinYangGrid = Union{ConformalCubedSphereGridOfSomeKind, YinYangGridOfSomeKind}

function Advection.adapt_advection_order(advection::MultiRegionObject, grid::MultiRegionGrids)
    @apply_regionally new_advection = adapt_advection_order(advection, grid)
    return new_advection
end

function Advection.materialize_advection(advection::MultiRegionObject, grid::MultiRegionGrids)
    @apply_regionally new_advection = materialize_advection(advection, grid)
    return new_advection
end

@regional HydrostaticFreeSurfaceModel, ImplicitFreeSurface, ExplicitFreeSurface, QuasiAdamsBashforth2TimeStepper,
          SplitRungeKuttaTimeStepper, SSPRungeKutta3TimeStepper, PrescribedVelocityFields, ConjugateGradientSolver,
          CrossAndSelfUpwinding, OnlySelfUpwinding, GridFittedBoundary, GridFittedVerticalBoundaries,
          PartialCellVerticalBoundaries, BoundsPreservation, FluxLimiter,
          TKEDissipationVerticalDiffusivity{TD}, DiscreteDiffusionFunction{LX, LY, LZ},
          CATKEClosureFields, TKEDissipationClosureFields,
          SplitExplicitFreeSurface{E}, MultipleForcings, DiscreteForcing

@inline Utils.getregion(c::CATKEVerticalDiffusivity, r) =
    TurbulenceClosures.with_penetrative_radiation(c, _getregion(c.penetrative_radiation, r))

@inline Utils._getregion(c::CATKEVerticalDiffusivity, r) =
    TurbulenceClosures.with_penetrative_radiation(c, getregion(c.penetrative_radiation, r))

@inline Utils.getregion(c::ScalarDiffusivity{TD, F, N, V, K, O}, r) where {TD, F, N, V, K, O} =
    ScalarDiffusivity{TD, F, N}(_getregion(c.ν, r), _getregion(c.κ, r), Val(O))

@inline Utils._getregion(c::ScalarDiffusivity{TD, F, N, V, K, O}, r) where {TD, F, N, V, K, O} =
    ScalarDiffusivity{TD, F, N}(getregion(c.ν, r), getregion(c.κ, r), Val(O))

@inline Utils.isregional(fs::SplitExplicitFreeSurface) = isregional(fs.displacement)
@inline Utils.regions(fs::SplitExplicitFreeSurface)    = regions(fs.displacement)

# TODO: For the moment, buoyancy gradients cannot be precomputed in MultiRegionModels
function BuoyancyFormulations.BuoyancyForce(grid::MultiRegionGrids, formulation::AbstractBuoyancyFormulation;
                                            gravity_unit_vector=NegativeZDirection(),
                                            materialize_gradients=false)

    gravity_unit_vector = validate_unit_vector(gravity_unit_vector)
    return BuoyancyForce(formulation, gravity_unit_vector, nothing)
end

@inline Utils.isregional(pv::PrescribedVelocityFields) = isregional(pv.u) | isregional(pv.v) | isregional(pv.w)
@inline Utils.regions(pv::PrescribedVelocityFields)    = regions(pv[findfirst(isregional, (pv.u, pv.v, pv.w))])

HydrostaticFreeSurfaceModels.validate_tracer_advection(tracer_advection::MultiRegionObject, grid::MultiRegionGrids) = tracer_advection, NamedTuple()

# reconcile_state! for a multi-region model.
# A cubed-sphere grid needs to fill u and v velocity halos together.
function TimeSteppers.reconcile_state!(model::MultiRegionModel)
    @apply_regionally HydrostaticFreeSurfaceModels.mask_immersed_horizontal_velocities!(model.velocities)

    u = model.velocities.u
    v = model.velocities.v

    fill_halo_regions!((u, v), model.clock, Oceananigans.fields(model))
    fields = Oceananigans.prognostic_fields(model)

    for key in keys(fields)
        !(key ∈ (:u, :v, :U, :V)) && fill_halo_regions!(fields[key], model.clock, Oceananigans.fields(model))
    end

    Models.HydrostaticFreeSurfaceModels.reconcile_free_surface!(model.free_surface, model.grid, model.clock, model.velocities)
    @apply_regionally Models.HydrostaticFreeSurfaceModels.reconcile_vertical_coordinate!(model.vertical_coordinate, model, model.grid)
    return nothing
end

@inline Utils.isregional(mrm::MultiRegionModel) = true
@inline Utils.regions(mrm::MultiRegionModel) = regions(mrm.grid)

Oceananigans.TimeSteppers.cache_previous_tendencies!(model::MultiRegionModel) =
    @apply_regionally Oceananigans.TimeSteppers.cache_previous_tendencies!(model)

Oceananigans.TimeSteppers.cache_current_fields!(model::MultiRegionModel) =
    @apply_regionally Oceananigans.TimeSteppers.cache_current_fields!(model)

TurbulenceClosures.implicit_diffusion_solver(time_discretization::VerticallyImplicitTimeDiscretization, mrg::MultiRegionGrids) =
    construct_regionally(implicit_diffusion_solver, time_discretization, mrg)

# TKE-based closures build the boundary conditions of their tracers from those of each region
for Closure in (FlavorOfCATKE, FlavorOfTD)
    @eval begin
        function TurbulenceClosures.add_closure_specific_boundary_conditions(closure::$Closure, bcs, mrg::MultiRegionGrids, tracer_names, buoyancy)
            regional_bcs = construct_regionally(add_closure_specific_boundary_conditions, closure, bcs, mrg, tracer_names, buoyancy)
            names = closure_required_tracers(closure)
            closure_bcs = map(name -> MultiRegionObject(map(b -> b[name], regional_bcs.regional_objects)), names)
            return merge(bcs, NamedTuple{names}(closure_bcs))
        end

        TurbulenceClosures.step_closure_prognostics!(closure_fields, closure::$Closure, model::MultiRegionModel, Δt) =
            @apply_regionally step_closure_prognostics!(closure_fields, closure, model, Δt)
    end
end

Advection.WENO(mrg::MultiRegionGrid, args...; kwargs...) = construct_regionally(WENO, mrg, args...; kwargs...)

@inline Utils.getregion(t::VectorInvariant{N, FT, TD}, r) where {N, FT, TD} =
    VectorInvariant{N, FT, TD}(_getregion(t.vorticity_scheme, r),
                               _getregion(t.vorticity_stencil, r),
                               _getregion(t.vertical_advection_scheme, r),
                               _getregion(t.kinetic_energy_gradient_scheme, r),
                               _getregion(t.divergence_scheme, r),
                               _getregion(t.upwinding, r),
                               _getregion(t.reconstruction_geometry, r))

@inline Utils._getregion(t::VectorInvariant{N, FT, TD}, r) where {N, FT, TD} =
    VectorInvariant{N, FT, TD}(getregion(t.vorticity_scheme, r),
                               getregion(t.vorticity_stencil, r),
                               getregion(t.vertical_advection_scheme, r),
                               getregion(t.kinetic_energy_gradient_scheme, r),
                               getregion(t.divergence_scheme, r),
                               getregion(t.upwinding, r),
                               getregion(t.reconstruction_geometry, r))

# The bounds-preserving limiter of a WENO scheme on a multi-region grid is a multi-region field
@inline Utils.getregion(weno::WENO{N, FT, WCT}, r) where {N, FT, WCT} =
    WENO{N, FT, WCT}(_getregion(weno.bounds, r), weno.boundary_extrapolation,
                     _getregion(weno.advecting_velocity_scheme, r), weno.time_discretization)

@inline Utils._getregion(weno::WENO{N, FT, WCT}, r) where {N, FT, WCT} =
    WENO{N, FT, WCT}(getregion(weno.bounds, r), weno.boundary_extrapolation,
                     getregion(weno.advecting_velocity_scheme, r), weno.time_discretization)

function Advection.cell_advection_timescale(grid::MultiRegionGrids, velocities)
    Δt = construct_regionally(cell_advection_timescale, grid, velocities)
    return minimum(Δt.regional_objects)
end

function SplitExplicitFreeSurfaces.has_normal_flow(bcs::MultiRegionObject)
    @apply_regionally open_boundaries = SplitExplicitFreeSurfaces.has_normal_flow(bcs)
    return any(open_boundaries.regional_objects)
end

#####
##### Velocities set from geographic components on cubed-sphere and Yin-Yang grids
#####

HydrostaticFreeSurfaceModels.intrinsic_coordinate_grid(::CubedSphereOrYinYangGrid) = true

HydrostaticFreeSurfaceModels.set_from_extrinsic_velocities!(velocities, grid::CubedSphereOrYinYangGrid, u, v) =
    set_geographic_velocities!(volume_flux_operator(grid), velocities, u, v)

# Both geographic components are set at the nodes of u and of v, then rotated into each panel's basis
function set_geographic_velocities!(::Nothing, velocities, u, v)
    grid = velocities.u.grid
    vₑᶠᶜ = XFaceField(grid)
    uₑᶜᶠ = YFaceField(grid)
    set!(velocities.u, u)
    set!(vₑᶠᶜ, v)
    set!(uₑᶜᶠ, u)
    set!(velocities.v, v)
    @apply_regionally launch!(architecture(grid), grid, :xyz, _rotate_extrinsic_velocities!, velocities.u, velocities.v, vₑᶠᶜ, uₑᶜᶠ, grid)
    return nothing
end

# On entry `u` holds uₑ at (Face, Center) and `v` holds vₑ at (Center, Face)
@kernel function _rotate_extrinsic_velocities!(u, v, vₑᶠᶜ, uₑᶜᶠ, grid)
    i, j, k = @index(Global, NTuple)
    θᶠᶜ = rotation_angle(i, j, grid, Face(), Center())
    θᶜᶠ = rotation_angle(i, j, grid, Center(), Face())
    @inbounds u[i, j, k] = u[i, j, k] * cos(θᶠᶜ) - vₑᶠᶜ[i, j, k] * sin(θᶠᶜ)
    @inbounds v[i, j, k] = uₑᶜᶠ[i, j, k] * sin(θᶜᶠ) + v[i, j, k] * cos(θᶜᶠ)
end

#####
##### Split-explicit free surface on panelled grids
#####

HydrostaticFreeSurfaceModels.default_free_surface(grid::YinYangGridOfSomeKind; gravitational_acceleration=Oceananigans.defaults.gravitational_acceleration) =
    SplitExplicitFreeSurface(; substeps=50, extend_halos=false, gravitational_acceleration)

SplitExplicitFreeSurfaces.maybe_extend_halos(TX, TY, grid::YinYangGridOfSomeKind, ::FixedSubstepNumber; stages = 1) =
    throw(ArgumentError("The SplitExplicitFreeSurface on a YinYangGrid needs extend_halos = false."))

# On panelled grids the halos are filled through the region connectivity, on whole fields rather than on
# per-region argument tuples.
SplitExplicitFreeSurfaces.barotropic_halo_arguments(::FillHaloSplitExplicit, arch, grid::CubedSphereOrYinYangGrid,
                                                    reference_fields, ::Tuple{}) = ()

SplitExplicitFreeSurfaces.barotropic_halo_arguments(::FillHaloSplitExplicit, arch, grid::CubedSphereOrYinYangGrid,
                                                    reference_fields, fields_to_fill::Tuple) = ((fields_to_fill, reference_fields),)

# The barotropic face integral behind `target_transport` is region-local, so targets are refused here.
function HydrostaticFreeSurfaceModels.validate_free_surface_boundary_conditions(::SplitExplicitFreeSurfaces.SplitExplicitFreeSurface, boundary_conditions, ::MultiRegionGrids)
    U_bcs, V_bcs = get(boundary_conditions, :U, nothing), get(boundary_conditions, :V, nothing)
    if SplitExplicitFreeSurfaces.has_targeted_barotropic_sides(U_bcs, V_bcs)
        throw(ArgumentError("`target_transport` on `GravityWaveRadiation` boundary conditions is not supported on multi-region grids."))
    end
    return nothing
end
