module BoundaryConditions

export
    Flux, Gradient, Value, NormalFlow, BalancedTransport,
    BoundaryCondition, getbc,
    PeriodicBoundaryCondition, NormalFlowBoundaryCondition, NoFluxBoundaryCondition, MultiRegionCommunicationBoundaryCondition,
    FluxBoundaryCondition, ValueBoundaryCondition, GradientBoundaryCondition, DistributedCommunicationBoundaryCondition,
    IMEXFluxBoundaryCondition,
    implicit_flux_coefficient, explicit_flux,
    needs_implicit_solver, validate_implicit_explicit_flux_locations, total_boundary_flux,
    PerturbationAdvection, has_target_transport, get_target_transport, NetInflow,
    GravityWaveRadiation, NormalRadiation, ObliqueRadiation, TracerReservoir, TurbulenceRecycling, SurfaceWaveRadiation, GravityWaveRadiationBoundaryCondition, SurfaceWaveRadiationBoundaryCondition,
    TidalHarmonics, tidal_boundary_conditions, tidal_atlas_constants,
    validate_boundary_condition_topology, validate_boundary_condition_architecture,
    FieldBoundaryConditions,
    compute_x_bcs!, compute_y_bcs!, compute_z_bcs!,
    fill_halo_regions!,
    WestAndEast, SouthAndNorth, BottomAndTop,
    West, East, South, North, Bottom, Top,
    PeriodicFillHalo,
    DistributedFillHalo

using Adapt: Adapt, adapt
using KernelAbstractions: @index, @kernel

using Oceananigans: Oceananigans, defaults
using Oceananigans.Architectures: Architectures, CPU, GPU, architecture, on_architecture
using Oceananigans.Grids: Grids, AbstractGrid, Center, CenterFolded, CenterFoldConnected, Closed, Connected, Face, FaceFolded,
                          FaceFoldConnected, Flat, LatitudeLongitudeGrid, Open, TwoSided,
                          connected_range, open_boundary_range, halo_size, left_domain_halo, node, Pole, right_domain_halo, λnode, φnode, λnodes, φnodes, topology
using Oceananigans.Operators: Ax, Ay, Az, V⁻¹, ℑxᶠᵃᵃ, ℑyᵃᶠᵃ
using Oceananigans.Utils: ExplicitTimeDiscretization, IMEXTimeDiscretization, StaticStridesOffsetArray, launch!, named_tuple, SIGNATURES, TYPEDSIGNATURES

# All possible fill_halo! kernels
struct WestAndEast end
struct SouthAndNorth end
struct BottomAndTop end
struct West end
struct East end
struct South end
struct North end
struct Bottom end
struct Top end
struct ImmersedFacet end

include("boundary_condition_classifications.jl")
include("boundary_condition.jl")
include("discrete_boundary_function.jl")
include("continuous_boundary_function.jl")
include("implicit_explicit_flux_boundary_condition.jl")
include("boundary_condition_ordering.jl")
include("field_boundary_conditions.jl")
include("show_boundary_conditions.jl")

include("fill_halo_regions.jl")
include("fill_halo_regions_value_gradient.jl")
include("fill_halo_regions_normal_flow.jl")
include("fill_halo_regions_periodic.jl")
include("fill_halo_regions_flux.jl")
include("fill_halo_regions_upivotzipper.jl")
include("fill_halo_regions_fpivotzipper.jl")
include("fill_halo_kernels.jl")
include("tupled_fill_halo_regions.jl")

include("compute_flux_bcs.jl")

include("update_boundary_conditions.jl")
include("polar_boundary_condition.jl")

include("open_boundary_schemes/open_boundary_utils.jl")
include("open_boundary_schemes/perturbation_advection.jl")
include("open_boundary_schemes/gravity_wave_schemes.jl")
include("open_boundary_schemes/oblique_radiation.jl")
include("open_boundary_schemes/normal_radiation.jl")
include("open_boundary_schemes/tracer_reservoir.jl")
include("open_boundary_schemes/turbulence_recycling.jl")
include("open_boundary_schemes/tidal_forcing.jl")

end # module
