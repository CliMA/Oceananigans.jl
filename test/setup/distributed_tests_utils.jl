using Oceananigans
using Test
using JLD2
using MPI
using Oceananigans.DistributedComputations: reconstruct_global_field, reconstruct_global_grid
using Oceananigans.Units
using Oceananigans.TimeSteppers: first_time_step!
using Oceananigans.BoundaryConditions: fill_halo_regions!, UPivot, TPivot, FPivot

if !@isdefined(_DISTRIBUTED_TESTS_UTILS_LOADED)
const _DISTRIBUTED_TESTS_UTILS_LOADED = true

# Mask the singularity of the grid in a region of `radius` degrees around the singularities
function analytical_immersed_tripolar_grid(underlying_grid::TripolarGrid; radius = 5, active_cells_map = false) # degrees
    λp = underlying_grid.conformal_mapping.first_pole_longitude
    φp = underlying_grid.conformal_mapping.north_poles_latitude
    φm = underlying_grid.conformal_mapping.southernmost_latitude

    Lz = underlying_grid.Lz

    # We need a bottom height field that ``masks'' the singularities.
    # Note: For the test to pass we also need to mask the southernmost row near φm.
    # We use φ < φm + radius (not just φ < φm) to also immerse the southernmost row on
    # FaceFolded grids, for which φm sits at the cell face and j=1 centers
    # are slightly north of φm.
    # TODO: Investigate why masking near φm is necessary. Shouldn't the no-flux south
    # BC already make the south halo behave as if everything south was immersed?
    bottom_height(λ, φ) = ((abs(λ - λp) < radius)       & (abs(φp - φ) < radius)) |
                          ((abs(λ - λp - 180) < radius) & (abs(φp - φ) < radius)) |
                          ((abs(λ - λp - 360) < radius) & (abs(φp - φ) < radius)) | (φ < φm + radius) ? 0 : - Lz

    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom_height); active_cells_map)

    return grid
end

# Run the distributed grid simulation and save down reconstructed results
function run_distributed_tripolar_grid(arch, filename; fold_topology, pivot, active_cells_map = false)
    grid  = TripolarGrid(arch; size = (40, 40, 1), z = (-1000, 0), halo = (5, 5, 5), fold_topology, pivot)
    grid  = analytical_immersed_tripolar_grid(grid; active_cells_map)
    model = run_distributed_simulation(grid)

    η = reconstruct_global_field(model.free_surface.displacement)
    u = reconstruct_global_field(model.velocities.u)
    v = reconstruct_global_field(model.velocities.v)
    c = reconstruct_global_field(model.tracers.c)

    if MPI.Comm_rank(MPI.COMM_WORLD) == 0
        jldsave(filename; u = Array(interior(u, :, :, 1)),
                          v = Array(interior(v, :, :, 1)),
                          c = Array(interior(c, :, :, 1)),
                          η = Array(interior(η, :, :, 1)))
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()

    return nothing
end

# Run the distributed grid simulation and save down reconstructed results
function run_distributed_latitude_longitude_grid(arch, filename)
    distributed_grid = LatitudeLongitudeGrid(arch;
                                             size = (40, 40, 10),
                                             longitude = (0, 360),
                                             latitude = (-10, 10),
                                             z = (-1000, 0),
                                             halo = (5, 5, 5))

    model = run_distributed_simulation(distributed_grid)

    η = reconstruct_global_field(model.free_surface.displacement)
    u = reconstruct_global_field(model.velocities.u)
    v = reconstruct_global_field(model.velocities.v)
    c = reconstruct_global_field(model.tracers.c)

    jldsave(filename; u = Array(interior(u, :, :, 10)),
                      v = Array(interior(v, :, :, 10)),
                      c = Array(interior(c, :, :, 10)),
                      η = Array(interior(η, :, :, 1)))

    return model
end

# Just a random simulation on a tripolar grid
function run_distributed_simulation(grid)

    model = HydrostaticFreeSurfaceModel(grid;
                                        free_surface = SplitExplicitFreeSurface(grid; substeps = 20),
                                        tracers = :c,
                                        tracer_advection = WENO(),
                                        momentum_advection = WENOVectorInvariant(order=3),
                                        coriolis = HydrostaticSphericalCoriolis())

    # Setup the model with a gaussian sea surface height
    # near the physical north poles and one near the equator
    ηᵢ(λ, φ, z) = exp(- (φ - 90)^2 / 10^2) + exp(- φ^2 / 10^2)
    set!(model, c=ηᵢ, η=ηᵢ)

    Δt = 5minutes

    @info "Running first time step..."
    first_time_step!(model, Δt)
    @info "Running time step..."
    for N in 2:30
        time_step!(model, Δt)
    end

    return model
end

const conformal_conic_kwargs = (size = (24, 20, 2), center = (-100, 45), spacing = 1e5,
                                standard_parallels = (30, 60), z = (-1000, 0), halo = (4, 4, 4))

# A conformal conic grid with a seamount and a gaussian sea surface height next to it
function run_conformal_conic_simulation(underlying_grid)
    bottom_height(λ, φ) = -1000 + 600 * exp(-((λ + 100)^2 + (φ - 45)^2) / 2)
    grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(bottom_height))

    model = HydrostaticFreeSurfaceModel(grid;
                                        free_surface = SplitExplicitFreeSurface(grid; substeps = 20),
                                        tracers = :c,
                                        tracer_advection = WENO(),
                                        momentum_advection = WENOVectorInvariant(order=3),
                                        coriolis = HydrostaticSphericalCoriolis())

    ηᵢ(λ, φ, z) = exp(-((λ + 98)^2 + (φ - 46)^2) / 2)
    set!(model, c=ηᵢ, η=ηᵢ)

    Δt = 5minutes
    first_time_step!(model, Δt)
    for N in 2:20
        time_step!(model, Δt)
    end

    return model
end

function run_distributed_conformal_conic_grid(arch, filename)
    model = run_conformal_conic_simulation(ConformalConicGrid(arch; conformal_conic_kwargs...))

    u = reconstruct_global_field(model.velocities.u)
    v = reconstruct_global_field(model.velocities.v)
    c = reconstruct_global_field(model.tracers.c)
    η = reconstruct_global_field(model.free_surface.displacement)

    if MPI.Comm_rank(MPI.COMM_WORLD) == 0
        jldsave(filename; u = Array(interior(u, :, :, 1)),
                          v = Array(interior(v, :, :, 1)),
                          c = Array(interior(c, :, :, 1)),
                          η = Array(interior(η, :, :, 1)))
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()

    return nothing
end

end # if !@isdefined(_DISTRIBUTED_TESTS_UTILS_LOADED)
