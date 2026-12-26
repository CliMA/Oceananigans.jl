using Oceananigans.Architectures: architecture, child_architecture
using Oceananigans.Grids: AbstractGrid, reciprocal_metric,
                          validate_lat_lon_grid_args, generate_coordinate, with_precomputed_metrics, validate_rectilinear_grid_args,
                          default_indices, validate_indices, instantiate, halo_size, topology

Oceananigans.Architectures.child_architecture(grid::ShardedGrid) = child_architecture(architecture(grid))

# Coordinates do not need partitioning on a `Distributed{<:ReactantState}` (sharded) architecture
Oceananigans.DistributedComputations.partition_coordinate(c::Tuple,          n, ::ShardedDistributed, dim) = c
Oceananigans.DistributedComputations.partition_coordinate(c::AbstractVector, n, ::ShardedDistributed, dim) = c

# Same thing for assembling the coordinate, it is already represented as a global array
Oceananigans.DistributedComputations.assemble_coordinate(c::Tuple,          n, ::ShardedDistributed, dim) = c
Oceananigans.DistributedComputations.assemble_coordinate(c::AbstractVector, n, ::ShardedDistributed, dim) = c

# Boundary conditions should not need to change
Oceananigans.DistributedComputations.inject_halo_communication_boundary_conditions(field_bcs, loc, rank, ::Reactant.Sharding.Mesh, topology) = field_bcs

# Local sizes are equal to global sizes for a sharded architecture
Oceananigans.DistributedComputations.concatenate_local_sizes(local_size, ::ShardedDistributed) = local_size

# We assume everything is already synchronized for a sharded architecture
Oceananigans.DistributedComputations.barrier(::ShardedDistributed) = nothing

# Reductions are handled by the Sharding framework
Oceananigans.DistributedComputations.all_reduce(op,  val, ::ShardedDistributed) = val
Oceananigans.DistributedComputations.all_reduce!(op, val, ::ShardedDistributed) = val

# No need for partitioning and assembling of arrays supposedly
partition(A::AbstractArray, ::ShardedDistributed, local_size) = A
construct_global_array(A::AbstractArray, ::ShardedDistributed, local_size) = A

Oceananigans.DistributedComputations.reconstruct_global_topology(topo, R, r, r1, r2, ::ShardedDistributed) = topo

sharded_z_direction(::Nothing) = nothing

maybe_shard(::Nothing, sharding) = nothing
maybe_shard(a, sharding) = if parent(a) isa StepRangeLen
    a
else
    Reactant.to_rarray(a; sharding)
end

# A function to shard the z-direction (needs to be replicated around)
function sharded_z_direction(z::StaticVerticalDiscretization; sharding = Sharding.NoSharding())
    cᵃᵃᶠ = maybe_shard(z.cᵃᵃᶠ, sharding)
    cᵃᵃᶜ = maybe_shard(z.cᵃᵃᶜ, sharding)

    Δᵃᵃᶠ = Reactant.to_rarray(z.Δᵃᵃᶠ; sharding)
    Δᵃᵃᶜ = Reactant.to_rarray(z.Δᵃᵃᶜ; sharding)

    Δ⁻¹ᵃᵃᶠ = Reactant.to_rarray(z.Δ⁻¹ᵃᵃᶠ; sharding)
    Δ⁻¹ᵃᵃᶜ = Reactant.to_rarray(z.Δ⁻¹ᵃᵃᶜ; sharding)

    return StaticVerticalDiscretization(cᵃᵃᶠ, cᵃᵃᶜ, Δᵃᵃᶠ, Δᵃᵃᶜ, Δ⁻¹ᵃᵃᶠ, Δ⁻¹ᵃᵃᶜ)
end

# The reference coordinate is replicated like a static one. The free surface and the scalings
# vary in the horizontal, and are sharded in x and y like the fields.
function sharded_z_direction(z::MutableVerticalDiscretization; sharding)
    r = sharded_z_direction(StaticVerticalDiscretization(z.cᵃᵃᶠ, z.cᵃᵃᶜ, z.Δᵃᵃᶠ, z.Δᵃᵃᶜ, z.Δ⁻¹ᵃᵃᶠ, z.Δ⁻¹ᵃᵃᶜ); sharding)

    xysharding = Sharding.DimsSharding(sharding.mesh, (1, 2), (:x, :y))
    shard(a) = Reactant.to_rarray(a; sharding = xysharding)

    return MutableVerticalDiscretization(r.cᵃᵃᶠ, r.cᵃᵃᶜ, r.Δᵃᵃᶠ, r.Δᵃᵃᶜ, r.Δ⁻¹ᵃᵃᶠ, r.Δ⁻¹ᵃᵃᶜ,
                                         shard(z.ηⁿ),
                                         shard(z.σᶜᶜⁿ), shard(z.σᶠᶜⁿ), shard(z.σᶜᶠⁿ), shard(z.σᶠᶠⁿ),
                                         shard(z.σ⁻¹ᶜᶜⁿ), shard(z.σ⁻¹ᶠᶜⁿ), shard(z.σ⁻¹ᶜᶠⁿ), shard(z.σ⁻¹ᶠᶠⁿ),
                                         shard(z.σᶜᶜ⁻), shard(z.∂t_σ))
end

# XLA's SpmdPartitioner sizes each sharded dimension independently to `cld(D, R)` per rank.
# When `R > extra` and `cld(N, R) != cld(N + extra, R)` (including every `N % R == 0`),
# interior tensors of length `N` and haloed tensors of length `N + extra` get different
# per-rank strides (`S` vs. `S + 1`), drifting shard ownership by up to `R - 1` elements
# across ranks and triggering wide cross-shard `collective-permute` traffic / HBM OOM at scale.
function aligned_sharded_axis_size(N::Integer, H::Integer, extra::Integer, R::Integer; require_even::Bool = false)
    R > extra || return nothing
    require_even && iseven(R) && isodd(extra) && R == extra + 1 && return nothing

    N_min = max(H, 1)
    S = max(cld(N, R), cld(N_min + extra, R))
    N_aligned = R * S - extra

    if require_even && isodd(N_aligned)
        if N_aligned - 1 >= N_min && cld(N_aligned - 1, R) == S
            N_aligned -= 1
        else
            N_aligned = R * (S + 1) - extra - Int(iseven(R))
        end
    end

    return N_aligned
end

function warn_straddling_sharded_size(arch::ShardedDistributed,
                                      N::Integer, H::Integer, extra::Integer,
                                      axis::Int, axis_name::AbstractString;
                                      require_even::Bool = false)
    arch.local_rank > 0 && return nothing
    parse(Bool, get(ENV, "OCEANANIGANS_WARN_SHARD_STRIDE_DRIFT", "true")) || return nothing

    R = arch.ranks[axis]
    (extra <= 0 || R <= extra) && return nothing

    S_int = cld(N, R)
    S_halo = cld(N + extra, R)
    S_int == S_halo && return nothing

    N_aligned = aligned_sharded_axis_size(N, H, extra, R; require_even)
    isnothing(N_aligned) && return nothing

    S_aligned = cld(N_aligned + extra, R)
    even_note = if (N_aligned + extra) % R == 0
        " (and length $(N_aligned + extra) = $R * $S_aligned is evenly divisible by $R)"
    else
        ""
    end

    @warn "Sharded $axis_name-axis size N=$N with halo H=$H (max haloed size $(N + extra)) " *
          "straddles XLA SPMD's shard-stride boundary across R=$R ranks: " *
          "cld($N, $R) = $S_int vs. cld($(N + extra), $R) = $S_halo " *
          "(up to $(R - 1) elements of cross-shard drift, which can cause large " *
          "collective-permute traffic and HBM OOM at scale). " *
          "Consider N=$N_aligned so both interior and haloed arrays share shard stride " *
          "$S_aligned$even_note. Set OCEANANIGANS_WARN_SHARD_STRIDE_DRIFT=false to disable this warning."
    return nothing
end

function warn_straddling_sharded_size(arch::ShardedDistributed, grid::LatitudeLongitudeGrid)
    TX, TY, _ = topology(grid)
    Nλ, Nφ, _ = size(grid)
    Hλ, Hφ, _ = halo_size(grid)
    extra_x = (TX === Flat || parent(grid.λᶜᵃᵃ) isa StepRangeLen) ? 2Hλ : max(2Hλ, length(grid.Δλᶠᵃᵃ) - Nλ, length(grid.λᶠᵃᵃ) - Nλ)
    extra_y = (TY === Flat || parent(grid.φᵃᶜᵃ) isa StepRangeLen) ? 2Hφ : max(2Hφ, length(grid.Δφᵃᶠᵃ) - Nφ, length(grid.φᵃᶠᵃ) - Nφ)
    warn_straddling_sharded_size(arch, Nλ, Hλ, extra_x, 1, "x")
    warn_straddling_sharded_size(arch, Nφ, Hφ, extra_y, 2, "y")
    return nothing
end

function warn_straddling_sharded_size(arch::ShardedDistributed, grid::OrthogonalSphericalShellGrid; require_even_x::Bool = false)
    Nx, Ny, _ = size(grid)
    Hx, Hy, _ = halo_size(grid)
    extra_x = max(2Hx, size(grid.λᶠᶠᵃ, 1) - Nx)
    extra_y = max(2Hy, size(grid.λᶠᶠᵃ, 2) - Ny)
    warn_straddling_sharded_size(arch, Nx, Hx, extra_x, 1, "x"; require_even = require_even_x)
    warn_straddling_sharded_size(arch, Ny, Hy, extra_y, 2, "y")
    return nothing
end

function Oceananigans.LatitudeLongitudeGrid(arch::ShardedDistributed,
                                            FT::DataType = Oceananigans.defaults.FloatType;
                                            size,
                                            longitude = nothing,
                                            latitude = nothing,
                                            z = nothing,
                                            radius = Oceananigans.defaults.planet_radius,
                                            topology = nothing,
                                            precompute_metrics = true,
                                            halo = nothing)

    topology, size, halo, latitude, longitude, z, precompute_metrics =
        validate_lat_lon_grid_args(topology, size, halo, FT, latitude, longitude, z, precompute_metrics)

    Nλ, Nφ, Nz = size
    Hλ, Hφ, Hz = halo
    TX, TY, TZ = topology

    Lλ, λᶠᵃᵃ, λᶜᵃᵃ, Δλᶠᵃᵃ, Δλᶜᵃᵃ = generate_coordinate(FT, topology, size, halo, longitude, :longitude, 1, CPU())
    Lφ, φᵃᶠᵃ, φᵃᶜᵃ, Δφᵃᶠᵃ, Δφᵃᶜᵃ = generate_coordinate(FT, topology, size, halo, latitude,  :latitude,  2, CPU())
    Lz, z                        = generate_coordinate(FT, topology, size, halo, z,         :z,         3, CPU())

    # We build the grid on the CPU and then we move it to ReactantState
    grid = LatitudeLongitudeGrid{TX, TY, TZ}(CPU(),
                                             Nλ, Nφ, Nz,
                                             Hλ, Hφ, Hz,
                                             Lλ, Lφ, Lz,
                                             Δλᶠᵃᵃ, Δλᶜᵃᵃ, λᶠᵃᵃ, λᶜᵃᵃ,
                                             Δφᵃᶠᵃ, Δφᵃᶜᵃ, φᵃᶠᵃ, φᵃᶜᵃ,
                                             z, # Intentionally not sharded
                                             (nothing for i=1:10)..., FT(radius))

    grid = with_precomputed_metrics(grid)

    warn_straddling_sharded_size(arch, grid)

    # Extracting the local range
    xsharding  = Sharding.DimsSharding(arch.connectivity, (1,  ), (:x,   )) # X Stencil sharding
    ysharding  = Sharding.DimsSharding(arch.connectivity, (1,  ), (:y,   )) # Y Stencil sharding
    xysharding = Sharding.DimsSharding(arch.connectivity, (1, 2), (:x, :y)) # XY Pencil sharding

    # Copying the z coordinate to all the devices: we pass a NamedSharding of `nothing`s
    # (a NamedSharding of nothings represents a copy to all devices)
    # ``1'' here is the maximum number of dimensions of the fields of ``z''
    replicate = Sharding.Replicated(arch.connectivity)

    λsharding = parent(λᶜᵃᵃ) isa StepRangeLen ? Sharding.NoSharding() : xsharding
    φsharding = parent(φᵃᶜᵃ) isa StepRangeLen ? Sharding.NoSharding() : ysharding

    # y metrics are either 1D or a number, while x and z metrics are either 2D or 1D
    xzmetric_sharding = ndims(grid.Δxᶜᶜᵃ) == 1 ? ysharding : xysharding

    # Sharding common metricd
    Δλᶠᵃᵃ = Reactant.to_rarray(grid.Δλᶠᵃᵃ; sharding=xsharding)
    Δλᶜᵃᵃ = Reactant.to_rarray(grid.Δλᶜᵃᵃ; sharding=xsharding)
    λᶠᵃᵃ  = Reactant.to_rarray(grid.λᶠᵃᵃ ; sharding=λsharding)
    λᶜᵃᵃ  = Reactant.to_rarray(grid.λᶜᵃᵃ ; sharding=λsharding)
    Δφᵃᶠᵃ = Reactant.to_rarray(grid.Δφᵃᶠᵃ; sharding=ysharding)
    Δφᵃᶜᵃ = Reactant.to_rarray(grid.Δφᵃᶜᵃ; sharding=ysharding)
    φᵃᶠᵃ  = Reactant.to_rarray(grid.φᵃᶠᵃ ; sharding=φsharding)
    φᵃᶜᵃ  = Reactant.to_rarray(grid.φᵃᶜᵃ ; sharding=φsharding)
    z     = sharded_z_direction(grid.z; sharding=replicate) # Intentionally not sharded

    Δxᶜᶜᵃ = Reactant.to_rarray(grid.Δxᶜᶜᵃ; sharding=xzmetric_sharding)
    Δxᶠᶜᵃ = Reactant.to_rarray(grid.Δxᶠᶜᵃ; sharding=xzmetric_sharding)
    Δxᶜᶠᵃ = Reactant.to_rarray(grid.Δxᶜᶠᵃ; sharding=xzmetric_sharding)
    Δxᶠᶠᵃ = Reactant.to_rarray(grid.Δxᶠᶠᵃ; sharding=xzmetric_sharding)
    Δyᶠᶜᵃ = Reactant.to_rarray(grid.Δyᶠᶜᵃ; sharding=ysharding)
    Δyᶜᶠᵃ = Reactant.to_rarray(grid.Δyᶜᶠᵃ; sharding=ysharding)
    Azᶜᶜᵃ = Reactant.to_rarray(grid.Azᶜᶜᵃ; sharding=xzmetric_sharding)
    Azᶠᶜᵃ = Reactant.to_rarray(grid.Azᶠᶜᵃ; sharding=xzmetric_sharding)
    Azᶜᶠᵃ = Reactant.to_rarray(grid.Azᶜᶠᵃ; sharding=xzmetric_sharding)
    Azᶠᶠᵃ = Reactant.to_rarray(grid.Azᶠᶠᵃ; sharding=xzmetric_sharding)

    Δx⁻¹ᶜᶜᵃ = Reactant.to_rarray(grid.Δx⁻¹ᶜᶜᵃ; sharding=xzmetric_sharding)
    Δx⁻¹ᶠᶜᵃ = Reactant.to_rarray(grid.Δx⁻¹ᶠᶜᵃ; sharding=xzmetric_sharding)
    Δx⁻¹ᶜᶠᵃ = Reactant.to_rarray(grid.Δx⁻¹ᶜᶠᵃ; sharding=xzmetric_sharding)
    Δx⁻¹ᶠᶠᵃ = Reactant.to_rarray(grid.Δx⁻¹ᶠᶠᵃ; sharding=xzmetric_sharding)
    Δy⁻¹ᶠᶜᵃ = Reactant.to_rarray(grid.Δy⁻¹ᶠᶜᵃ; sharding=ysharding)
    Δy⁻¹ᶜᶠᵃ = Reactant.to_rarray(grid.Δy⁻¹ᶜᶠᵃ; sharding=ysharding)
    Az⁻¹ᶜᶜᵃ = Reactant.to_rarray(grid.Az⁻¹ᶜᶜᵃ; sharding=xzmetric_sharding)
    Az⁻¹ᶠᶜᵃ = Reactant.to_rarray(grid.Az⁻¹ᶠᶜᵃ; sharding=xzmetric_sharding)
    Az⁻¹ᶜᶠᵃ = Reactant.to_rarray(grid.Az⁻¹ᶜᶠᵃ; sharding=xzmetric_sharding)
    Az⁻¹ᶠᶠᵃ = Reactant.to_rarray(grid.Az⁻¹ᶠᶠᵃ; sharding=xzmetric_sharding)

    if !precompute_metrics
        throw(ArgumentError("On-the-fly metric computation is not supported on sharded architectures."))
    end

    return LatitudeLongitudeGrid{TX, TY, TZ}(arch,
                                             grid.Nx, grid.Ny, grid.Nz,
                                             grid.Hx, grid.Hy, grid.Hz,
                                             grid.Lx, grid.Ly, grid.Lz,
                                             Δλᶠᵃᵃ, Δλᶜᵃᵃ, λᶠᵃᵃ, λᶜᵃᵃ,
                                             Δφᵃᶠᵃ, Δφᵃᶜᵃ, φᵃᶠᵃ, φᵃᶜᵃ,
                                             z, # Intentionally not sharded
                                             Δxᶜᶜᵃ, Δxᶠᶜᵃ, Δxᶜᶠᵃ, Δxᶠᶠᵃ,
                                             Δyᶠᶜᵃ, Δyᶜᶠᵃ,
                                             Azᶜᶜᵃ, Azᶠᶜᵃ, Azᶜᶠᵃ, Azᶠᶠᵃ,
                                             Δx⁻¹ᶜᶜᵃ, Δx⁻¹ᶠᶜᵃ, Δx⁻¹ᶜᶠᵃ, Δx⁻¹ᶠᶠᵃ,
                                             Δy⁻¹ᶠᶜᵃ, Δy⁻¹ᶜᶠᵃ,
                                             Az⁻¹ᶜᶜᵃ, Az⁻¹ᶠᶜᵃ, Az⁻¹ᶜᶠᵃ, Az⁻¹ᶠᶠᵃ,
                                             grid.radius, grid.south_pole, grid.north_pole)
end

function Oceananigans.Grids.RectilinearGrid(arch::ShardedDistributed,
                                            FT::DataType = Oceananigans.defaults.FloatType;
                                            size,
                                            x = nothing,
                                            y = nothing,
                                            z = nothing,
                                            halo = nothing,
                                            extent = nothing,
                                            topology = (Periodic, Periodic, Bounded))

    topology, size, halo, x, y, z = validate_rectilinear_grid_args(topology, size, halo, FT, extent, x, y, z)

    TX, TY, TZ = topology
    Nx, Ny, Nz = size
    Hx, Hy, Hz = halo

    warn_straddling_sharded_size(arch, Nx, Hx, 2Hx, 1, "x")
    warn_straddling_sharded_size(arch, Ny, Hy, 2Hy, 2, "y")

    Lx, xᶠᵃᵃ, xᶜᵃᵃ, Δxᶠᵃᵃ, Δxᶜᵃᵃ = generate_coordinate(FT, topology, size, halo, x, :x, 1, CPU())
    Ly, yᵃᶠᵃ, yᵃᶜᵃ, Δyᵃᶠᵃ, Δyᵃᶜᵃ = generate_coordinate(FT, topology, size, halo, y, :y, 2, CPU())
    Lz, z                        = generate_coordinate(FT, topology, size, halo, z, :z, 3, CPU())

    # Copying the coordinates and metrics to all the devices: we pass a NamedSharding of `nothing`s
    # (a NamedSharding of nothings represents a copy to all devices)
    replicated = Sharding.Replicated(arch.connectivity)

    xsharding = parent(xᶠᵃᵃ) isa StepRangeLen ? Sharding.NoSharding() : replicated
    ysharding = parent(yᵃᶠᵃ) isa StepRangeLen ? Sharding.NoSharding() : replicated

    Δx⁻¹ᶠᵃᵃ = Reactant.to_rarray(reciprocal_metric(Δxᶠᵃᵃ), sharding=replicated)
    Δx⁻¹ᶜᵃᵃ = Reactant.to_rarray(reciprocal_metric(Δxᶜᵃᵃ), sharding=replicated)
    Δy⁻¹ᵃᶠᵃ = Reactant.to_rarray(reciprocal_metric(Δyᵃᶠᵃ), sharding=replicated)
    Δy⁻¹ᵃᶜᵃ = Reactant.to_rarray(reciprocal_metric(Δyᵃᶜᵃ), sharding=replicated)

    Δxᶠᵃᵃ = Reactant.to_rarray(Δxᶠᵃᵃ, sharding=replicated)
    Δxᶜᵃᵃ = Reactant.to_rarray(Δxᶜᵃᵃ, sharding=replicated)
    Δyᵃᶠᵃ = Reactant.to_rarray(Δyᵃᶠᵃ, sharding=replicated)
    Δyᵃᶜᵃ = Reactant.to_rarray(Δyᵃᶜᵃ, sharding=replicated)

    xᶠᵃᵃ = Reactant.to_rarray(xᶠᵃᵃ, sharding=xsharding)
    xᶜᵃᵃ = Reactant.to_rarray(xᶜᵃᵃ, sharding=xsharding)
    yᵃᶠᵃ = Reactant.to_rarray(yᵃᶠᵃ, sharding=ysharding)
    yᵃᶜᵃ = Reactant.to_rarray(yᵃᶜᵃ, sharding=ysharding)

    z = sharded_z_direction(z; sharding=replicated) # Intentionally not sharded

    return RectilinearGrid{TX, TY, TZ}(arch,
                                       Nx, Ny, Nz,
                                       Hx, Hy, Hz,
                                       Lx, Ly, Lz,
                                       Δxᶠᵃᵃ, Δxᶜᵃᵃ, xᶠᵃᵃ, xᶜᵃᵃ,
                                       Δyᵃᶠᵃ, Δyᵃᶜᵃ, yᵃᶠᵃ, yᵃᶜᵃ,
                                       z, Δx⁻¹ᶠᵃᵃ, Δx⁻¹ᶜᵃᵃ, Δy⁻¹ᵃᶠᵃ, Δy⁻¹ᵃᶜᵃ)
end

# This mostly exists for future where we will assemble data from multiple workers
# to construct the grid
function Oceananigans.OrthogonalSphericalShellGrids.TripolarGrid(arch::ShardedDistributed,
                                                                 FT::DataType=Float64;
                                                                 halo=(4, 4, 4), kwargs...)

    # We build the global grid on a CPU architecture, in order to split it easily
    global_grid = TripolarGrid(CPU(), FT; halo, kwargs...)
    global_size = size(global_grid)

    warn_straddling_sharded_size(arch, global_grid; require_even_x = true)

    # Extracting the local range
    sharding = Sharding.DimsSharding(arch.connectivity, (1, 2), (:x, :y))

    # Needed for partitial array assembly
    # device_to_array_slices = Reactant.sharding_to_array_slices(sharding, global_size)
    FT = eltype(global_grid)

    # Copying the z coordinate to all the devices: we pass a NamedSharding of `nothing`s
    # (a NamedSharding of nothings represents a copy to all devices)
    # ``1'' here is the maximum number of dimensions of the fields of ``z''
    replicate = Sharding.Replicated(arch.connectivity)

    grid = OrthogonalSphericalShellGrid{Periodic, TwoSided{Closed, Connected}, Bounded}(arch,
        global_size...,
        halo...,
        convert(FT, global_grid.Lz),
        Reactant.to_rarray(global_grid.λᶜᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.λᶠᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.λᶜᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.λᶠᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.φᶜᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.φᶠᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.φᶜᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.φᶠᶠᵃ; sharding),
        sharded_z_direction(global_grid.z; sharding=replicate), # Replicating on all devices
        Reactant.to_rarray(global_grid.Δxᶜᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.Δxᶠᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.Δxᶜᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.Δxᶠᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.Δyᶜᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.Δyᶠᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.Δyᶜᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.Δyᶠᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.Azᶜᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.Azᶠᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.Azᶜᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.Azᶠᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.Δx⁻¹ᶜᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.Δx⁻¹ᶠᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.Δx⁻¹ᶜᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.Δx⁻¹ᶠᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.Δy⁻¹ᶜᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.Δy⁻¹ᶠᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.Δy⁻¹ᶜᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.Δy⁻¹ᶠᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.Az⁻¹ᶜᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.Az⁻¹ᶠᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.Az⁻¹ᶜᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.Az⁻¹ᶠᶠᵃ; sharding),
        Reactant.to_rarray(global_grid.cosθᶜᶜᵃ; sharding),
        Reactant.to_rarray(global_grid.sinθᶜᶜᵃ; sharding),
        convert(FT, global_grid.radius),
        global_grid.conformal_mapping)

    return grid
end

function Base.zeros(arch::ShardedDistributed, FT, global_sz...)
    return fill(
        Reactant.ConcreteRArray, FT(0), global_sz...;
        sharding=Sharding.DimsSharding(arch.connectivity, (1, 2), (:x, :y))
    )
end
