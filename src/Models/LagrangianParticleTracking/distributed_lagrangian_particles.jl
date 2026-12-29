using MPI: MPI

using Oceananigans.Architectures: CPU, on_architecture
using Oceananigans.DistributedComputations: Distributed, DistributedGrid, field_tag!, halo_tag_slots, mpi_communicator
using Oceananigans.Grids: Connected, TwoSided
using Oceananigans.Utils: sync_device!

#####
##### Lagrangian particles on distributed grids
#####
##### Each rank owns the particles inside its subdomain. After every stage of the time-stepping scheme,
##### particles that crossed a side of the subdomain that is connected to another rank migrate to that rank
##### (see `migrate_lagrangian_particles!`):
#####
#####   1. A kernel finds the side (west, east, south, north, or one of the four corners) that each
#####      particle crossed, and wraps the position of particles that crossed a periodic boundary of
#####      the global domain.
#####   2. Departing particles are grouped by destination and packed into a send buffer. Every
#####      per-particle array is packed: all particle properties, the per-particle tendencies of the
#####      time-stepping scheme, and the flags of absorbed particles.
#####   3. Ranks exchange the number of migrating particles with their neighbors, and then the particles.
#####   4. Departed particles are replaced by particles from the end of the arrays, the arrays are
#####      resized, and arriving particles are appended.
#####
##### Sides of the subdomain that coincide with a boundary of the global domain keep the boundary
##### conditions of the particles.
#####

#####
##### Boundary conditions on the sides of a subdomain
#####

rightmost_interface_index(::TwoSided, N) = N + 1

# Particles cross sides that are connected to another rank freely, and then migrate to that rank.
# Other sides (Closed, Open) keep the boundary conditions of the particles.
@inline crosses_left(::Connected, x, xᴸ) = false
@inline crosses_left(side, x, xᴸ) = x < xᴸ

@inline crosses_right(::Connected, x, xᴿ) = false
@inline crosses_right(side, x, xᴿ) = x > xᴿ

@inline function enforce_boundary_conditions(left_bc, right_bc, ::TwoSided{L, R}, x, xᴸ, xᴿ) where {L, R}
    crossed_left = crosses_left(L(), x, xᴸ)
    crossed_right = crosses_right(R(), x, xᴿ)

    x⁺ = ifelse(crossed_right, right_boundary_position(right_bc, x, xᴸ, xᴿ),
         ifelse(crossed_left,  left_boundary_position(left_bc, x, xᴸ, xᴿ), x))

    absorbed = (crossed_right & absorbs(right_bc)) | (crossed_left & absorbs(left_bc))

    return x⁺, absorbed
end

#####
##### The part of a subdomain that a rank owns in one direction
#####

"""
    MigrationInterval{FT}

The interval `(left, right)` that a rank owns in one direction of a distributed grid.

Particles migrate to the neighboring rank when they cross a side of the interval that is connected
to another rank (`migrates_left`, `migrates_right`). A connected side that coincides with a periodic
boundary of the global domain, which spans `(global_left, global_right)`, also wraps the position of
the particles that cross it (`wraps_left`, `wraps_right`).
"""
struct MigrationInterval{FT}
               left :: FT
              right :: FT
        global_left :: FT
       global_right :: FT
      migrates_left :: Bool
     migrates_right :: Bool
         wraps_left :: Bool
        wraps_right :: Bool
end

connected_sides(topology) = (false, false)
connected_sides(::Type{TwoSided{L, R}}) where {L, R} = (L === Connected, R === Connected)

interval_bounds(grid, ::Val{1}) = ξnode(1, 1, 1, grid, f, f, f), ξnode(size(grid, 1) + 1, 1, 1, grid, f, f, f)
interval_bounds(grid, ::Val{2}) = ηnode(1, 1, 1, grid, f, f, f), ηnode(1, size(grid, 2) + 1, 1, grid, f, f, f)

function MigrationInterval(grid, dimension)
    arch = architecture(grid)
    migrates_left, migrates_right = connected_sides(topology(grid, dimension))

    if !(migrates_left | migrates_right)
        z = zero(eltype(grid))
        return MigrationInterval(z, z, z, z, false, false, false, false)
    end

    left, right = @allowscalar interval_bounds(grid, Val(dimension))

    # Every rank has a connected side in a partitioned direction, so every rank gets here
    communicator = mpi_communicator(arch.communicator)
    global_left = MPI.Allreduce(left, min, communicator)
    global_right = MPI.Allreduce(right, max, communicator)

    # The first and last ranks are connected to each other only through a periodic boundary
    wraps_left = migrates_left & (arch.local_index[dimension] == 1)
    wraps_right = migrates_right & (arch.local_index[dimension] == arch.ranks[dimension])

    return MigrationInterval(left, right, global_left, global_right,
                             migrates_left, migrates_right, wraps_left, wraps_right)
end

"""
$(TYPEDSIGNATURES)

Return the position of a particle at `x` after it wraps around the periodic boundaries of the global
domain that coincide with `interval`, and the direction in which the particle leaves `interval`:
`-1` to the left, `+1` to the right, and `0` if the particle stays.

A rank owns the particles with `left ≤ x < right`. The last rank also owns particles at the
right boundary of a periodic global domain, like a grid that is not distributed.
"""
@inline function migrate_coordinate(x, interval::MigrationInterval)
    crossed_right = ifelse(interval.wraps_right, x > interval.right, x ≥ interval.right)
    departs_left = interval.migrates_left & (x < interval.left)
    departs_right = interval.migrates_right & crossed_right

    xᴸ = interval.global_left
    xᴿ = interval.global_right

    # Same as `enforce_boundary_conditions` in a `Periodic` direction
    x⁺ = ifelse(departs_right & interval.wraps_right, xᴸ + mod(x - xᴿ, xᴿ - xᴸ),
         ifelse(departs_left  & interval.wraps_left,  xᴿ - mod(xᴸ - x, xᴿ - xᴸ), x))

    return x⁺, departs_right - departs_left
end

#####
##### Sides of a subdomain, in the order of `DistributedComputations.sides`
#####

const migration_sides = (:west, :east, :south, :north, :southwest, :southeast, :northwest, :northeast)
const opposite_migration_side = (2, 1, 4, 3, 8, 7, 6, 5)
const Nsides = length(migration_sides)

# The side that a particle crosses when it leaves the subdomain in the direction (Δi, Δj), or 0 if it stays
@inline function migration_side(Δi, Δj)
    edge = ifelse(Δi == -1, 1, ifelse(Δi == 1, 2, ifelse(Δj == -1, 3, 4)))
    corner = 5 + (Δi == 1) + 2 * (Δj == 1)
    departs = (Δi != 0) | (Δj != 0)
    return ifelse(departs, ifelse((Δi != 0) & (Δj != 0), corner, edge), 0)
end

function side_migrates(side, x, y)
    side === :west      && return x.migrates_left
    side === :east      && return x.migrates_right
    side === :south     && return y.migrates_left
    side === :north     && return y.migrates_right
    side === :southwest && return x.migrates_left  & y.migrates_left
    side === :southeast && return x.migrates_right & y.migrates_left
    side === :northwest && return x.migrates_left  & y.migrates_right
    return x.migrates_right & y.migrates_right
end

#####
##### Workspace for migrating particles
#####

# Departing particles are identified by a key that combines their index and the side that they cross
@inline departing_key(p, side) = Nsides * (p - 1) + (side - 1)
@inline departing_particle(key) = key ÷ Nsides + 1
@inline departing_side(key) = key % Nsides + 1

"""
    ParticleMigration

Workspace for migrating `LagrangianParticles` between the ranks of a distributed grid;
see `migrate_lagrangian_particles!`.

- `x`, `y`: the `MigrationInterval`s that the rank owns.
- `neighbors`: the rank across each of `migration_sides`, or `nothing` if particles cannot cross that side.
- `sides[p]`: the side that particle `p` crosses, or 0 if it stays.
- `stays`, `retained`: whether particle `p` stays, and the number of particles `1:p` that stay.
- `departing`: keys of the departing particles (see `departing_key`), in order of increasing particle index.
- `fillers`: indices of the particles that replace departed particles.
- `packing`: indices of the departing particles, grouped by the side they cross.
- `send_buffer`, `recv_buffer`: migrating particles, with one element of type `Tuple` per particle
  that holds the value of every per-particle array.
- `datatype`: the MPI datatype of the elements of the buffers.
- `host`: arrays on the CPU for grouping the departing particles and for exchanging particle counts.
- `tag`: identifies the MPI messages of these particles, like the tag of a distributed field.
- `reordered`: whether particles migrated since they were last sorted.
"""
struct ParticleMigration{X, Y, N, S, I, B, D, H}
              x :: X
              y :: Y
      neighbors :: N
          sides :: S
          stays :: I
       retained :: I
      departing :: I
        fillers :: I
        packing :: I
    send_buffer :: B
    recv_buffer :: B
       datatype :: D
           host :: H
            tag :: Base.RefValue{Union{Nothing, UInt64}}
      reordered :: Base.RefValue{Bool}
end

# Every array with one element per particle, all of which migrate with the particles
@inline particle_arrays(properties, state, absorbed) =
    (values(components(properties))..., state_arrays(state)..., flag_arrays(absorbed)...)

@inline state_arrays(::Nothing) = ()
@inline state_arrays(state::NamedTuple) = values(state)

@inline flag_arrays(::Nothing) = ()
@inline flag_arrays(absorbed) = tuple(absorbed)

@inline particle_record(::Tuple{}, p) = ()
@inline particle_record(arrays::Tuple, p) = (@inbounds(first(arrays)[p]), particle_record(Base.tail(arrays), p)...)

@inline store_particle_record!(::Tuple{}, p, ::Tuple{}) = nothing

@inline function store_particle_record!(arrays::Tuple, p, record::Tuple)
    @inbounds first(arrays)[p] = first(record)
    return store_particle_record!(Base.tail(arrays), p, Base.tail(record))
end

# Only `LagrangianParticles` migrate between ranks, so other particle types are not supported on distributed grids
TimeSteppers.materialize_lagrangian_particles(particles::AbstractLagrangianParticles, timestepper, grid::DistributedGrid) =
    throw(ArgumentError("$(typeof(particles).name.wrapper) cannot migrate between the ranks of a distributed grid. " *
                        "Only LagrangianParticles are supported on distributed grids."))

TimeSteppers.materialize_lagrangian_particles(particles::LagrangianParticles, timestepper, grid::DistributedGrid) =
    materialize_migrating_particles(particles, timestepper, grid)

particle_migration(arch, grid, particles, state) = nothing

particle_migration(arch::Distributed, grid, particles, state) =
    throw(ArgumentError("LagrangianParticles are not supported on $(summary(arch))."))

function particle_migration(arch::Distributed, grid::DistributedGrid, particles, state)
    arch.ranks[3] == 1 ||
        throw(ArgumentError("LagrangianParticles do not support grids that are partitioned in z."))

    isnothing(drogue_depths(particles.dynamics)) ||
        throw(ArgumentError("DroguedParticleDynamics is not supported on distributed grids."))

    properties = particles.properties
    arrays = particle_arrays(properties, state, absorbed_flags(particles.removal))
    Record = Tuple{map(eltype, arrays)...}

    isbitstype(Record) ||
        throw(ArgumentError("LagrangianParticles on distributed grids require particle properties with " *
                            "concrete `isbits` element types, but got $(map(eltype, arrays))."))

    x = MigrationInterval(grid, 1)
    y = MigrationInterval(grid, 2)

    # Every rank checks, so that every rank throws when any particle starts on the wrong rank
    Nmisplaced = MPI.Allreduce(count_misplaced_particles(properties, x, y), +, mpi_communicator(arch.communicator))
    Nmisplaced == 0 ||
        throw(ArgumentError("$Nmisplaced particles lie outside the subdomain of the rank that holds them. " *
                            "On a distributed grid, give each rank only the particles inside its subdomain."))

    neighbors = map(migration_sides) do side
        side_migrates(side, x, y) ? getproperty(arch.connectivity, side) : nothing
    end

    px = properties.x
    sides = similar(px, Int8, 0)
    indices() = similar(px, Int, 0)
    buffer() = similar(px, Record, 0)

    # Records are sent as bytes, so that their layout need not be described to MPI
    datatype = MPI.Types.create_contiguous(sizeof(Record), MPI.Datatype(UInt8))
    MPI.Types.commit!(datatype)

    host = (departing = Int[],
            packing = Int[],
            send_counts = zeros(Int, Nsides),
            recv_counts = zeros(Int, Nsides),
            cursors = zeros(Int, Nsides),
            requests = MPI.Request[])

    tag = Ref{Union{Nothing, UInt64}}(nothing)

    return ParticleMigration(x, y, neighbors, sides, indices(), indices(), indices(), indices(), indices(),
                             buffer(), buffer(), datatype, host, tag, Ref(false))
end

Base.summary(::ParticleMigration) = "ParticleMigration"

# The number of particles that `migrate_coordinate` would send to another rank
function count_misplaced_particles(properties, x_interval, y_interval)
    xs = on_architecture(CPU(), properties.x)
    ys = on_architecture(CPU(), properties.y)
    departs(xᵖ, yᵖ) = (last(migrate_coordinate(xᵖ, x_interval)) != 0) | (last(migrate_coordinate(yᵖ, y_interval)) != 0)
    return count(departs.(xs, ys))
end

#####
##### Finding and packing the particles that depart
#####

@kernel function _find_departing_particles!(sides, stays, properties, x_interval, y_interval)
    p = @index(Global)
    @inbounds begin
        x⁺, Δi = migrate_coordinate(properties.x[p], x_interval)
        y⁺, Δj = migrate_coordinate(properties.y[p], y_interval)
        properties.x[p] = x⁺
        properties.y[p] = y⁺

        side = migration_side(Δi, Δj)
        sides[p] = side
        stays[p] = side == 0
    end
end

# The particles that stay occupy 1:Nkept after migration. Particles `p ≤ Nkept` that depart
# leave vacancies that are filled by the particles `p > Nkept` that stay, in order.
@kernel function _index_migrating_particles!(departing, fillers, sides, retained, Nkept, Nfillers)
    p = @index(Global)
    @inbounds begin
        side = sides[p]
        r = retained[p]
        if side != 0
            departing[p - r] = departing_key(p, side)
        elseif p > Nkept
            fillers[r - (Nkept - Nfillers)] = p
        end
    end
end

@kernel function _pack_particles!(buffer, packing, arrays)
    m = @index(Global)
    @inbounds buffer[m] = particle_record(arrays, packing[m])
end

@kernel function _fill_vacancies!(arrays, departing, fillers)
    n = @index(Global)
    @inbounds begin
        vacancy = departing_particle(departing[n])
        store_particle_record!(arrays, vacancy, particle_record(arrays, fillers[n]))
    end
end

@kernel function _unpack_particles!(arrays, buffer, Nkept)
    m = @index(Global)
    @inbounds store_particle_record!(arrays, Nkept + m, buffer[m])
end

# Group the departing particles by the side they cross, preserving their order, and count them
function group_departing_particles!(host, Ndeparting)
    departing, packing, counts, cursors = host.departing, host.packing, host.send_counts, host.cursors

    fill!(counts, 0)
    for n in 1:Ndeparting
        @inbounds counts[departing_side(departing[n])] += 1
    end

    offset = 0
    for side in 1:Nsides
        @inbounds cursors[side] = offset
        @inbounds offset += counts[side]
    end

    for n in 1:Ndeparting
        @inbounds key = departing[n]
        @inbounds m = cursors[departing_side(key)] += 1
        @inbounds packing[m] = departing_particle(key)
    end

    return nothing
end

"""
$(TYPEDSIGNATURES)

Find the particles that leave the subdomain of this rank and pack them into `migration.send_buffer`,
grouped by the side that they cross. Return the number of particles that stay and the number of
vacancies that the departing particles leave among them.
"""
function pack_departing_particles!(migration::ParticleMigration, arrays, properties, grid, Np)
    arch = architecture(grid)
    host = migration.host
    fill!(host.send_counts, 0)
    Np == 0 && return 0, 0

    resize!(migration.sides, Np)
    resize!(migration.stays, Np)
    resize!(migration.retained, Np)

    launch!(arch, grid, KernelParameters(1:Np), _find_departing_particles!,
            migration.sides, migration.stays, properties, migration.x, migration.y)

    cumsum!(migration.retained, migration.stays)
    Nkept = @allowscalar migration.retained[Np]
    Ndeparting = Np - Nkept
    Ndeparting == 0 && return Nkept, 0

    # The number of particles that depart from 1:Nkept
    Nvacancies = Nkept == 0 ? 0 : Nkept - @allowscalar(migration.retained[Nkept])

    resize!(migration.departing, Ndeparting)
    resize!(migration.fillers, Nvacancies)
    resize!(migration.packing, Ndeparting)
    resize!(migration.send_buffer, Ndeparting)
    resize!(host.departing, Ndeparting)
    resize!(host.packing, Ndeparting)

    launch!(arch, grid, KernelParameters(1:Np), _index_migrating_particles!,
            migration.departing, migration.fillers, migration.sides, migration.retained, Nkept, Nvacancies)

    copyto!(host.departing, 1, migration.departing, 1, Ndeparting)
    group_departing_particles!(host, Ndeparting)
    copyto!(migration.packing, 1, host.packing, 1, Ndeparting)

    launch!(arch, grid, KernelParameters(1:Ndeparting), _pack_particles!,
            migration.send_buffer, migration.packing, arrays)

    return Nkept, Nvacancies
end

#####
##### Exchanging particles with neighboring ranks
#####

# Particles sent across `side` are received by the neighbor from its opposite side
migration_send_tag(tag, side) = Int(halo_tag_slots * tag + side - 1)
migration_recv_tag(tag, side) = migration_send_tag(tag, opposite_migration_side[side])

"""
$(TYPEDSIGNATURES)

Send the particles in `migration.send_buffer` to the neighboring ranks and receive the particles
that arrive from them into `migration.recv_buffer`. Ranks first exchange the number of particles
that cross each side, and then the particles. Return the number of particles that arrive.
"""
function exchange_particles!(migration::ParticleMigration, arch)
    host = migration.host
    neighbors = migration.neighbors
    send_counts, recv_counts, requests = host.send_counts, host.recv_counts, host.requests
    communicator = mpi_communicator(arch.communicator)
    tag = field_tag!(arch, migration)

    # The send buffer was packed on the device
    sync_device!(arch)

    fill!(recv_counts, 0)
    empty!(requests)

    for (side, neighbor) in enumerate(neighbors)
        isnothing(neighbor) && continue
        push!(requests, MPI.Irecv!(view(recv_counts, side:side), communicator; source=neighbor, tag=migration_recv_tag(tag, side)))
        push!(requests, MPI.Isend(view(send_counts, side:side), communicator; dest=neighbor, tag=migration_send_tag(tag, side)))
    end

    MPI.Waitall(requests)
    empty!(requests)

    Narriving = sum(recv_counts)
    resize!(migration.recv_buffer, Narriving)

    send_offset = 0
    recv_offset = 0

    for (side, neighbor) in enumerate(neighbors)
        isnothing(neighbor) && continue
        Nsend = send_counts[side]
        Nrecv = recv_counts[side]

        if Nrecv > 0
            buffer = MPI.Buffer(view(migration.recv_buffer, recv_offset+1:recv_offset+Nrecv), Nrecv, migration.datatype)
            push!(requests, MPI.Irecv!(buffer, communicator; source=neighbor, tag=migration_recv_tag(tag, side)))
        end

        if Nsend > 0
            buffer = MPI.Buffer(view(migration.send_buffer, send_offset+1:send_offset+Nsend), Nsend, migration.datatype)
            push!(requests, MPI.Isend(buffer, communicator; dest=neighbor, tag=migration_send_tag(tag, side)))
        end

        send_offset += Nsend
        recv_offset += Nrecv
    end

    MPI.Waitall(requests)
    empty!(requests)

    return Narriving
end

#####
##### Migrating particles
#####

migrate_lagrangian_particles!(particles, grid) = nothing

migrate_lagrangian_particles!(particles::LagrangianParticles, grid::DistributedGrid) =
    migrate_lagrangian_particles!(particles.migration, particles, grid)

migrate_lagrangian_particles!(::Nothing, particles, grid) =
    throw(ArgumentError("These LagrangianParticles cannot migrate between the ranks of a distributed grid. " *
                        "Use `materialize_lagrangian_particles(particles, timestepper, grid)` when building a model."))

"""
$(TYPEDSIGNATURES)

Send the `particles` that left the subdomain of this rank to the neighboring ranks that now
contain them, and receive the particles that entered this subdomain.

Particles migrate across the sides of the subdomain that are connected to another rank, including
its corners. The position of particles that cross a periodic boundary of the global domain is
wrapped. All particle properties migrate with a particle, together with its per-particle tendencies
and the flag that marks it as absorbed. Migration changes the number and the order of the particles
on this rank, but not the total number of particles.

Particles migrate to adjacent ranks only, so a particle must not travel farther than the width of
a subdomain between two migrations.
"""
function migrate_lagrangian_particles!(migration::ParticleMigration, particles, grid)
    all(isnothing, migration.neighbors) && return nothing

    arch = architecture(grid)
    properties = particles.properties
    state = particle_tendencies_state(particles.tendencies)
    absorbed = absorbed_flags(particles.removal)
    arrays = particle_arrays(properties, state, absorbed)
    Np = length(properties)

    Nkept, Nvacancies = pack_departing_particles!(migration, arrays, properties, grid, Np)
    Narriving = exchange_particles!(migration, arch)

    (Nkept == Np) & (Narriving == 0) && return nothing

    if Nvacancies > 0
        launch!(arch, grid, KernelParameters(1:Nvacancies), _fill_vacancies!,
                arrays, migration.departing, migration.fillers)
    end

    N⁺ = Nkept + Narriving
    resize!(properties, N⁺)
    foreach(array -> resize!(array, N⁺), state_arrays(state))
    foreach(array -> resize!(array, N⁺), flag_arrays(absorbed))

    if Narriving > 0
        launch!(arch, grid, KernelParameters(1:Narriving), _unpack_particles!,
                arrays, migration.recv_buffer, Nkept)
    end

    migration.reordered[] = true

    return nothing
end

#####
##### Sorting migrated particles
#####

sort_migrated_particles!(particles, grid) = nothing

"""
$(TYPEDSIGNATURES)

Sort `particles` by grid cell if particles migrated to or from this rank since they were last sorted,
so that `particles.sorting` is valid for the particles that this rank now owns.
"""
function sort_migrated_particles!(particles::LagrangianParticles, grid::DistributedGrid)
    migration = particles.migration
    isnothing(migration) && return nothing

    migration.reordered[] && sort_lagrangian_particles!(particles, grid)
    migration.reordered[] = false

    return nothing
end
