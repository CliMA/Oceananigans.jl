using MPI

MPI.Init(threadlevel=:multiple)

include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using StructArrays
using Oceananigans.Architectures: cpu_architecture, on_architecture
using Oceananigans.DistributedComputations: Distributed, Partition
using Oceananigans.Models.LagrangianParticleTracking: ParticleMigration
using Oceananigans.TimeSteppers: AbstractLagrangianParticles, materialize_lagrangian_particles, update_lagrangian_particle_state!
using NCDatasets

# # Distributed Lagrangian particle tests
#
# These tests are meant to be run on 4 ranks. Every rank also advances the same particles on a grid
# that is not distributed, and compares the particles that it owns with this serial reference.

struct TaggedParticle{T}
    x :: T
    y :: T
    z :: T
    id :: Int
    mass :: T
end

struct NonmigratingParticles <: AbstractLagrangianParticles end

struct TrackingParticle{T}
    x :: T
    y :: T
    z :: T
    c :: T
end

const particle_Lx = 1.0
const particle_Ly = 2.0

uniform_u(x, y, z, t) = 1.0
uniform_v(x, y, z, t) = 0.0
diagonal_u(x, y, z, t) = - 1.0
diagonal_v(x, y, z, t) = - 2.0
sheared_u(x, y, z, t) = 1.0 + 0.5 * sin(2π * y / particle_Ly)
sheared_v(x, y, z, t) = 2.0 + 0.5 * cos(2π * x / particle_Lx)

particle_grid(arch, topology) = RectilinearGrid(arch; size=(16, 16, 4), x=(0, particle_Lx), y=(0, particle_Ly), z=(0, 1), topology)

# The same particles on every rank: random positions, plus particles on the diagonal
# of the domain that cross the corners of the subdomains when they move along it.
function global_particle_positions(Nrandom, Ndiagonal)
    rng = Random.MersenneTwister(1234)
    s = range(0.01, 0.99, length=Ndiagonal)
    x = vcat(particle_Lx .* rand(rng, Nrandom), particle_Lx .* s)
    y = vcat(particle_Ly .* rand(rng, Nrandom), particle_Ly .* s)
    z = vcat(0.1 .+ 0.8 .* rand(rng, Nrandom), fill(0.5, Ndiagonal))
    return x, y, z
end

subdomain(grid) = (xnode(1, grid, Face()), xnode(size(grid, 1) + 1, grid, Face()),
                   ynode(1, grid, Face()), ynode(size(grid, 2) + 1, grid, Face()))

# The particles inside the subdomain of `grid`, which is the whole domain if `grid` is not distributed
function local_particles(grid, (x, y, z); kwargs...)
    arch = architecture(grid)
    xᴸ, xᴿ, yᴸ, yᴿ = @allowscalar subdomain(grid)
    owned = findall(p -> (xᴸ ≤ x[p] < xᴿ) & (yᴸ ≤ y[p] < yᴿ), eachindex(x))
    mass = 1 .+ owned ./ length(x)
    properties = StructArray{TaggedParticle{Float64}}(map(a -> on_architecture(arch, a), (x[owned], y[owned], z[owned], owned, mass)))
    return LagrangianParticles(properties; kwargs...)
end

function particle_model(grid, timestepper, particles, velocities)
    if timestepper in (:SplitRungeKutta3, :SSPRungeKutta3)
        return HydrostaticFreeSurfaceModel(grid; particles, timestepper, tracers=:c, buoyancy=nothing,
                                           velocities=PrescribedVelocityFields(; velocities...))
    else
        return NonhydrostaticModel(grid; particles, timestepper, advection=nothing, background_fields=velocities)
    end
end

host_properties(model) = map(Array, StructArrays.components(model.particles.properties))

global_particle_count(model, communicator) = MPI.Allreduce(length(model.particles), +, communicator)

# The number of times that each particle appears, on any rank
function global_id_counts(model, Np, communicator)
    counts = zeros(Int, Np)
    for id in host_properties(model).id
        counts[id] += 1
    end
    return MPI.Allreduce(counts, +, communicator)
end

periodic_distance(a, b, L) = abs(mod(a - b + L/2, L) - L/2)

# Largest difference between the particles of this rank and the same particles of the serial reference
function local_particle_errors(distributed_model, serial_model, topology)
    particles = host_properties(distributed_model)
    reference = host_properties(serial_model)
    reference_index = Dict(id => p for (p, id) in enumerate(reference.id))
    q = [reference_index[id] for id in particles.id]

    distance(a, b, L, ::Type{Periodic}) = periodic_distance(a, b, L)
    distance(a, b, L, topology) = abs(a - b)

    x_error = maximum(distance.(particles.x, reference.x[q], particle_Lx, topology[1]); init=0.0)
    y_error = maximum(distance.(particles.y, reference.y[q], particle_Ly, topology[2]); init=0.0)
    z_error = maximum(abs, particles.z .- reference.z[q]; init=0.0)
    same_mass = particles.mass == reference.mass[q]

    return max(x_error, y_error, z_error), same_mass
end

function particles_inside_subdomain(model)
    particles = host_properties(model)
    xᴸ, xᴿ, yᴸ, yᴿ = @allowscalar subdomain(model.grid)
    return all(xᴸ .≤ particles.x .≤ xᴿ) & all(yᴸ .≤ particles.y .≤ yᴿ)
end

function test_distributed_particles(partition, timestepper, velocities;
                                    topology = (Periodic, Periodic, Bounded),
                                    sorting = nothing,
                                    boundary_conditions = ParticleBoundaryConditions(),
                                    Δt = 0.01, Nt = 60)

    communicator = MPI.COMM_WORLD
    positions = global_particle_positions(200, 40)
    Np = length(first(positions))

    distributed_grid = particle_grid(Distributed(child_arch; partition), topology)
    serial_grid = particle_grid(CPU(), topology)

    distributed_particles = local_particles(distributed_grid, positions; sorting, boundary_conditions)
    serial_particles = local_particles(serial_grid, positions; sorting, boundary_conditions)

    distributed_model = particle_model(distributed_grid, timestepper, distributed_particles, velocities)
    serial_model = particle_model(serial_grid, timestepper, serial_particles, velocities)

    @test distributed_model.particles.migration isa ParticleMigration
    @test isnothing(serial_model.particles.migration)
    @test global_particle_count(distributed_model, communicator) == Np

    initial_ids = Set(host_properties(distributed_model).id)
    conserved = true
    inside = true

    for _ in 1:Nt
        time_step!(distributed_model, Δt)
        time_step!(serial_model, Δt)
        conserved &= global_particle_count(distributed_model, communicator) == length(serial_model.particles)
        inside &= particles_inside_subdomain(distributed_model)
    end

    @test conserved
    @test inside

    # Every particle of the serial reference is on exactly one rank
    expected_counts = zeros(Int, Np)
    expected_counts[host_properties(serial_model).id] .= 1
    @test global_id_counts(distributed_model, Np, communicator) == expected_counts

    # Particles migrated to and from every rank
    @test Set(host_properties(distributed_model).id) != initial_ids

    discrepancy, same_mass = local_particle_errors(distributed_model, serial_model, topology)
    @test discrepancy < 1e-12
    @test same_mass

    particles = distributed_model.particles

    if !isnothing(particles.tendencies)
        @test all(length(array) == length(particles) for array in particles.tendencies.state)
    end

    if !isnothing(sorting)
        cell_indices = Array(particles.sorting.cell_indices)
        @test length(cell_indices) == length(particles)
        @test issorted(cell_indices)
        @test @allowscalar(particles.sorting.cell_offsets[end]) == length(particles)
    end

    return nothing
end

uniform = (u = uniform_u, v = uniform_v)
diagonal = (u = diagonal_u, v = diagonal_v)
sheared = (u = sheared_u, v = sheared_v)

@testset "Distributed Lagrangian particles [$timestepper]" for timestepper in (:RungeKutta3, :QuasiAdamsBashforth2, :SplitRungeKutta3, :SSPRungeKutta3)
    @info "  Testing distributed Lagrangian particles with $timestepper..."
    # Every flow for one time stepper; the others need only one flow that crosses every subdomain
    flows = timestepper == :RungeKutta3 ? (uniform, diagonal, sheared) : (diagonal,)

    for velocities in flows
        test_distributed_particles(Partition(2, 2), timestepper, velocities)
    end
end

@testset "Distributed Lagrangian particles [$(join(size(partition), "×")) ranks]" for partition in (Partition(4), Partition(1, 4))
    @info "  Testing distributed Lagrangian particles on $(join(size(partition), "×")) ranks..."
    test_distributed_particles(partition, :RungeKutta3, diagonal)
end

@testset "Sorted distributed Lagrangian particles [$(summary(sorting))]" for sorting in (CountingSort(), ComparisonSort())
    @info "  Testing distributed Lagrangian particles with $(summary(sorting))..."
    for timestepper in (:RungeKutta3, :QuasiAdamsBashforth2)
        test_distributed_particles(Partition(2, 2), timestepper, diagonal; sorting)
    end
end

# Sides of the subdomains on the boundary of the domain keep the particle boundary conditions
@testset "Distributed Lagrangian particles with boundaries [$topology]" for topology in ((Bounded, Periodic, Bounded),
                                                                                         (Periodic, Bounded, Bounded),
                                                                                         (Bounded, Bounded, Bounded))
    @info "  Testing distributed Lagrangian particles with topology $topology..."
    absorbing = ParticleBoundaryConditions(west = AbsorbingBoundary(), south = AbsorbingBoundary())

    # One hydrostatic and one nonhydrostatic time stepper for each set of boundary conditions
    for boundary_conditions in (ParticleBoundaryConditions(), absorbing)
        test_distributed_particles(Partition(2, 2), :SplitRungeKutta3, sheared; topology, boundary_conditions)

        # The distributed pressure solver of NonhydrostaticModel does not support this topology
        if topology != (Bounded, Periodic, Bounded)
            test_distributed_particles(Partition(2, 2), :RungeKutta3, diagonal; topology, boundary_conditions)
        end
    end
end

@testset "Particle interpolation across stretched grid partitions" begin
    arch = Distributed(child_arch; partition=Partition(2, 2))
    faces = [-4, -3, -2, -1, 0, 2, 4, 6, 8]
    kwargs = (; size=(8, 8, 4), halo=(2, 2, 2), z=(0, 1))
    cartesian = (; kwargs..., x=faces, y=faces, topology=(Periodic, Bounded, Bounded))
    spherical = (; kwargs..., longitude=faces, latitude=faces)

    # One particle per rank, each within a half-cell of both partition boundaries.
    ri, rj, _ = arch.local_index
    x = ri == 1 ? -0.25 : 0.25
    y = rj == 1 ? -0.25 : 0.25

    for (constructor, parameters) in ((RectilinearGrid, cartesian), (LatitudeLongitudeGrid, spherical))
        grid = constructor(arch; parameters...)
        reference = constructor(CPU(); parameters...)
        c = CenterField(grid)
        set!(c, (x, y, z) -> x + 3y)
        fill_halo_regions!(c)

        values = map(a -> on_architecture(child_arch, a), ([x], [y], [0.5], [0.0]))
        properties = StructArray{TrackingParticle{Float64}}(values)
        particles = LagrangianParticles(properties; tracked_fields=(; c))
        update_lagrangian_particle_state!(particles, (; grid))
        @test only(on_architecture(CPU(), particles.properties.c)) ≈ x + 3y

        # Every local node and spacing, halos included, matches the global coordinate.
        local_grid = on_architecture(cpu_architecture(arch), grid)
        names = constructor === RectilinearGrid ?
            ((:xᶠᵃᵃ, :xᶜᵃᵃ, :Δxᶠᵃᵃ, :Δxᶜᵃᵃ), (:yᵃᶠᵃ, :yᵃᶜᵃ, :Δyᵃᶠᵃ, :Δyᵃᶜᵃ)) :
            ((:λᶠᵃᵃ, :λᶜᵃᵃ, :Δλᶠᵃᵃ, :Δλᶜᵃᵃ), (:φᵃᶠᵃ, :φᵃᶜᵃ, :Δφᵃᶠᵃ, :Δφᵃᶜᵃ))

        for (offset, dimension_names) in zip(((ri - 1) * grid.Nx, (rj - 1) * grid.Ny), names), name in dimension_names
            # Distributed latitudes carry an extra halo point, so compare by index where both are defined.
            local_values = getproperty(local_grid, name)
            global_values = getproperty(reference, name)
            indices = filter(i -> i + offset ∈ axes(global_values, 1), axes(local_values, 1))
            @test all(local_values[i] == global_values[i + offset] for i in indices)
        end
    end
end

@testset "Distributed Lagrangian particles: invalid setups and ranks without particles" begin
    @info "  Testing invalid setups and ranks without particles..."
    arch = Distributed(CPU(); partition=Partition(2, 2))
    grid = particle_grid(arch, (Periodic, Periodic, Bounded))
    positions = global_particle_positions(0, 2)

    # A particle near the origin and one near the opposite corner leave two ranks without particles.
    # Interpolating a tracked field must still work on those ranks.
    c = CenterField(grid)
    set!(c, (x, y, z) -> x + y)
    xᴸ, xᴿ, yᴸ, yᴿ = @allowscalar subdomain(grid)
    owned = findall(p -> (xᴸ ≤ positions[1][p] < xᴿ) & (yᴸ ≤ positions[2][p] < yᴿ), eachindex(positions[1]))
    tracking = map(a -> a[owned], (positions..., zeros(length(positions[1]))))
    properties = StructArray{TrackingParticle{Float64}}(tracking)
    particles = LagrangianParticles(properties; tracked_fields=(; c))
    model = NonhydrostaticModel(grid; particles, timestepper=:RungeKutta3, advection=nothing, background_fields=uniform)
    time_step!(model, 1e-3)
    @test MPI.Allreduce(length(model.particles), +, arch.communicator) == 2

    # Every rank given every particle: most particles are on the wrong rank
    x, y, z = positions
    properties = StructArray{TaggedParticle{Float64}}((x, y, z, collect(eachindex(x)), ones(length(x))))
    @test_throws ArgumentError NonhydrostaticModel(grid; particles=LagrangianParticles(properties), advection=nothing)

    # NetCDFWriter sizes the particle dimension once
    particles = local_particles(grid, positions)
    model = NonhydrostaticModel(grid; particles, advection=nothing)
    filename = "distributed_particles_$(arch.local_rank).nc"
    @test_throws ArgumentError NetCDFWriter(model, (; particles=model.particles); filename, schedule=IterationInterval(1))
    rm(filename; force=true)

    # Only LagrangianParticles migrate between ranks
    @test_throws ArgumentError materialize_lagrangian_particles(NonmigratingParticles(), nothing, grid)
end
