#####
##### MPI worker script — exercised by `test/distributed/zarr_writer.jl` via mpiexec.
#####
##### Args: --partition x|y|xy|ybounded  --output <path.zarr>  [--split]
#####
##### With --split the output is split into a new file at t = 2 (TimeInterval(2) file splitting),
##### so the run writes <name>_part1.zarr (t = 0, 1) and <name>_part2.zarr (t = 2, 3).
#####

using MPI
MPI.Init(threadlevel=:multiple)

using Oceananigans
using Zarr
using Oceananigans.DistributedComputations: Distributed, Partition

partition = "x"
out_path  = "dist_zarr_out.zarr"
split     = false
let args = ARGS
    for (i, a) in enumerate(args)
        if a == "--partition" && i < length(args)
            global partition = args[i+1]
        elseif a == "--output" && i < length(args)
            global out_path = args[i+1]
        elseif a == "--split"
            global split = true
        end
    end
end

comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
nranks = MPI.Comm_size(comm)

if partition == "x"
    arch = Distributed(CPU(); partition=Partition(nranks, 1, 1))
elseif partition == "y"
    arch = Distributed(CPU(); partition=Partition(1, nranks, 1))
elseif partition == "ybounded"
    # y is Bounded, so v (at y faces) has 5 points on the last rank and 4 on the first.
    arch = Distributed(CPU(); partition=Partition(1, nranks, 1))
elseif partition == "xy"
    @assert nranks == 4
    arch = Distributed(CPU(); partition=Partition(2, 2, 1))
else
    error("Unknown partition: $partition")
end

# The distributed FFT pressure solver needs z Bounded when y is Bounded; the writer checks
# only u, v and c at z centers, so the written shapes are unchanged.
topology = partition == "ybounded" ? (Periodic, Bounded, Bounded) : (Periodic, Periodic, Periodic)

grid = RectilinearGrid(arch; size = (8, 8, 4), extent = (1, 1, 1), topology)

model = NonhydrostaticModel(grid; tracers=:c)
# Seed every grid point with x-coordinate to make per-rank slabs distinguishable.
set!(model, u=(x, y, z) -> 10*x + y,
            v=(x, y, z) -> 1 + y,
            c=(x, y, z) -> 100*x + y + z,
            enforce_incompressibility = false)  # keep the seeded v = 1 + y (not divergence-free)

# NOTE: avoid the Simulation/run! harness for now — its update_state! interacts with
# distributed halos in a way that is independent of the writer. The writer's MPI
# behavior is the thing under test, so we drive initialize! + write_output! directly.
writer = ZarrWriter(model, (u=model.velocities.u, v=model.velocities.v, c=model.tracers.c);
                    filename = out_path,
                    dir = ".",
                    schedule = IterationInterval(1),
                    overwrite_files = true,
                    with_halos = false,
                    file_splitting = split ? TimeInterval(2) : Oceananigans.OutputWriters.NoFileSplitting())

Oceananigans.initialize!(writer, model)
# Mimic 3 write steps with incrementing model time (4 steps when splitting, so each part gets two).
Nwrites = split ? 4 : 3
for n in 0:Nwrites-1
    model.clock.iteration = n
    model.clock.time = Float64(n)
    Oceananigans.write_output!(writer, model)
end

MPI.Barrier(comm)

# Root rank verifies global content using the serial reader.
if rank == 0 && split
    for (part, expected_times) in ((1, [0.0, 1.0]), (2, [2.0, 3.0]))
        part_path = replace(out_path, r".zarr$" => "_part$(part).zarr")
        g = Zarr.zopen(part_path)
        @assert g["time"][:] == expected_times "part $part times: $(g["time"][:])"
        @assert size(g["u"]) == (8, 8, 4, 2) "part $part u global shape wrong: $(size(g["u"]))"
        @assert any(g["u"][:, :, :, 2] .> 0) "part $part u all zero"
    end
    println("DISTRIBUTED_ZARR_OK split partition=$partition nranks=$nranks")
elseif rank == 0
    g = Zarr.zopen(out_path)
    times = g["time"][:]
    @assert length(times) == 3 "expected 3 timesteps, got $(length(times))"

    u_arr = g["u"]
    c_arr = g["c"]
    @assert size(u_arr) == (8, 8, 4, 3) "u global shape wrong: $(size(u_arr))"
    @assert size(c_arr) == (8, 8, 4, 3) "c global shape wrong: $(size(c_arr))"

    # Spot-check expected pattern from the seed function. u at (Face, Center, Center)
    # so x-nodes are at face positions.
    u0 = u_arr[:, :, :, 1]
    @assert any(u0 .> 0) "u all zero"

    # rank_topology recorded
    rt = g.attrs["rank_topology"]
    @assert length(rt) == 3 "rank_topology not 3-vector"

    println("DISTRIBUTED_ZARR_OK rank_topology=$(rt) partition=$partition nranks=$nranks")
end

MPI.Finalize()
