include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))
include(joinpath(@__DIR__, "..", "setup", "distributed_tests_utils.jl"))

using MPI

fold_topologies = ((CenterFolded, UPivot), (CenterFolded, TPivot), (FaceFolded, FPivot))

distributed_tests_utils = joinpath(@__DIR__, "..", "setup", "distributed_tests_utils.jl")

function run_mpi_script(script, nranks)
    mktempdir() do dir
        path = joinpath(dir, "script.jl")
        write(path, script)
        run(`$(mpiexec()) -n $nranks $(Base.julia_cmd()) -O0 $path`)
    end
    return nothing
end

tripolar_reconstructed_grid_script(fold_topology, pivot) = """
    using MPI
    MPI.Init(threadlevel=:multiple)
    using Test

    include($(repr(distributed_tests_utils)))

    using Oceananigans.OrthogonalSphericalShellGrids: distribute_tripolar_grid
    using Oceananigans.Grids: halo_size, topology, total_length

    archs = [Distributed(CPU(), partition=Partition(1, 4)),
             Distributed(CPU(), partition=Partition(2, 2))]

    global_grid = TripolarGrid(size = (12, 20, 1), z = (-1000, 0), halo = (2, 2, 2), fold_topology = $fold_topology, pivot = $pivot)

    for arch in archs
        local_grid = TripolarGrid(arch; size = (12, 20, 1), z = (-1000, 0), halo = (2, 2, 2), fold_topology = $fold_topology, pivot = $pivot)

        reconstruct_grid = reconstruct_global_grid(local_grid)

        @test reconstruct_grid == global_grid

        # A caller that assembles its own global grid must get the slice the constructor would build.
        @test distribute_tripolar_grid(arch, global_grid) == local_grid

        # Like the serial constructor, the distributed one follows the default float type
        Oceananigans.defaults.FloatType = Float32
        @test eltype(TripolarGrid(arch; size = (12, 20, 1), z = (-1000, 0), halo = (2, 2, 2), fold_topology = $fold_topology, pivot = $pivot)) == Float32
        Oceananigans.defaults.FloatType = Float64

        nx, ny, _ = size(local_grid)
        rx, ry, _ = arch.local_index .- 1

        jrange = 1 + ry * ny : (ry + 1) * ny
        irange = 1 + rx * nx : (rx + 1) * nx

        for var in [:Δxᶠᶠᵃ, :Δxᶜᶜᵃ, :Δxᶠᶜᵃ, :Δxᶜᶠᵃ,
                    :Δyᶠᶠᵃ, :Δyᶜᶜᵃ, :Δyᶠᶜᵃ, :Δyᶜᶠᵃ,
                    :Azᶠᶠᵃ, :Azᶜᶜᵃ, :Azᶠᶜᵃ, :Azᶜᶠᵃ]

            @test getproperty(local_grid, var)[1:nx, 1:ny] == getproperty(global_grid, var)[irange, jrange]
        end

        # Each metric spans the extent of its own location: on the rank owning a `RightFaceFolded`
        # fold a `Face`-in-y metric has one row more than a `Center`-in-y one.
        Hy = halo_size(local_grid)[2]
        TY = topology(local_grid, 2)()

        for (var, ℓy) in [(:λᶜᶜᵃ, Center()), (:λᶠᶜᵃ, Center()), (:λᶜᶠᵃ, Face()), (:λᶠᶠᵃ, Face()),
                          (:φᶜᶜᵃ, Center()), (:φᶠᶜᵃ, Center()), (:φᶜᶠᵃ, Face()), (:φᶠᶠᵃ, Face()),
                          (:Δxᶜᶜᵃ, Center()), (:Δxᶠᶜᵃ, Center()), (:Δxᶜᶠᵃ, Face()), (:Δxᶠᶠᵃ, Face()),
                          (:Δyᶜᶜᵃ, Center()), (:Δyᶠᶜᵃ, Center()), (:Δyᶜᶠᵃ, Face()), (:Δyᶠᶠᵃ, Face()),
                          (:Azᶜᶜᵃ, Center()), (:Azᶠᶜᵃ, Center()), (:Azᶜᶠᵃ, Face()), (:Azᶠᶠᵃ, Face())]

            @test size(parent(getproperty(local_grid, var)), 2) == total_length(ℓy, TY, ny, Hy)
        end
    end
"""

tripolar_reconstructed_field_script(fold_topology, pivot) = """
    using MPI
    MPI.Init(threadlevel=:multiple)
    using Test

    include($(repr(distributed_tests_utils)))

    archs = [Distributed(CPU(), partition=Partition(1, 4)),
             Distributed(CPU(), partition=Partition(2, 2))]

    u = [i + 10 * j for i in 1:40, j in 1:40]
    v = [i + 10 * j for i in 1:40, j in 1:$(fold_topology == CenterFolded ? 40 : 41)]
    c = [i + 10 * j for i in 1:40, j in 1:40]

    global_grid = TripolarGrid(size = (40, 40, 1), z = (-1000, 0), halo = (5, 5, 5), fold_topology = $fold_topology, pivot = $pivot)

    us = XFaceField(global_grid)
    vs = YFaceField(global_grid)
    cs = CenterField(global_grid)

    set!(us, u)
    set!(vs, v)
    set!(cs, c)

    for arch in archs
        local_grid = TripolarGrid(arch; size = (40, 40, 1), z = (-1000, 0), halo = (5, 5, 5), fold_topology = $fold_topology, pivot = $pivot)

        up = XFaceField(local_grid)
        vp = YFaceField(local_grid)
        cp = CenterField(local_grid)

        set!(up, u)
        set!(vp, v)
        set!(cp, c)

        @test us == reconstruct_global_field(up)
        @test vs == reconstruct_global_field(vp)
        @test cs == reconstruct_global_field(cp)
    end
"""

tripolar_metric_halo_script(fold_topology, pivot, Rx) = """
    using MPI
    MPI.Init()
    using Test

    include($(repr(distributed_tests_utils)))

    using Oceananigans.Grids: halo_size, topology, with_halo
    using Oceananigans.BoundaryConditions: fill_halo_regions!, NoFluxBoundaryCondition, PeriodicBoundaryCondition
    using Oceananigans.OrthogonalSphericalShellGrids: north_fold_boundary_condition

    arch = Distributed(CPU(), partition = Partition($Rx, 2))

    global_grid = TripolarGrid(size = (20, 20, 2), z = (-1000, 0), halo = (4, 4, 4), fold_topology = $fold_topology, pivot = $pivot)
    local_grid  = TripolarGrid(arch; size = (20, 20, 2), z = (-1000, 0), halo = (4, 4, 4), fold_topology = $fold_topology, pivot = $pivot)

    nx, ny, _ = size(local_grid)
    rx, ry, _ = arch.local_index
    i₀, j₀ = (rx - 1) * nx, (ry - 1) * ny

    Hx, Hy, _ = halo_size(local_grid)
    TX, TY, _ = topology(local_grid)

    fold_bcs(sign) = FieldBoundaryConditions(north  = north_fold_boundary_condition(global_grid, sign),
                                             south  = NoFluxBoundaryCondition(),
                                             west   = PeriodicBoundaryCondition(),
                                             east   = PeriodicBoundaryCondition(),
                                             top = nothing, bottom = nothing)

    # Raw data is folded once on both grids: the fold is not idempotent where it flips the sign of a fixed point
    for (LX, LY) in ((Center, Center), (Face, Center), (Center, Face), (Face, Face)), sign in (1, -1)
        Njg = Base.length(LY(), topology(global_grid, 2)(), size(global_grid, 2))
        Njl = Base.length(LY(), TY(), ny)

        reference = Field{LX, LY, Nothing}(global_grid; boundary_conditions = fold_bcs(sign))
        for j in 1:Njg, i in 1:size(global_grid, 1)
            reference[i, j] = i + 100j
        end
        fill_halo_regions!(reference)

        local_field = Field{LX, LY, Nothing}(local_grid; boundary_conditions = fold_bcs(sign))
        for j in 1:Njl, i in 1:nx
            local_field[i, j] = i₀ + i + 100 * (j₀ + j)
        end
        fill_halo_regions!(local_field)

        @test all(local_field[i, j] == reference[i₀ + i, j₀ + j] for j in 1-Hy:Njl+Hy, i in 1-Hx:nx+Hx)
    end

    # Scaled metrics are not the analytic ones, so they tell a `with_halo` that transfers them from one that regenerates them
    for name in (:φᶜᶜᵃ, :φᶠᶜᵃ, :φᶜᶠᵃ, :φᶠᶠᵃ,
                 :Δxᶜᶜᵃ, :Δxᶠᶜᵃ, :Δxᶜᶠᵃ, :Δxᶠᶠᵃ, :Δyᶜᶜᵃ, :Δyᶠᶜᵃ, :Δyᶜᶠᵃ, :Δyᶠᶠᵃ,
                 :Azᶜᶜᵃ, :Azᶠᶜᵃ, :Azᶜᶠᵃ, :Azᶠᶠᵃ)
        parent(getproperty(local_grid, name)) .*= 2
    end

    rehaloed = with_halo((4, 6, 4), local_grid)

    for (name, ℓx, ℓy) in ((:φᶜᶜᵃ, Center(), Center()), (:Δyᶠᶜᵃ, Face(), Center()),
                           (:Δxᶜᶠᵃ, Center(), Face()),  (:Azᶠᶠᵃ, Face(), Face()))
        Ni = Base.length(ℓx, TX(), nx)
        Nj = Base.length(ℓy, TY(), ny)
        @test getproperty(rehaloed, name)[1:Ni, 1:Nj] == getproperty(local_grid, name)[1:Ni, 1:Nj]
    end
"""

@testset "Test distributed TripolarGrid $fold_topology..." for (fold_topology, pivot) in fold_topologies
    run_mpi_script(tripolar_reconstructed_grid_script(fold_topology, pivot), 4)

    run_mpi_script(tripolar_reconstructed_field_script(fold_topology, pivot), 4)
    run_mpi_script(tripolar_metric_halo_script(fold_topology, pivot, 2), 4)
    run_mpi_script(tripolar_metric_halo_script(fold_topology, pivot, 4), 8)
end

# The fold rank replaces its north boundary condition with the zipper; it must keep every other boundary condition,
# the immersed one included (an immersed bottom drag, say), as the other ranks do.
tripolar_immersed_boundary_condition_script(fold_topology, pivot, Rx, Ry) = """
    using MPI
    MPI.Init(threadlevel=:multiple)
    using Test

    include($(repr(distributed_tests_utils)))

    using Oceananigans.ImmersedBoundaries: ImmersedBoundaryCondition

    arch = Distributed(CPU(), partition = Partition($Rx, $Ry))
    underlying_grid = TripolarGrid(arch; size = (40, 40, 4), z = (-1000, 0), halo = (5, 5, 5),
                                   fold_topology = $fold_topology, pivot = $pivot)
    grid = analytical_immersed_tripolar_grid(underlying_grid)

    @inline immersed_drag(i, j, k, grid, clock, fields, μ) = @inbounds - μ * fields.u[i, j, k]
    immersed = ImmersedBoundaryCondition(bottom = FluxBoundaryCondition(immersed_drag; discrete_form = true, parameters = 0.003))
    boundary_conditions = (u = FieldBoundaryConditions(; immersed), v = FieldBoundaryConditions(; immersed))

    model = HydrostaticFreeSurfaceModel(grid; boundary_conditions, free_surface = ExplicitFreeSurface(),
                                        momentum_advection = nothing, tracer_advection = nothing)

    @test model.velocities.u.boundary_conditions.immersed isa ImmersedBoundaryCondition
    @test model.velocities.v.boundary_conditions.immersed isa ImmersedBoundaryCondition
    @test model.velocities.u.boundary_conditions.immersed.bottom.condition.func === immersed_drag
"""

@testset "Test distributed TripolarGrid immersed boundary conditions $fold_topology..." for (fold_topology, pivot) in fold_topologies
    run_mpi_script(tripolar_immersed_boundary_condition_script(fold_topology, pivot, 1, 4), 4)
    run_mpi_script(tripolar_immersed_boundary_condition_script(fold_topology, pivot, 2, 2), 4)
end

# Every rank must rebuild the immersed boundary when moving the grid to the CPU (as `set!(field, func)` does
# on GPUs), otherwise the halo exchange of the bottom height never completes on the ranks that do.
tripolar_immersed_on_architecture_script(fold_topology, pivot) = """
    using MPI
    MPI.Init(threadlevel=:multiple)
    using Test

    include($(repr(distributed_tests_utils)))

    using Oceananigans.Architectures: cpu_architecture, on_architecture
    using Oceananigans.DistributedComputations: check_field_tags
    using Oceananigans.ImmersedBoundaries: bottom_height_interior

    arch = Distributed(CPU(), partition=Partition(1, 4))
    underlying_grid = TripolarGrid(arch; size = (20, 40, 4), z = (-1000, 0), halo = (3, 3, 3), fold_topology = $fold_topology, pivot = $pivot)
    bottom_height = [-1000 + 10 * i + 5 * j for i in 1:20, j in 1:40]

    for ib in (GridFittedBottom(bottom_height), PartialCellBottom(bottom_height))
        grid = ImmersedBoundaryGrid(underlying_grid, ib; active_cells_map = true)
        cpu_grid = on_architecture(cpu_architecture(arch), grid)

        check_field_tags(arch)
        @test bottom_height_interior(cpu_grid.immersed_boundary.bottom_height) ==
              bottom_height_interior(grid.immersed_boundary.bottom_height)
    end
"""

@testset "Test distributed immersed TripolarGrid on_architecture $fold_topology..." for (fold_topology, pivot) in fold_topologies
    run_mpi_script(tripolar_immersed_on_architecture_script(fold_topology, pivot), 4)
end

tripolar_windowed_field_script(fold_topology, pivot, Rx, Ry) = """
    using MPI
    MPI.Init(threadlevel=:multiple)
    using Test

    include($(repr(distributed_tests_utils)))

    arch = Distributed(CPU(), partition=Partition($Rx, $Ry))
    grid = TripolarGrid(arch; size = (12, 20, 1), z = (-1000, 0), halo = (2, 2, 2), fold_topology = $fold_topology, pivot = $pivot)

    c = CenterField(grid)
    set!(c, (λ, φ, z) -> λ + φ)

    windowed_field = Field(2c; indices = (1:3, 1:3, :))
    @test interior(windowed_field) == 2 .* view(interior(c), 1:3, 1:3, :)
"""

@testset "Test windowed fields on a distributed TripolarGrid $fold_topology..." for (fold_topology, pivot) in fold_topologies
    run_mpi_script(tripolar_windowed_field_script(fold_topology, pivot, 1, 4), 4)
    run_mpi_script(tripolar_windowed_field_script(fold_topology, pivot, 2, 2), 4)
end

# Every rank must create the same fields in a reduction, also the rank of the fold, otherwise the next halo
# exchange never completes.
tripolar_immersed_reduction_script(fold_topology, pivot) = """
    using MPI
    MPI.Init(threadlevel=:multiple)
    using Test

    include($(repr(distributed_tests_utils)))

    using Oceananigans.DistributedComputations: check_field_tags

    Nx, Ny = 20, 40
    bottom_height = [j > Ny ÷ 4 ? -1000 : 0 for i in 1:Nx, j in 1:Ny]

    function immersed_tripolar_grid(arch)
        grid = TripolarGrid(arch; size = (Nx, Ny, 4), z = (-1000, 0), halo = (3, 3, 3), fold_topology = $fold_topology, pivot = $pivot)
        return ImmersedBoundaryGrid(grid, GridFittedBottom(bottom_height))
    end

    arch = Distributed(CPU(), partition=Partition(1, 4))
    grid = immersed_tripolar_grid(arch)
    serial_grid = immersed_tripolar_grid(CPU())

    c  = Field{Center, Center, Nothing}(grid)
    cs = Field{Center, Center, Nothing}(serial_grid)
    v  = YFaceField(grid)
    vs = YFaceField(serial_grid)

    set!(c,  (λ, φ) -> φ + λ / 1000)
    set!(cs, (λ, φ) -> φ + λ / 1000)
    set!(v,  (λ, φ, z) -> φ - λ / 1000 + z / 100)
    set!(vs, (λ, φ, z) -> φ - λ / 1000 + z / 100)

    @test sum(c; dims = (1, 2))[1, 1, 1] ≈ sum(cs; dims = (1, 2))[1, 1, 1]
    check_field_tags(arch)

    @test Field(Average(c, dims = (1, 2)))[1, 1, 1] ≈ Field(Average(cs, dims = (1, 2)))[1, 1, 1]
    check_field_tags(arch)

    @test sum(v) ≈ sum(vs)
    check_field_tags(arch)
"""

@testset "Test distributed immersed TripolarGrid reductions $fold_topology..." for (fold_topology, pivot) in fold_topologies
    run_mpi_script(tripolar_immersed_reduction_script(fold_topology, pivot), 4)
end

tripolar_boundary_conditions_script(fold_topology, pivot) = """
    using MPI
    MPI.Init(threadlevel=:multiple)

    include($(repr(distributed_tests_utils)))

    arch = Distributed(CPU(), partition = Partition(2, 2))
    grid = TripolarGrid(arch; size = (20, 20, 1), z = (-1000, 0), fold_topology = $fold_topology, pivot = $pivot)

    # Build initial condition
    serial_grid = TripolarGrid(size = (20, 20, 1), z = (-1000, 0), fold_topology = $fold_topology, pivot = $pivot)

    vs =  YFaceField(serial_grid)
    cs = CenterField(serial_grid)

    I_v = [i + j * 100 for i in 1:20, j in 1:$(fold_topology == CenterFolded ? 20 : 21)]
    I_c = [i + j * 100 for i in 1:20, j in 1:20]

    set!(vs, I_v)
    set!(cs, I_c)

    fill_halo_regions!((vs, cs))

    v =  YFaceField(grid)
    c = CenterField(grid)

    set!(v, vs)
    set!(c, cs)

    fill_halo_regions!((v, c))
    filename = "distributed_$(fold_topology)_$(pivot)_boundary_conditions_" * string(arch.local_rank) * ".jld2"

    jldopen(filename, "w") do file
        file["v"] = v.data
        file["c"] = c.data
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()
"""

@testset "Test distributed TripolarGrid boundary conditions $fold_topology..." for (fold_topology, pivot) in fold_topologies
    # Run the serial computation
    grid = TripolarGrid(size = (20, 20, 1), z = (-1000, 0); fold_topology, pivot)

    v = YFaceField(grid)
    c = CenterField(grid)

    Nyv = fold_topology == CenterFolded ? 20 : 21
    I_v = [i + j * 100 for i in 1:20, j in 1:Nyv]
    I_c = [i + j * 100 for i in 1:20, j in 1:20]

    set!(v, I_v)
    set!(c, I_c)

    fill_halo_regions!((v, c))

    run_mpi_script(tripolar_boundary_conditions_script(fold_topology, pivot), 4)

    # Retrieve Parallel quantities from rank 1 (the north-west rank)
    vp1 = jldopen("distributed_$(fold_topology)_$(pivot)_boundary_conditions_1.jld2")["v"];
    cp1 = jldopen("distributed_$(fold_topology)_$(pivot)_boundary_conditions_1.jld2")["c"];

    # Retrieve Parallel quantities from rank 3 (the north-east rank)
    vp3 = jldopen("distributed_$(fold_topology)_$(pivot)_boundary_conditions_3.jld2")["v"];
    cp3 = jldopen("distributed_$(fold_topology)_$(pivot)_boundary_conditions_3.jld2")["c"];

    @test v.data[-3:14, end-3:end-1, 1] ≈ vp1.parent[:, end-3:end-1, 5]
    @test c.data[-3:14, end-3:end-1, 1] ≈ cp1.parent[:, end-3:end-1, 5]
    @test v.data[7:end, 7:end-1, 1] ≈ vp3.parent[:, 1:end-1, 5]
    @test c.data[7:end, 7:end-1, 1] ≈ cp3.parent[:, 1:end-1, 5]

    for rank in 0:3
        rm("distributed_$(fold_topology)_$(pivot)_boundary_conditions_$(rank).jld2", force=true)
    end
end

run_slab_distributed_grid(fold_topology, pivot) = """
    using MPI
    MPI.Init(threadlevel=:multiple)

    include($(repr(distributed_tests_utils)))
    arch = Distributed(CPU(), partition = Partition(1, 4))
    run_distributed_tripolar_grid(arch, "distributed_$(fold_topology)_$(pivot)_yslab_tripolar.jld2"; fold_topology = $fold_topology, pivot = $pivot)
"""

run_pencil_distributed_grid(fold_topology, pivot) = """
    using MPI
    MPI.Init(threadlevel=:multiple)

    include($(repr(distributed_tests_utils)))
    arch = Distributed(CPU(), partition = Partition(2, 2))
    run_distributed_tripolar_grid(arch, "distributed_$(fold_topology)_$(pivot)_pencil_tripolar.jld2"; fold_topology = $fold_topology, pivot = $pivot)
"""

run_large_pencil_distributed_grid(fold_topology, pivot) = """
    using MPI
    MPI.Init(threadlevel=:multiple)

    include($(repr(distributed_tests_utils)))
    arch = Distributed(CPU(), partition = Partition(4, 2))
    run_distributed_tripolar_grid(arch, "distributed_$(fold_topology)_$(pivot)_large_pencil_tripolar.jld2"; fold_topology = $fold_topology, pivot = $pivot)
"""

@testset "Test distributed TripolarGrid simulations $fold_topology..." for (fold_topology, pivot) in fold_topologies
    # Run the serial computation
    grid  = TripolarGrid(size = (40, 40, 1), z = (-1000, 0), halo = (5, 5, 5); fold_topology, pivot)
    grid  = analytical_immersed_tripolar_grid(grid)
    model = run_distributed_simulation(grid)

    # Retrieve Serial quantities
    us, vs, ws = model.velocities
    cs = model.tracers.c
    ηs = model.free_surface.displacement

    us = interior(us, :, :, 1)
    vs = interior(vs, :, :, 1)
    cs = interior(cs, :, :, 1)

    # Run the distributed grid simulation with a slab configuration
    run_mpi_script(run_slab_distributed_grid(fold_topology, pivot), 4)

    # Retrieve Parallel quantities
    up = jldopen("distributed_$(fold_topology)_$(pivot)_yslab_tripolar.jld2")["u"]
    vp = jldopen("distributed_$(fold_topology)_$(pivot)_yslab_tripolar.jld2")["v"]
    cp = jldopen("distributed_$(fold_topology)_$(pivot)_yslab_tripolar.jld2")["c"]
    ηp = jldopen("distributed_$(fold_topology)_$(pivot)_yslab_tripolar.jld2")["η"]

    rm("distributed_$(fold_topology)_$(pivot)_yslab_tripolar.jld2")

    # Test slab partitioning
    @test all(us .≈ up)
    @test all(vs .≈ vp)
    @test all(cs .≈ cp)
    @test all(ηs .≈ ηp)

    # Run the distributed grid simulation with a pencil configuration
    run_mpi_script(run_pencil_distributed_grid(fold_topology, pivot), 4)

    # Retrieve Parallel quantities
    up = jldopen("distributed_$(fold_topology)_$(pivot)_pencil_tripolar.jld2")["u"]
    vp = jldopen("distributed_$(fold_topology)_$(pivot)_pencil_tripolar.jld2")["v"]
    ηp = jldopen("distributed_$(fold_topology)_$(pivot)_pencil_tripolar.jld2")["η"]
    cp = jldopen("distributed_$(fold_topology)_$(pivot)_pencil_tripolar.jld2")["c"]

    rm("distributed_$(fold_topology)_$(pivot)_pencil_tripolar.jld2")

    @test all(us .≈ up)
    @test all(vs .≈ vp)
    @test all(cs .≈ cp)
    @test all(ηs .≈ ηp)

    # We try now with more ranks in the x-direction. This is not a trivial
    # test as we are now splitting, not only where the singularities are, but
    # also in the middle of the north fold. This is a more challenging test
    run_mpi_script(run_large_pencil_distributed_grid(fold_topology, pivot), 8)

    # Retrieve Parallel quantities
    up = jldopen("distributed_$(fold_topology)_$(pivot)_large_pencil_tripolar.jld2")["u"]
    vp = jldopen("distributed_$(fold_topology)_$(pivot)_large_pencil_tripolar.jld2")["v"]
    ηp = jldopen("distributed_$(fold_topology)_$(pivot)_large_pencil_tripolar.jld2")["η"]
    cp = jldopen("distributed_$(fold_topology)_$(pivot)_large_pencil_tripolar.jld2")["c"]

    rm("distributed_$(fold_topology)_$(pivot)_large_pencil_tripolar.jld2")

    @test all(us .≈ up)
    @test all(vs .≈ vp)
    @test all(cs .≈ cp)
    @test all(ηs .≈ ηp)
end

run_active_cells_map_distributed_grid(fold_topology, pivot, Rx, Ry) = """
    using MPI
    MPI.Init(threadlevel=:multiple)

    include($(repr(distributed_tests_utils)))
    arch = Distributed(CPU(), partition = Partition($Rx, $Ry))
    run_distributed_tripolar_grid(arch, "distributed_$(fold_topology)_$(pivot)_active_cells_map_tripolar.jld2";
                                  fold_topology = $fold_topology, pivot = $pivot, active_cells_map = true)
"""

# With an active cells map and asynchronous communication, the interior is split into a halo-independent
# core and halo-dependent maps. On the fold rank of a `FaceFolded` grid these must also cover the fold row `Ny+1`.
@testset "Test distributed TripolarGrid simulations with active cells map $fold_topology..." for (fold_topology, pivot) in fold_topologies
    grid  = TripolarGrid(size = (40, 40, 1), z = (-1000, 0), halo = (5, 5, 5); fold_topology, pivot)
    grid  = analytical_immersed_tripolar_grid(grid)
    model = run_distributed_simulation(grid)

    us = interior(model.velocities.u, :, :, 1)
    vs = interior(model.velocities.v, :, :, 1)
    cs = interior(model.tracers.c, :, :, 1)
    ηs = interior(model.free_surface.displacement, :, :, 1)

    for (Rx, Ry) in ((1, 4), (2, 2))
        run_mpi_script(run_active_cells_map_distributed_grid(fold_topology, pivot, Rx, Ry), 4)

        filename = "distributed_$(fold_topology)_$(pivot)_active_cells_map_tripolar.jld2"
        up = jldopen(filename)["u"]
        vp = jldopen(filename)["v"]
        cp = jldopen(filename)["c"]
        ηp = jldopen(filename)["η"]
        rm(filename)

        @test all(us .≈ up)
        @test all(vs .≈ vp)
        @test all(cs .≈ cp)
        @test all(ηs .≈ ηp)
    end
end

tripolar_coriolis_pressure_script(fold_topology, pivot) = """
    using MPI
    MPI.Init(threadlevel=:multiple)
    using Test

    include($(repr(distributed_tests_utils)))

    using Oceananigans.Coriolis: OrientedPotential
    using Oceananigans.TimeSteppers: update_state!, time_step!

    buoyancy(λ, φ, z) = 1e-5 * z + 1e-2 * cosd(φ)^2 * exp(z / 500) + 2e-3 * sind(4λ) * cosd(φ) * exp(z / 300)

    function coriolis_pressure_model(arch)
        grid = TripolarGrid(arch; size = (40, 40, 2), z = (-1000, 0), halo = (4, 4, 4), fold_topology = $fold_topology, pivot = $pivot)
        grid = analytical_immersed_tripolar_grid(grid)
        scheme = OrientedPotential(grid)
        model = HydrostaticFreeSurfaceModel(grid; coriolis = HydrostaticSphericalCoriolis(; scheme), tracers = :b, buoyancy = BuoyancyTracer(),
                                            momentum_advection = nothing, free_surface = ExplicitFreeSurface())
        set!(model, b = buoyancy, u = (λ, φ, z) -> sind(7λ) * cosd(φ), v = (λ, φ, z) -> cosd(5λ) * sind(2φ))
        update_state!(model)
        return model
    end

    serial_model = coriolis_pressure_model(CPU())
    serial = deepcopy(serial_model.coriolis.scheme)
    for _ in 1:10; time_step!(serial_model, 10); end
    @test maximum(abs, interior(serial.pressure)) > 0

    for partition in (Partition(1, 4), Partition(2, 2))
        distributed_model = coriolis_pressure_model(Distributed(CPU(); partition))
        distributed = distributed_model.coriolis.scheme
        @test reconstruct_global_field(distributed.orientation.x) == serial.orientation.x
        @test reconstruct_global_field(distributed.orientation.y) == serial.orientation.y
        @test reconstruct_global_field(distributed.weights.αx) == serial.weights.αx
        @test reconstruct_global_field(distributed.pressure) == serial.pressure
        @test reconstruct_global_field(distributed.streamfunction) == serial.streamfunction

        # the velocities also read the two fields across the edges of the subdomains
        for _ in 1:10; time_step!(distributed_model, 10); end
        @test maximum(abs, interior(serial_model.velocities.u)) < 10
        @test interior(reconstruct_global_field(distributed_model.velocities.u)) ≈ interior(serial_model.velocities.u)
        @test interior(reconstruct_global_field(distributed_model.velocities.v)) ≈ interior(serial_model.velocities.v)
    end
"""

@testset "Test distributed TripolarGrid OrientedPotential $fold_topology..." for (fold_topology, pivot) in fold_topologies
    run_mpi_script(tripolar_coriolis_pressure_script(fold_topology, pivot), 4)
end

tripolar_output_writer_script(fold_topology, pivot) = """
    using MPI
    MPI.Init(threadlevel=:multiple)

    include($(repr(distributed_tests_utils)))
    using NCDatasets
    using Zarr

    # An error on one rank must stop the others, which otherwise wait for it forever
    try
        arch = Distributed(CPU(), partition = Partition(2, 2))
        grid = TripolarGrid(arch; size = (20, 20, 2), z = (-1000, 0), halo = (4, 4, 4), fold_topology = $fold_topology, pivot = $pivot)
        model = HydrostaticFreeSurfaceModel(grid; tracers = :c, buoyancy = nothing, free_surface = ExplicitFreeSurface())
        set!(model, c = (λ, φ, z) -> cosd(φ) * (2 + cosd(λ)))

        c = model.tracers.c
        u, v, w = model.velocities
        surface_c² = Field(c * c; indices = (:, :, 2))
        c² = Field(c * c)
        full_depth_outputs = (; c, c², ζ = ∂x(v) - ∂y(u), mean_c = Average(c, dims = 3))
        outputs = (; surface_c², full_depth_outputs...)

        # `NetCDFWriter` does not add the rank to the filename, see #6826
        netcdf_filename = "tripolar_output_rank\$(arch.local_rank).nc"

        kw = (; schedule = IterationInterval(1), with_halos = false, overwrite_files = true)
        jld2_writer = JLD2Writer(model, outputs; filename = "tripolar_output.jld2", array_type = Array{Float64}, kw...)
        averaged_writer = JLD2Writer(model, outputs; filename = "averaged_tripolar_output.jld2", kw...,
                                     schedule = AveragedTimeInterval(2.0, window = 1.0))

        netcdf_writer = NetCDFWriter(model, full_depth_outputs; filename = netcdf_filename, array_type = Array{Float64}, kw...)

        for writer in (jld2_writer, averaged_writer, netcdf_writer,
                       ZarrWriter(model, outputs; filename = "tripolar_output.zarr", array_type = Array{Float64}, kw...))
            Oceananigans.write_output!(writer, model)
        end

        compute!(surface_c²)
        compute!(c²)

        jldopen(jld2_writer.filepath) do file
            @test file["timeseries/c/0"] == interior(c)
            @test file["timeseries/surface_c²/0"] == interior(surface_c²)
        end

        NCDataset(netcdf_writer.filepath) do ds
            @test ds["c²"][:, :, :, 1] == interior(c²)
        end

        # Every rank writes its part of the global array in a Zarr store
        i, j, _ = arch.local_index
        nx, ny, _ = size(grid)
        global_c = Zarr.zopen("tripolar_output.zarr")["c"][:, :, :, 1]
        @test global_c[(i-1)*nx+1:i*nx, (j-1)*ny+1:j*ny, :] == interior(c)
    catch err
        showerror(stderr, err, catch_backtrace())
        MPI.Abort(MPI.COMM_WORLD, 1)
    end

    MPI.Barrier(MPI.COMM_WORLD)
    MPI.Finalize()
"""

# Computing an output fills its halos, so halos can only be sliced off after computing. See #5502.
@testset "Test output writers without halos on a distributed TripolarGrid $fold_topology $pivot..." for (fold_topology, pivot) in fold_topologies
    mktempdir() do dir
        cd(dir) do
            @test (run_mpi_script(tripolar_output_writer_script(fold_topology, pivot), 4); true)
        end
    end
end
