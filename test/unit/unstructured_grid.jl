include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Grids: ξnode, ηnode, surface_kernel_parameters, same_horizontal_cells

@kernel function store_cell_centers!(λ, φ, grid)
    i, j = @index(Global, NTuple)
    @inbounds λ[i, j, 1] = ξnode(i, j, 1, grid, Center(), Center(), nothing)
    @inbounds φ[i, j, 1] = ηnode(i, j, 1, grid, Center(), Center(), nothing)
end

@testset "UnstructuredGrid [$(summary(arch))]" for arch in archs
    longitudes = [10.0, 20.0, 30.0]
    latitudes  = [-5.0, 0.0, 5.0]
    areas      = [1.0, 2.0, 3.0]
    polygons   = [[(λ - 5, φ - 5), (λ + 5, φ - 5), (λ + 5, φ + 5), (λ - 5, φ + 5)] for (λ, φ) in zip(longitudes, latitudes)]

    grid = UnstructuredGrid(arch, longitudes, latitudes, areas, polygons)
    @test summary(grid) == "3-cell UnstructuredGrid{Float64} on $(summary(arch))"

    field = Field{Center, Center, Nothing}(grid)
    set!(field, on_architecture(arch, reshape(areas, 3, 1, 1)))
    @test Array(interior(field, :, 1, 1)) == areas

    λ = Field{Center, Center, Nothing}(grid)
    φ = Field{Center, Center, Nothing}(grid)
    launch!(arch, grid, surface_kernel_parameters(grid), store_cell_centers!, λ, φ, grid)
    @test Array(interior(λ, :, 1, 1)) == longitudes
    @test Array(interior(φ, :, 1, 1)) == latitudes

    @test same_horizontal_cells(grid, grid)
    @test Array(interior(Field(Integral(field, dims=(1, 2))))) ≈ fill(sum(areas .^ 2), 1, 1, 1)

    source_grid = LatitudeLongitudeGrid(arch, size=(8, 4), longitude=(0, 40), latitude=(-10, 10), topology=(Bounded, Bounded, Flat))
    source = Field{Center, Center, Nothing}(source_grid)
    set!(source, (λ, φ) -> λ + φ)
    target = Field{Center, Center, Nothing}(grid)
    interpolate!(target, source)
    @test Array(interior(target, :, 1, 1)) ≈ longitudes .+ latitudes

    grid = UnstructuredGrid(arch, longitudes, latitudes, areas, polygons; z = (-1, 0), size = 4)
    @test summary(grid) == "3-cell × 4-level UnstructuredGrid{Float64} on $(summary(arch))"
    @test Array(znodes(grid, Center())) == [-7, -5, -3, -1] / 8

    c = CenterField(grid)
    set!(c, (λ, φ, z) -> z)
    fill_halo_regions!(c)
    @test Array(c.data[:, 1, 0]) == Array(c.data[:, 1, 1])
    @test Array(c.data[:, 1, 5]) == Array(c.data[:, 1, 4])
    @test Array(interior(Field(Integral(c, dims=3)))) ≈ fill(-1/2, 3, 1, 1)
end
