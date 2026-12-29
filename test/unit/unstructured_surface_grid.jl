include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Grids: ξnode, ηnode, surface_kernel_parameters

@kernel function store_cell_centers!(λ, φ, grid)
    i, j = @index(Global, NTuple)
    @inbounds λ[i, j, 1] = ξnode(i, j, 1, grid, Center(), Center(), nothing)
    @inbounds φ[i, j, 1] = ηnode(i, j, 1, grid, Center(), Center(), nothing)
end

@testset "UnstructuredSurfaceGrid [$(summary(arch))]" for arch in archs
    longitudes = [10.0, 20.0, 30.0]
    latitudes  = [-5.0, 0.0, 5.0]
    areas      = [1.0, 2.0, 3.0]
    polygons   = [[(λ - 5, φ - 5), (λ + 5, φ - 5), (λ + 5, φ + 5), (λ - 5, φ + 5)] for (λ, φ) in zip(longitudes, latitudes)]

    grid = UnstructuredSurfaceGrid(arch, longitudes, latitudes, areas, polygons)
    @test summary(grid) == "3-cell UnstructuredSurfaceGrid{Float64} on $(summary(arch))"

    field = Field{Center, Center, Nothing}(grid)
    set!(field, on_architecture(arch, reshape(areas, 3, 1, 1)))
    @test Array(interior(field, :, 1, 1)) == areas

    λ = Field{Center, Center, Nothing}(grid)
    φ = Field{Center, Center, Nothing}(grid)
    launch!(arch, grid, surface_kernel_parameters(grid), store_cell_centers!, λ, φ, grid)
    @test Array(interior(λ, :, 1, 1)) == longitudes
    @test Array(interior(φ, :, 1, 1)) == latitudes
end
