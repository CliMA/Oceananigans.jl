struct UnstructuredSurfaceGrid{FT, Arch, V, P} <: AbstractGrid{FT, Bounded, Bounded, Flat, Arch, Nothing}
    architecture :: Arch
    Nx :: Int
    Ny :: Int
    Nz :: Int
    Hx :: Int
    Hy :: Int
    Hz :: Int
    λ  :: V
    φ  :: V
    Az :: V
    radius :: FT
    polygons :: P
end

"""
$(SIGNATURES)

Return a surface grid of `length(λ)` cells without neighbors or halos, stored in one row, on a sphere of `radius`:
cell `i` is the polygon `polygons[i]`, centered at longitude `λ[i]` and latitude `φ[i]`, with the area `Az[i]`.
It carries fields and pointwise kernels; it has no horizontal operators.

```jldoctest
using Oceananigans

λ  = [0.5, 1.5]
φ  = [0.5, 0.5]
Az = [1.2e10, 1.2e10]
polygons = [[(0, 0), (1, 0), (1, 1), (0, 1)], [(1, 0), (2, 0), (2, 1), (1, 1)]]

UnstructuredSurfaceGrid(CPU(), λ, φ, Az, polygons)

# output

2-cell UnstructuredSurfaceGrid{Float64} on CPU
```
"""
function UnstructuredSurfaceGrid(architecture, λ, φ, Az, polygons; radius = Oceananigans.defaults.planet_radius)
    λ    = on_architecture(architecture, λ)
    φ    = on_architecture(architecture, φ)
    Az   = on_architecture(architecture, Az)
    FT   = eltype(λ)
    Arch = typeof(architecture)
    V    = typeof(λ)
    P    = typeof(polygons)
    return UnstructuredSurfaceGrid{FT, Arch, V, P}(architecture, length(λ), 1, 1, 0, 0, 0, λ, φ, Az, convert(FT, radius), polygons)
end

function Adapt.adapt_structure(to, grid::UnstructuredSurfaceGrid)
    λ  = Adapt.adapt(to, grid.λ)
    φ  = Adapt.adapt(to, grid.φ)
    Az = Adapt.adapt(to, grid.Az)
    FT = eltype(grid)
    V  = typeof(λ)
    return UnstructuredSurfaceGrid{FT, Nothing, V, Nothing}(nothing, grid.Nx, grid.Ny, grid.Nz, grid.Hx, grid.Hy, grid.Hz,
                                                            λ, φ, Az, grid.radius, nothing)
end

@inline ξnode(i, j, k, grid::UnstructuredSurfaceGrid, ℓx, ℓy, ℓz) = @inbounds grid.λ[i]
@inline ηnode(i, j, k, grid::UnstructuredSurfaceGrid, ℓx, ℓy, ℓz) = @inbounds grid.φ[i]

surface_kernel_parameters(grid::UnstructuredSurfaceGrid) = KernelParameters(1:grid.Nx, 1:1)

Base.summary(grid::UnstructuredSurfaceGrid) =
    string(grid.Nx, "-cell UnstructuredSurfaceGrid{", eltype(grid), "} on ", summary(architecture(grid)))

Base.show(io::IO, grid::UnstructuredSurfaceGrid) = print(io, summary(grid))
