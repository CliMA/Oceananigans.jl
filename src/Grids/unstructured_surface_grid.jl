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

A surface grid of `length(λ)` cells without halos, centered at `λ` and `φ`, with areas `Az` and outlines `polygons`.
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
