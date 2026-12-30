struct UnstructuredGrid{FT, TZ, CZ, Arch, V, P} <: AbstractUnderlyingGrid{FT, Bounded, Bounded, TZ, CZ, Arch, Nothing}
    architecture :: Arch
    Nx :: Int
    Ny :: Int
    Nz :: Int
    Hx :: Int
    Hy :: Int
    Hz :: Int
    λ  :: V
    φ  :: V
    z  :: CZ
    Az :: V
    radius :: FT
    polygons :: P
end

"""
$(SIGNATURES)

A grid of `length(λ)` cells in one row without horizontal halos, centered at `λ` and `φ`, with areas `Az` and outlines `polygons`.
The vertical is `Flat` when `z = nothing`, otherwise `Bounded` with `size` levels and `halo` halos, with `z` as in `RectilinearGrid`.
"""
function UnstructuredGrid(architecture, λ, φ, Az, polygons;
                          z = nothing,
                          size = (),
                          halo = nothing,
                          radius = Oceananigans.defaults.planet_radius)

    λ  = on_architecture(architecture, λ)
    φ  = on_architecture(architecture, φ)
    Az = on_architecture(architecture, Az)
    FT = eltype(λ)
    TZ = isnothing(z) ? Flat : Bounded

    _, _, Nz = validate_size(Flat, Flat, TZ, size)
    _, _, Hz = validate_halo(Flat, Flat, TZ, (1, 1, Nz), halo)
    z = validate_dimension_specification(TZ, z, :z, Nz, FT)
    _, z = generate_coordinate(FT, TZ(), Nz, Hz, z, :z, architecture)

    Arch = typeof(architecture)
    V    = typeof(λ)
    P    = typeof(polygons)
    return UnstructuredGrid{FT, TZ, typeof(z), Arch, V, P}(architecture, length(λ), 1, Nz, 0, 0, Hz, λ, φ, z, Az, convert(FT, radius), polygons)
end

function Adapt.adapt_structure(to, grid::UnstructuredGrid)
    λ  = Adapt.adapt(to, grid.λ)
    φ  = Adapt.adapt(to, grid.φ)
    z  = Adapt.adapt(to, grid.z)
    Az = Adapt.adapt(to, grid.Az)
    FT = eltype(grid)
    TZ = topology(grid, 3)
    V  = typeof(λ)
    return UnstructuredGrid{FT, TZ, typeof(z), Nothing, V, Nothing}(nothing, grid.Nx, grid.Ny, grid.Nz, grid.Hx, grid.Hy, grid.Hz,
                                                                    λ, φ, z, Az, grid.radius, nothing)
end

function Architectures.on_architecture(arch::AbstractSerialArchitecture, grid::UnstructuredGrid)
    λ  = on_architecture(arch, grid.λ)
    φ  = on_architecture(arch, grid.φ)
    z  = on_architecture(arch, grid.z)
    Az = on_architecture(arch, grid.Az)
    FT = eltype(grid)
    TZ = topology(grid, 3)
    V  = typeof(λ)
    P  = typeof(grid.polygons)
    return UnstructuredGrid{FT, TZ, typeof(z), typeof(arch), V, P}(arch, grid.Nx, grid.Ny, grid.Nz, grid.Hx, grid.Hy, grid.Hz,
                                                                   λ, φ, z, Az, grid.radius, grid.polygons)
end

@inline ξnode(i, j, k, grid::UnstructuredGrid, ℓx, ℓy, ℓz) = @inbounds grid.λ[i]
@inline ηnode(i, j, k, grid::UnstructuredGrid, ℓx, ℓy, ℓz) = @inbounds grid.φ[i]

function nodes(grid::UnstructuredGrid, ℓx, ℓy, ℓz; reshape=false, with_halos=false, indices=(Colon(), Colon(), Colon()))
    λ = view(grid.λ, indices[1])
    φ = view(grid.φ, indices[1])
    z = znodes(grid, ℓx, ℓy, ℓz; with_halos, indices = indices[3])

    if reshape
        Nz = isnothing(z) ? 1 : length(z)
        λ = Base.reshape(λ, length(λ), 1, 1)
        φ = Base.reshape(φ, length(φ), 1, 1)
        z = isnothing(z) ? zeros(1, 1, 1) : Base.reshape(z, 1, 1, Nz)
    end

    return (λ, φ, z)
end

surface_kernel_parameters(grid::UnstructuredGrid) = KernelParameters(1:size(grid, 1), 1:1)
volume_kernel_parameters(grid::UnstructuredGrid)  = KernelParameters(1:size(grid, 1), 1:1, 1:size(grid, 3))

Base.summary(grid::UnstructuredGrid) = string(grid.Nx, "-cell UnstructuredGrid{", eltype(grid), "} on ", summary(architecture(grid)))
Base.summary(grid::UnstructuredGrid{<:Any, Bounded}) = string(grid.Nx, "-cell × ", grid.Nz, "-level UnstructuredGrid{", eltype(grid), "} on ", summary(architecture(grid)))

Base.show(io::IO, grid::UnstructuredGrid) = print(io, summary(grid))
