const AHCG = AbstractHorizontallyCurvilinearGrid

struct OrthogonalSphericalShellGrid{FT, TX, TY, TZ, Z, Map, CC, FC, CF, FF, Arch, FT2, SZ} <: AHCG{FT, TX, TY, TZ, Z, Arch, SZ}
      architecture :: Arch
         Nx :: Int
         Ny :: Int
         Nz :: Int
         Hx :: Int
         Hy :: Int
         Hz :: Int
         Lz :: FT2
       λᶜᶜᵃ :: CC
       λᶠᶜᵃ :: FC
       λᶜᶠᵃ :: CF
       λᶠᶠᵃ :: FF
       φᶜᶜᵃ :: CC
       φᶠᶜᵃ :: FC
       φᶜᶠᵃ :: CF
       φᶠᶠᵃ :: FF
          z :: Z
      Δxᶜᶜᵃ :: CC
      Δxᶠᶜᵃ :: FC
      Δxᶜᶠᵃ :: CF
      Δxᶠᶠᵃ :: FF
      Δyᶜᶜᵃ :: CC
      Δyᶠᶜᵃ :: FC
      Δyᶜᶠᵃ :: CF
      Δyᶠᶠᵃ :: FF
      Azᶜᶜᵃ :: CC
      Azᶠᶜᵃ :: FC
      Azᶜᶠᵃ :: CF
      Azᶠᶠᵃ :: FF
    Δx⁻¹ᶜᶜᵃ :: CC
    Δx⁻¹ᶠᶜᵃ :: FC
    Δx⁻¹ᶜᶠᵃ :: CF
    Δx⁻¹ᶠᶠᵃ :: FF
    Δy⁻¹ᶜᶜᵃ :: CC
    Δy⁻¹ᶠᶜᵃ :: FC
    Δy⁻¹ᶜᶠᵃ :: CF
    Δy⁻¹ᶠᶠᵃ :: FF
    Az⁻¹ᶜᶜᵃ :: CC
    Az⁻¹ᶠᶜᵃ :: FC
    Az⁻¹ᶜᶠᵃ :: CF
    Az⁻¹ᶠᶠᵃ :: FF
    cosθᶜᶜᵃ :: CC
    sinθᶜᶜᵃ :: CC
    radius :: FT2
    conformal_mapping :: Map
end

OrthogonalSphericalShellGrid{FT, TX, TY, TZ}(arch, Nx, Ny, Nz, Hx, Hy, Hz, args...) where {FT, TX, TY, TZ} =
    OrthogonalSphericalShellGrid{FT, TX, TY, TZ, typeof(GridSize(Nx, Ny, Nz, Hx, Hy, Hz))}(arch, Nx, Ny, Nz, Hx, Hy, Hz, args...)

function OrthogonalSphericalShellGrid{FT, TX, TY, TZ, SZ}(architecture::Arch,
                                                          Nx, Ny, Nz,
                                                          Hx, Hy, Hz,
                                                          Lz :: FT2,
                                                           λᶜᶜᵃ   :: CC,  λᶠᶜᵃ   :: FC,  λᶜᶠᵃ   :: CF,  λᶠᶠᵃ   :: FF,
                                                           φᶜᶜᵃ   :: CC,  φᶠᶜᵃ   :: FC,  φᶜᶠᵃ   :: CF,  φᶠᶠᵃ   :: FF, z :: Z,
                                                          Δxᶜᶜᵃ   :: CC, Δxᶠᶜᵃ   :: FC, Δxᶜᶠᵃ   :: CF, Δxᶠᶠᵃ   :: FF,
                                                          Δyᶜᶜᵃ   :: CC, Δyᶠᶜᵃ   :: FC, Δyᶜᶠᵃ   :: CF, Δyᶠᶠᵃ   :: FF,
                                                          Azᶜᶜᵃ   :: CC, Azᶠᶜᵃ   :: FC, Azᶜᶠᵃ   :: CF, Azᶠᶠᵃ   :: FF,
                                                          Δx⁻¹ᶜᶜᵃ :: CC, Δx⁻¹ᶠᶜᵃ :: FC, Δx⁻¹ᶜᶠᵃ :: CF, Δx⁻¹ᶠᶠᵃ :: FF,
                                                          Δy⁻¹ᶜᶜᵃ :: CC, Δy⁻¹ᶠᶜᵃ :: FC, Δy⁻¹ᶜᶠᵃ :: CF, Δy⁻¹ᶠᶠᵃ :: FF,
                                                          Az⁻¹ᶜᶜᵃ :: CC, Az⁻¹ᶠᶜᵃ :: FC, Az⁻¹ᶜᶠᵃ :: CF, Az⁻¹ᶠᶠᵃ :: FF,
                                                          cosθᶜᶜᵃ :: CC, sinθᶜᶜᵃ :: CC,
                                                          radius :: FT2,
                                                          conformal_mapping :: Map) where {SZ, TX, TY, TZ, FT, Z, Map,
                                                                                           CC, FC, CF, FF, Arch, FT2}
    return OrthogonalSphericalShellGrid{FT, TX, TY, TZ, Z, Map, CC, FC, CF, FF, Arch, FT2, SZ}(architecture,
                                                                                               Nx, Ny, Nz,
                                                                                               Hx, Hy, Hz,
                                                                                               Lz,
                                                                                                λᶜᶜᵃ,  λᶠᶜᵃ,  λᶜᶠᵃ,  λᶠᶠᵃ,
                                                                                                φᶜᶜᵃ,  φᶠᶜᵃ,  φᶜᶠᵃ,  φᶠᶠᵃ, z,
                                                                                               Δxᶜᶜᵃ, Δxᶠᶜᵃ, Δxᶜᶠᵃ, Δxᶠᶠᵃ,
                                                                                               Δyᶜᶜᵃ, Δyᶠᶜᵃ, Δyᶜᶠᵃ, Δyᶠᶠᵃ,
                                                                                               Azᶜᶜᵃ, Azᶠᶜᵃ, Azᶜᶠᵃ, Azᶠᶠᵃ,
                                                                                               Δx⁻¹ᶜᶜᵃ, Δx⁻¹ᶠᶜᵃ, Δx⁻¹ᶜᶠᵃ, Δx⁻¹ᶠᶠᵃ,
                                                                                               Δy⁻¹ᶜᶜᵃ, Δy⁻¹ᶠᶜᵃ, Δy⁻¹ᶜᶠᵃ, Δy⁻¹ᶠᶠᵃ,
                                                                                               Az⁻¹ᶜᶜᵃ, Az⁻¹ᶠᶜᵃ, Az⁻¹ᶜᶠᵃ, Az⁻¹ᶠᶠᵃ,
                                                                                               cosθᶜᶜᵃ, sinθᶜᶜᵃ,
                                                                                               radius,
                                                                                               conformal_mapping)
end

function OrthogonalSphericalShellGrid{FT, TX, TY, TZ, SZ}(architecture, Nx, Ny, Nz, Hx, Hy, Hz, Lz,
                                                           λᶜᶜᵃ,  λᶠᶜᵃ,  λᶜᶠᵃ,  λᶠᶠᵃ,
                                                           φᶜᶜᵃ,  φᶠᶜᵃ,  φᶜᶠᵃ,  φᶠᶠᵃ, z,
                                                          Δxᶜᶜᵃ, Δxᶠᶜᵃ, Δxᶜᶠᵃ, Δxᶠᶠᵃ,
                                                          Δyᶜᶜᵃ, Δyᶠᶜᵃ, Δyᶜᶠᵃ, Δyᶠᶠᵃ,
                                                          Azᶜᶜᵃ, Azᶠᶜᵃ, Azᶜᶠᵃ, Azᶠᶠᵃ,
                                                          radius, conformal_mapping) where {FT, TX, TY, TZ, SZ}

    metrics = (Δxᶜᶜᵃ, Δxᶠᶜᵃ, Δxᶜᶠᵃ, Δxᶠᶠᵃ,
               Δyᶜᶜᵃ, Δyᶠᶜᵃ, Δyᶜᶠᵃ, Δyᶠᶠᵃ,
               Azᶜᶜᵃ, Azᶠᶜᵃ, Azᶜᶠᵃ, Azᶠᶠᵃ)

    reciprocal_metrics = map(metric -> on_architecture(architecture, reciprocal_metric(on_architecture(CPU(), metric))), metrics)
    rotation = rotation_cosine_and_sine(φᶠᶠᵃ, Δxᶜᶠᵃ, Δyᶠᶜᵃ, Δxᶜᶜᵃ)
    rotation = map(r -> on_architecture(architecture, r), rotation)

    return OrthogonalSphericalShellGrid{FT, TX, TY, TZ, SZ}(architecture, Nx, Ny, Nz, Hx, Hy, Hz, Lz,
                                                            λᶜᶜᵃ,  λᶠᶜᵃ,  λᶜᶠᵃ,  λᶠᶠᵃ,
                                                            φᶜᶜᵃ,  φᶠᶜᵃ,  φᶜᶠᵃ,  φᶠᶠᵃ, z,
                                                            metrics..., reciprocal_metrics...,
                                                            rotation...,
                                                            radius, conformal_mapping)
end

OrthogonalSphericalShellGrid{TX, TY, TZ}(architecture, Nx, Ny, Nz, Hx, Hy, Hz, Lz::FT, args...) where {TX, TY, TZ, FT} =
    OrthogonalSphericalShellGrid{FT, TX, TY, TZ}(architecture, Nx, Ny, Nz, Hx, Hy, Hz, Lz, args...)

const OSSG = OrthogonalSphericalShellGrid
const ZRegOSSG = OrthogonalSphericalShellGrid{<:Any, <:Any, <:Any, <:Any, <:RegularVerticalCoordinate}
const ZRegOrthogonalSphericalShellGrid = ZRegOSSG

@inline x_domain(grid::OSSG) = extrema(parent(grid.λᶠᶠᵃ))
@inline y_domain(grid::OSSG) = extrema(parent(grid.φᶠᶠᵃ))

# convenience constructor for OSSG without any conformal_mapping properties
OrthogonalSphericalShellGrid(architecture, Nx, Ny, Nz, Hx, Hy, Hz, Lz,
                              λᶜᶜᵃ,  λᶠᶜᵃ,  λᶜᶠᵃ,  λᶠᶠᵃ,
                              φᶜᶜᵃ,  φᶠᶜᵃ,  φᶜᶠᵃ,  φᶠᶠᵃ, z,
                             Δxᶜᶜᵃ, Δxᶠᶜᵃ, Δxᶜᶠᵃ, Δxᶠᶠᵃ,
                             Δyᶜᶜᵃ, Δyᶠᶜᵃ, Δyᶜᶠᵃ, Δyᶠᶠᵃ,
                             Azᶜᶜᵃ, Azᶠᶜᵃ, Azᶜᶠᵃ, Azᶠᶠᵃ, radius) =
    OrthogonalSphericalShellGrid(architecture, Nx, Ny, Nz, Hx, Hy, Hz, Lz,
                                  λᶜᶜᵃ,  λᶠᶜᵃ,  λᶜᶠᵃ,  λᶠᶠᵃ,
                                  φᶜᶜᵃ,  φᶠᶜᵃ,  φᶜᶠᵃ,  φᶠᶠᵃ, z,
                                 Δxᶜᶜᵃ, Δxᶠᶜᵃ, Δxᶜᶠᵃ, Δxᶠᶠᵃ,
                                 Δyᶜᶜᵃ, Δyᶠᶜᵃ, Δyᶜᶠᵃ, Δyᶠᶠᵃ,
                                 Azᶜᶜᵃ, Azᶠᶜᵃ, Azᶜᶠᵃ, Azᶠᶠᵃ, radius, nothing)

"""
$(TYPEDSIGNATURES)

Fill the `x`-halo regions of the `metric` that lives on locations `ℓx`, `ℓy`, with halo size `Hx`, `Hy`, and topology
`tx`, `ty`.
"""
function fill_metric_halo_regions_x!(metric, ℓx, ℓy, tx::FaceExtendedTopology, ty, Nx, Ny, Hx, Hy)
    # = N+1 for ::FaceExtendedTopology or N otherwise
    Nx⁺ = length(ℓx, tx, Nx)
    Ny⁺ = length(ℓy, ty, Ny)

    @inbounds begin
        for j in 1:Ny⁺
            # fill west halos
            for i in 0:-1:-Hx+1
                metric[i, j] = metric[i+1, j]
            end
            # fill east halos
            for i in Nx⁺+1:Nx⁺+Hx
                metric[i, j] = metric[i-1, j]
            end
        end
    end

    return nothing
end

function fill_metric_halo_regions_x!(metric, ℓx, ℓy, tx::AbstractTopology, ty, Nx, Ny, Hx, Hy)
    # = N+1 for ::FaceExtendedTopology or N otherwise
    Nx⁺ = length(ℓx, tx, Nx)
    Ny⁺ = length(ℓy, ty, Ny)

    @inbounds begin
        for j in 1:Ny⁺
            # fill west halos
            for i in 0:-1:-Hx+1
                metric[i, j] = metric[Nx+i, j]
            end
            # fill east halos
            for i in Nx⁺+1:Nx⁺+Hx
                metric[i, j] = metric[i-Nx, j]
            end
        end
    end

    return nothing
end

"""
$(TYPEDSIGNATURES)

Fill the `y`-halo regions of the `metric` that lives on locations `ℓx`, `ℓy`, with halo size `Hx`, `Hy`, and topology
`tx`, `ty`.
"""
function fill_metric_halo_regions_y!(metric, ℓx, ℓy, tx, ty::FaceExtendedTopology, Nx, Ny, Hx, Hy)
    # = N+1 for ::FaceExtendedTopology or N otherwise
    Nx⁺ = length(ℓx, tx, Nx)
    Ny⁺ = length(ℓy, ty, Ny)

    @inbounds begin
        for i in 1:Nx⁺
            # fill south halos
            for j in 0:-1:-Hy+1
                metric[i, j] = metric[i, j+1]
            end
            # fill north halos
            for j in Ny⁺+1:Ny⁺+Hy
                metric[i, j] = metric[i, j-1]
            end
        end
    end

    return nothing
end

function fill_metric_halo_regions_y!(metric, ℓx, ℓy, tx, ty::AbstractTopology, Nx, Ny, Hx, Hy)
    # = N+1 for ::FaceExtendedTopology or N otherwise
    Nx⁺ = length(ℓx, tx, Nx)
    Ny⁺ = length(ℓy, ty, Ny)

    @inbounds begin
        for i in 1:Nx⁺
            # fill south halos
            for j in 0:-1:-Hy+1
                metric[i, j] = metric[i, Ny+j]
            end
            # fill north halos
            for j in Ny⁺+1:Ny⁺+Hy
                metric[i, j] = metric[i, j-Ny]
            end
        end
    end

    return nothing
end

"""
$(TYPEDSIGNATURES)

Fill the corner halo regions of the `metric`  that lives on locations `ℓx`, `ℓy`, and with halo size `Hx`, `Hy`. We
choose to fill with the average of the neighboring metric in the halo regions. Thus this requires that the metric in the
`x`- and `y`-halo regions have already been filled.
"""
function fill_metric_halo_corner_regions!(metric, ℓx, ℓy, tx, ty, Nx, Ny, Hx, Hy)
    # = N+1 for ::FaceExtendedTopology or N otherwise
    Nx⁺ = length(ℓx, tx, Nx)
    Ny⁺ = length(ℓy, ty, Ny)

    @inbounds begin
        for j in 0:-1:-Hy+1, i in 0:-1:-Hx+1
            metric[i, j] = (metric[i+1, j] + metric[i, j+1]) / 2
        end
        for j in Ny⁺+1:Ny⁺+Hy, i in 0:-1:-Hx+1
            metric[i, j] = (metric[i+1, j] + metric[i, j-1]) / 2
        end
        for j in 0:-1:-Hy+1, i in Nx⁺+1:Nx⁺+Hx
            metric[i, j] = (metric[i-1, j] + metric[i, j+1]) / 2
        end
        for j in Ny⁺+1:Ny⁺+Hy, i in Nx⁺+1:Nx⁺+Hx
            metric[i, j] = (metric[i-1, j] + metric[i, j-1]) / 2
        end
    end

    return nothing
end

function fill_metric_halo_regions!(grid)
    Nx, Ny, _ = size(grid)
    Hx, Hy, _ = halo_size(grid)
    TX, TY, _ = topology(grid)

    Δxᶜᶜᵃ, Δxᶠᶜᵃ, Δxᶜᶠᵃ, Δxᶠᶠᵃ = grid.Δxᶜᶜᵃ, grid.Δxᶠᶜᵃ, grid.Δxᶜᶠᵃ, grid.Δxᶠᶠᵃ
    Δyᶜᶜᵃ, Δyᶜᶠᵃ, Δyᶠᶜᵃ, Δyᶠᶠᵃ = grid.Δyᶜᶜᵃ, grid.Δyᶜᶠᵃ, grid.Δyᶠᶜᵃ, grid.Δyᶠᶠᵃ
    Azᶜᶜᵃ, Azᶠᶜᵃ, Azᶜᶠᵃ, Azᶠᶠᵃ = grid.Azᶜᶜᵃ, grid.Azᶠᶜᵃ, grid.Azᶜᶠᵃ, grid.Azᶠᶠᵃ

    metric_arrays = (Δxᶜᶜᵃ,  Δxᶠᶜᵃ,  Δxᶜᶠᵃ,  Δxᶠᶠᵃ, Δyᶜᶜᵃ,  Δyᶜᶠᵃ,  Δyᶠᶜᵃ,  Δyᶠᶠᵃ, Azᶜᶜᵃ,  Azᶠᶜᵃ,  Azᶜᶠᵃ,  Azᶠᶠᵃ)
    LXs           = (Center, Face,   Center, Face,  Center, Center, Face,   Face,  Center, Face,   Center, Face)
    LYs           = (Center, Center, Face,   Face,  Center, Face,   Center, Face,  Center, Center, Face,   Face)

    for (metric, LX, LY) in zip(metric_arrays, LXs, LYs)
        fill_metric_halo_regions_x!(metric, LX(), LY(), TX(), TY(), Nx, Ny, Hx, Hy)
        fill_metric_halo_regions_y!(metric, LX(), LY(), TX(), TY(), Nx, Ny, Hx, Hy)
        fill_metric_halo_corner_regions!(metric, LX(), LY(), TX(), TY(), Nx, Ny, Hx, Hy)
    end

    return nothing
end

#####
##### Rotation between the grid's intrinsic frame and the geographic frame
#####

# The rotation angle θ at cell centers, from the latitude differences across the cell:
#
#   R cos θ = ∂φ/∂y,   R sin θ = - ∂φ/∂x,
#
# each averaged over the two cell faces. Faces with zero length are skipped.
@inline function rotation_cosine_and_sine(i, j, φᶠᶠᵃ, Δxᶜᶠᵃ, Δyᶠᶜᵃ)
    FT = eltype(φᶠᶠᵃ)

    φ⁺⁺ = φᶠᶠᵃ[i+1, j+1]
    φ⁺⁻ = φᶠᶠᵃ[i+1, j]
    φ⁻⁺ = φᶠᶠᵃ[i,   j+1]
    φ⁻⁻ = φᶠᶠᵃ[i,   j]

    Δy⁺ = Δyᶠᶜᵃ[i+1, j]
    Δy⁻ = Δyᶠᶜᵃ[i,   j]
    Δx⁺ = Δxᶜᶠᵃ[i,   j+1]
    Δx⁻ = Δxᶜᶠᵃ[i,   j]

    Rcosθ₁ = ifelse(iszero(Δy⁺), zero(FT), deg2rad(φ⁺⁺ - φ⁺⁻) / Δy⁺)
    Rcosθ₂ = ifelse(iszero(Δy⁻), zero(FT), deg2rad(φ⁻⁺ - φ⁻⁻) / Δy⁻)
    Rsinθ₁ = ifelse(iszero(Δx⁺), zero(FT), deg2rad(φ⁺⁺ - φ⁻⁺) / Δx⁺)
    Rsinθ₂ = ifelse(iszero(Δx⁻), zero(FT), deg2rad(φ⁺⁻ - φ⁻⁻) / Δx⁻)

    Rcosθ =   (Rcosθ₁ + Rcosθ₂) / 2
    Rsinθ = - (Rsinθ₁ + Rsinθ₂) / 2

    # A degenerate cell (R = 0) is left unrotated, as `atan(0, 0) = 0`
    R = sqrt(Rcosθ^2 + Rsinθ^2)
    cosθ = ifelse(iszero(R), one(FT), Rcosθ / R)
    sinθ = ifelse(iszero(R), zero(FT), Rsinθ / R)

    return cosθ, sinθ
end

"""
    rotation_cosine_and_sine(φᶠᶠᵃ, Δxᶜᶠᵃ, Δyᶠᶜᵃ, template)

Return `cos θ` and `sin θ` at cell centers, where `θ` is the angle that rotates the grid's
intrinsic frame onto the geographic frame, as arrays shaped like `template`.
Cells whose stencil runs past the last face are given the values of the nearest cell
whose stencil fits.
"""
function rotation_cosine_and_sine(φᶠᶠᵃ, Δxᶜᶠᵃ, Δyᶠᶜᵃ, template)
    φᶠᶠᵃ   = on_architecture(CPU(), φᶠᶠᵃ)
    Δxᶜᶠᵃ  = on_architecture(CPU(), Δxᶜᶠᵃ)
    Δyᶠᶜᵃ  = on_architecture(CPU(), Δyᶠᶜᵃ)
    cosθᶜᶜᵃ = copy(on_architecture(CPU(), template))
    sinθᶜᶜᵃ = copy(on_architecture(CPU(), template))

    ilast = min(last(axes(φᶠᶠᵃ, 1)), last(axes(Δyᶠᶜᵃ, 1))) - 1
    jlast = min(last(axes(φᶠᶠᵃ, 2)), last(axes(Δxᶜᶠᵃ, 2))) - 1

    for j in axes(cosθᶜᶜᵃ, 2), i in axes(cosθᶜᶜᵃ, 1)
        i′ = min(i, ilast)
        j′ = min(j, jlast)
        cosθᶜᶜᵃ[i, j], sinθᶜᶜᵃ[i, j] = rotation_cosine_and_sine(i′, j′, φᶠᶠᵃ, Δxᶜᶠᵃ, Δyᶠᶜᵃ)
    end

    return cosθᶜᶜᵃ, sinθᶜᶜᵃ
end

"""
    update_rotation!(grid::OrthogonalSphericalShellGrid)

Recompute `grid.cosθᶜᶜᵃ` and `grid.sinθᶜᶜᵃ` from the grid's coordinates and metrics.
Call this after changing `grid.φᶠᶠᵃ`, `grid.Δxᶜᶠᵃ` or `grid.Δyᶠᶜᵃ` in place.
"""
function update_rotation!(grid::OrthogonalSphericalShellGrid)
    cosθᶜᶜᵃ, sinθᶜᶜᵃ = rotation_cosine_and_sine(grid.φᶠᶠᵃ, grid.Δxᶜᶠᵃ, grid.Δyᶠᶜᵃ, grid.cosθᶜᶜᵃ)
    copyto!(parent(grid.cosθᶜᶜᵃ), parent(cosθᶜᶜᵃ))
    copyto!(parent(grid.sinθᶜᶜᵃ), parent(sinθᶜᶜᵃ))
    return nothing
end

function Architectures.on_architecture(arch::AbstractSerialArchitecture, grid::OrthogonalSphericalShellGrid)
    coordinates = (:λᶜᶜᵃ,
                   :λᶠᶜᵃ,
                   :λᶜᶠᵃ,
                   :λᶠᶠᵃ,
                   :φᶜᶜᵃ,
                   :φᶠᶜᵃ,
                   :φᶜᶠᵃ,
                   :φᶠᶠᵃ,
                   :z)

    grid_spacings = (:Δxᶜᶜᵃ,
                     :Δxᶠᶜᵃ,
                     :Δxᶜᶠᵃ,
                     :Δxᶠᶠᵃ,
                     :Δyᶜᶜᵃ,
                     :Δyᶠᶜᵃ,
                     :Δyᶜᶠᵃ,
                     :Δyᶠᶠᵃ)

    horizontal_areas = (:Azᶜᶜᵃ,
                        :Azᶠᶜᵃ,
                        :Azᶜᶠᵃ,
                        :Azᶠᶠᵃ)

    coordinate_data = Tuple(on_architecture(arch, getproperty(grid, name)) for name in coordinates)
    grid_spacing_data = Tuple(on_architecture(arch, getproperty(grid, name)) for name in grid_spacings)
    horizontal_area_data = Tuple(on_architecture(arch, getproperty(grid, name)) for name in horizontal_areas)
    conformal_mapping = on_architecture(arch, grid.conformal_mapping)

    TX, TY, TZ = topology(grid)

    new_grid = OrthogonalSphericalShellGrid{TX, TY, TZ}(arch,
                                                        grid.Nx, grid.Ny, grid.Nz,
                                                        grid.Hx, grid.Hy, grid.Hz,
                                                        grid.Lz,
                                                        coordinate_data...,
                                                        grid_spacing_data...,
                                                        horizontal_area_data...,
                                                        grid.radius,
                                                        conformal_mapping)

    return new_grid
end

function Adapt.adapt_structure(to, grid::OrthogonalSphericalShellGrid{FT, TX, TY, TZ}) where {FT, TX, TY, TZ}
    return OrthogonalSphericalShellGrid{unwrapped_eltype(FT), TX, TY, TZ, Nothing}(nothing,
           grid.Nx, grid.Ny, grid.Nz,
           grid.Hx, grid.Hy, grid.Hz,
           Adapt.adapt(to, grid.Lz),
           Adapt.adapt(to, grid.λᶜᶜᵃ), Adapt.adapt(to, grid.λᶠᶜᵃ), Adapt.adapt(to, grid.λᶜᶠᵃ), Adapt.adapt(to, grid.λᶠᶠᵃ),
           Adapt.adapt(to, grid.φᶜᶜᵃ), Adapt.adapt(to, grid.φᶠᶜᵃ), Adapt.adapt(to, grid.φᶜᶠᵃ), Adapt.adapt(to, grid.φᶠᶠᵃ),
           Adapt.adapt(to, grid.z),
           Adapt.adapt(to, grid.Δxᶜᶜᵃ), Adapt.adapt(to, grid.Δxᶠᶜᵃ), Adapt.adapt(to, grid.Δxᶜᶠᵃ), Adapt.adapt(to, grid.Δxᶠᶠᵃ),
           Adapt.adapt(to, grid.Δyᶜᶜᵃ), Adapt.adapt(to, grid.Δyᶠᶜᵃ), Adapt.adapt(to, grid.Δyᶜᶠᵃ), Adapt.adapt(to, grid.Δyᶠᶠᵃ),
           Adapt.adapt(to, grid.Azᶜᶜᵃ), Adapt.adapt(to, grid.Azᶠᶜᵃ), Adapt.adapt(to, grid.Azᶜᶠᵃ), Adapt.adapt(to, grid.Azᶠᶠᵃ),
           Adapt.adapt(to, grid.Δx⁻¹ᶜᶜᵃ), Adapt.adapt(to, grid.Δx⁻¹ᶠᶜᵃ), Adapt.adapt(to, grid.Δx⁻¹ᶜᶠᵃ), Adapt.adapt(to, grid.Δx⁻¹ᶠᶠᵃ),
           Adapt.adapt(to, grid.Δy⁻¹ᶜᶜᵃ), Adapt.adapt(to, grid.Δy⁻¹ᶠᶜᵃ), Adapt.adapt(to, grid.Δy⁻¹ᶜᶠᵃ), Adapt.adapt(to, grid.Δy⁻¹ᶠᶠᵃ),
           Adapt.adapt(to, grid.Az⁻¹ᶜᶜᵃ), Adapt.adapt(to, grid.Az⁻¹ᶠᶜᵃ), Adapt.adapt(to, grid.Az⁻¹ᶜᶠᵃ), Adapt.adapt(to, grid.Az⁻¹ᶠᶠᵃ),
           Adapt.adapt(to, grid.cosθᶜᶜᵃ), Adapt.adapt(to, grid.sinθᶜᶜᵃ),
           Adapt.adapt(to, grid.radius),
           Adapt.adapt(to, grid.conformal_mapping))
end

function Base.summary(grid::OrthogonalSphericalShellGrid)
    FT = eltype(grid)
    nTX, nTY, nTZ = map(prettysummary, topology(grid))
    return string(size_summary(grid),
                  " $(grid_name(grid)){$FT, $nTX, $nTY, $nTZ} on ", summary(architecture(grid)),
                  " with ", size_summary(halo_size(grid)), " halo")
end

function new_metric(FT, arch, (LX, LY), topo, (Nx, Ny), (Hx, Hy))
    # boost horizontal metrics by 2?
    Nx′ = Nx + 2
    Ny′ = Ny + 2
    Hx′ = Hx + 2
    Hy′ = Hy + 2
    metric = new_data(FT, arch, (LX, LY), topo, (Nx′, Ny′), (Hx′, Hy′))
    return metric
end

"""
$(SIGNATURES)

Return an OrthogonalSphericalShellGrid with empty horizontal metrics.
"""
function OrthogonalSphericalShellGrid(arch::AbstractArchitecture = CPU(),
                                      FT::DataType = Oceananigans.defaults.FloatType;
                                      size,
                                      z,
                                      radius = Oceananigans.defaults.planet_radius,
                                      conformal_mapping = nothing,
                                      halo = (3, 3, 3), # TODO: support Flat directions
                                      topology = (Bounded, Bounded, Bounded))

    topology = validate_topology(topology)
    h_size = size[1:2]
    h_topo = topology[1:2]
    h_halo = halo[1:2]

     λᶜᶜᵃ = new_metric(FT, arch, (Center, Center), h_topo, h_size, h_halo)
     λᶠᶜᵃ = new_metric(FT, arch, (Face,   Center), h_topo, h_size, h_halo)
     λᶜᶠᵃ = new_metric(FT, arch, (Center, Face),   h_topo, h_size, h_halo)
     λᶠᶠᵃ = new_metric(FT, arch, (Face,   Face),   h_topo, h_size, h_halo)

     φᶜᶜᵃ = new_metric(FT, arch, (Center, Center), h_topo, h_size, h_halo)
     φᶠᶜᵃ = new_metric(FT, arch, (Face,   Center), h_topo, h_size, h_halo)
     φᶜᶠᵃ = new_metric(FT, arch, (Center, Face),   h_topo, h_size, h_halo)
     φᶠᶠᵃ = new_metric(FT, arch, (Face,   Face),   h_topo, h_size, h_halo)

    Δxᶜᶜᵃ = new_metric(FT, arch, (Center, Center), h_topo, h_size, h_halo)
    Δxᶠᶜᵃ = new_metric(FT, arch, (Face,   Center), h_topo, h_size, h_halo)
    Δxᶜᶠᵃ = new_metric(FT, arch, (Center, Face),   h_topo, h_size, h_halo)
    Δxᶠᶠᵃ = new_metric(FT, arch, (Face,   Face),   h_topo, h_size, h_halo)

    Δyᶜᶜᵃ = new_metric(FT, arch, (Center, Center), h_topo, h_size, h_halo)
    Δyᶠᶜᵃ = new_metric(FT, arch, (Face,   Center), h_topo, h_size, h_halo)
    Δyᶜᶠᵃ = new_metric(FT, arch, (Center, Face),   h_topo, h_size, h_halo)
    Δyᶠᶠᵃ = new_metric(FT, arch, (Face,   Face),   h_topo, h_size, h_halo)

    Azᶜᶜᵃ = new_metric(FT, arch, (Center, Center), h_topo, h_size, h_halo)
    Azᶠᶜᵃ = new_metric(FT, arch, (Face,   Center), h_topo, h_size, h_halo)
    Azᶜᶠᵃ = new_metric(FT, arch, (Center, Face),   h_topo, h_size, h_halo)
    Azᶠᶠᵃ = new_metric(FT, arch, (Face,   Face),   h_topo, h_size, h_halo)

    Lz, z = generate_coordinate(FT, topology, size, halo, z, :z, 3, arch)

    coordinate_arrays = (λᶜᶜᵃ, λᶠᶜᵃ, λᶜᶠᵃ, λᶠᶠᵃ,
                         φᶜᶜᵃ, φᶠᶜᵃ, φᶜᶠᵃ, φᶠᶠᵃ,
                         z)

    metric_arrays = (Δxᶜᶜᵃ, Δxᶠᶜᵃ, Δxᶜᶠᵃ, Δxᶠᶠᵃ,
                     Δyᶜᶜᵃ, Δyᶠᶜᵃ, Δyᶜᶠᵃ, Δyᶠᶠᵃ,
                     Azᶜᶜᵃ, Azᶠᶜᵃ, Azᶜᶠᵃ, Azᶠᶠᵃ)

    Nx, Ny, Nz = size
    Hx, Hy, Hz = halo
    TX, TY, TZ = topology

    grid = OrthogonalSphericalShellGrid{TX, TY, TZ}(arch, Nx, Ny, Nz, Hx, Hy, Hz,
                                                    convert(FT, Lz),
                                                    coordinate_arrays...,
                                                    metric_arrays...,
                                                    convert(FT, radius),
                                                    conformal_mapping)

    return grid
end

"""
$(TYPEDSIGNATURES)

Return the latitude-longitude coordinates of the center of the shell `(λ_center, φ_center)` and also the longitudinal
and latitudinal extend of the shell `(extent_λ, extent_φ)`.
"""
function get_center_and_extents_of_shell(grid::OSSG)
    Nx, Ny, _ = size(grid)

    # find the indices that correspond to the center of the shell
    # ÷ ensures that expressions below work for both odd and even
    i_center = Nx÷2 + 1
    j_center = Ny÷2 + 1

    ℓx = if mod(Nx, 2) == 0
        Face()
    else
        Center()
    end

    ℓy = if mod(Ny, 2) == 0
        Face()
    else
        Center()
    end

    # latitude and longitudes of the shell's center
    λ_center = @allowscalar λnode(i_center, j_center, 1, grid, ℓx, ℓy, Center())
    φ_center = @allowscalar φnode(i_center, j_center, 1, grid, ℓx, ℓy, Center())

    # the Δλ, Δφ are approximate if ξ, η are not symmetric about 0
    extent_λ = if mod(Ny, 2) == 0
        @allowscalar maximum(rad2deg.(sum(grid.Δxᶜᶠᵃ[1:Nx, :], dims=1))) / grid.radius
    else
        @allowscalar maximum(rad2deg.(sum(grid.Δxᶜᶜᵃ[1:Nx, :], dims=1))) / grid.radius
    end

    extent_φ = if mod(Nx, 2) == 0
        @allowscalar maximum(rad2deg.(sum(grid.Δyᶠᶜᵃ[:, 1:Ny], dims=2))) / grid.radius
    else
        @allowscalar maximum(rad2deg.(sum(grid.Δyᶠᶜᵃ[:, 1:Ny], dims=2))) / grid.radius
    end

    return (λ_center, φ_center), (extent_λ, extent_φ)
end

function center_line_summary(grid::OrthogonalSphericalShellGrid)
    (λ_center, φ_center), _ = get_center_and_extents_of_shell(grid)
    λ_center = round(λ_center, digits=4)
    φ_center = round(φ_center, digits=4)
    λ_center = ifelse(λ_center ≈ 0, 0, λ_center)
    φ_center = ifelse(φ_center ≈ 0, 0, φ_center)
    if φ_center ≈ 90
        return "centered at: North Pole, (λ, φ) = (" * prettysummary(λ_center) * ", " * prettysummary(φ_center) * ")"
    elseif φ_center ≈ -90
        return "centered at: South Pole, (λ, φ) = (" * prettysummary(λ_center) * ", " * prettysummary(φ_center) * ")"
    else
        return "centered at (λ, φ) = (" * prettysummary(λ_center) * ", " * prettysummary(φ_center) * ")"
    end
end

function Base.show(io::IO, grid::OrthogonalSphericalShellGrid, withsummary=true)
    TX, TY, TZ = topology(grid)
    Nx, Ny, Nz = size(grid)

    Nx_face, Ny_face = total_length(Face(), TX(), Nx, 0), total_length(Face(), TY(), Ny, 0)

    Ωz = domain(topology(grid, 3)(), Nz, grid.z.cᵃᵃᶠ)

    _, (extent_λ, extent_φ) = get_center_and_extents_of_shell(grid)

    center_str = center_line_summary(grid)

    λ_summary = "$(prettysummary(TX))  extent $(prettysummary(extent_λ)) degrees"
    φ_summary = "$(prettysummary(TY))  extent $(prettysummary(extent_φ)) degrees"
    z_summary = domain_summary(TZ(), "z", Ωz)

    longest = max(length(λ_summary), length(φ_summary), length(z_summary))

    padding_λ = length(λ_summary) < longest ? " "^(longest - length(λ_summary)) : ""
    padding_φ = length(φ_summary) < longest ? " "^(longest - length(φ_summary)) : ""

    λ_summary = "longitude: $(prettysummary(TX))  extent $(prettysummary(extent_λ)) degrees" * padding_λ * " " *
                coordinate_summary(TX, rad2deg.(grid.Δxᶠᶠᵃ[1:Nx_face, 1:Ny_face] ./ grid.radius), "λ")

    φ_summary = "latitude:  $(prettysummary(TY))  extent $(prettysummary(extent_φ)) degrees" * padding_φ * " " *
                coordinate_summary(TY, rad2deg.(grid.Δyᶠᶠᵃ[1:Nx_face, 1:Ny_face] ./ grid.radius), "φ")

    z_summary = "z:         " * dimension_summary(TZ(), "z", Ωz, grid.z, longest - length(z_summary))

    if withsummary
        print(io, summary(grid), "\n")
    end

    return print(io, "├── ", center_str, "\n",
                     "├── ", λ_summary, "\n",
                     "├── ", φ_summary, "\n",
                     "└── ", z_summary)
end

function nodes(grid::OSSG, ℓx, ℓy, ℓz; reshape=false, with_halos=false, indices=(Colon(), Colon(), Colon()))
    λ = λnodes(grid, ℓx, ℓy, ℓz; with_halos, indices = indices[1:2])
    φ = φnodes(grid, ℓx, ℓy, ℓz; with_halos, indices = indices[1:2])
    z = znodes(grid, ℓx, ℓy, ℓz; with_halos, indices = indices[3])

    if reshape
        # λ and φ are 2D arrays
        N = (size(λ)..., size(z)...)
        λ = Base.reshape(λ, N[1], N[2], 1)
        φ = Base.reshape(φ, N[1], N[2], 1)
        z = Base.reshape(z, 1, 1, N[3])
    end

    return (λ, φ, z)
end

@inline λnodes(grid::OSSG, ℓx::F, ℓy::F; with_halos=false, indices=(Colon(), Colon())) =
    view(_property(grid.λᶠᶠᵃ, ℓx, ℓy, topology(grid, 1), topology(grid, 2), grid.Nx, grid.Ny, grid.Hx, grid.Hy, with_halos), indices...)

@inline λnodes(grid::OSSG, ℓx::F, ℓy::C; with_halos=false, indices=(Colon(), Colon())) =
    view(_property(grid.λᶠᶜᵃ, ℓx, ℓy, topology(grid, 1), topology(grid, 2), grid.Nx, grid.Ny, grid.Hx, grid.Hy, with_halos), indices...)

@inline λnodes(grid::OSSG, ℓx::C, ℓy::F; with_halos=false, indices=(Colon(), Colon())) =
    view(_property(grid.λᶜᶠᵃ, ℓx, ℓy, topology(grid, 1), topology(grid, 2), grid.Nx, grid.Ny, grid.Hx, grid.Hy, with_halos), indices...)

@inline λnodes(grid::OSSG, ℓx::C, ℓy::C; with_halos=false, indices=(Colon(), Colon())) =
    view(_property(grid.λᶜᶜᵃ, ℓx, ℓy, topology(grid, 1), topology(grid, 2), grid.Nx, grid.Ny, grid.Hx, grid.Hy, with_halos), indices...)

@inline φnodes(grid::OSSG, ℓx::F, ℓy::F; with_halos=false, indices=(Colon(), Colon())) =
    view(_property(grid.φᶠᶠᵃ, ℓx, ℓy, topology(grid, 1), topology(grid, 2), grid.Nx, grid.Ny, grid.Hx, grid.Hy, with_halos), indices...)

@inline φnodes(grid::OSSG, ℓx::F, ℓy::C; with_halos=false, indices=(Colon(), Colon())) =
    view(_property(grid.φᶠᶜᵃ, ℓx, ℓy, topology(grid, 1), topology(grid, 2), grid.Nx, grid.Ny, grid.Hx, grid.Hy, with_halos), indices...)

@inline φnodes(grid::OSSG, ℓx::C, ℓy::F; with_halos=false, indices=(Colon(), Colon())) =
    view(_property(grid.φᶜᶠᵃ, ℓx, ℓy, topology(grid, 1), topology(grid, 2), grid.Nx, grid.Ny, grid.Hx, grid.Hy, with_halos), indices...)

@inline φnodes(grid::OSSG, ℓx::C, ℓy::C; with_halos=false, indices=(Colon(), Colon())) =
    view(_property(grid.φᶜᶜᵃ, ℓx, ℓy, topology(grid, 1), topology(grid, 2), grid.Nx, grid.Ny, grid.Hx, grid.Hy, with_halos), indices...)

@inline xnodes(grid::OSSG, ℓx, ℓy; with_halos=false, indices=(Colon(), Colon())) =
    grid.radius * deg2rad.(λnodes(grid, ℓx, ℓy; with_halos, indices)) .* hack_cosd.(φnodes(grid, ℓx, ℓy; with_halos, indices))

@inline ynodes(grid::OSSG, ℓx, ℓy; with_halos=false, indices=(Colon(), Colon())) = grid.radius * deg2rad.(φnodes(grid, ℓx, ℓy; with_halos, indices))

# convenience
@inline λnodes(grid::OSSG, ℓx, ℓy, ℓz; with_halos=false, indices=(Colon(), Colon())) = λnodes(grid, ℓx, ℓy; with_halos, indices)
@inline φnodes(grid::OSSG, ℓx, ℓy, ℓz; with_halos=false, indices=(Colon(), Colon())) = φnodes(grid, ℓx, ℓy; with_halos, indices)
@inline xnodes(grid::OSSG, ℓx, ℓy, ℓz; with_halos=false, indices=(Colon(), Colon())) = xnodes(grid, ℓx, ℓy; with_halos, indices)
@inline ynodes(grid::OSSG, ℓx, ℓy, ℓz; with_halos=false, indices=(Colon(), Colon())) = ynodes(grid, ℓx, ℓy; with_halos, indices)

@inline λnode(i, j, grid::OSSG, ::Center, ::Center) = @inbounds grid.λᶜᶜᵃ[i, j]
@inline λnode(i, j, grid::OSSG, ::Face  , ::Center) = @inbounds grid.λᶠᶜᵃ[i, j]
@inline λnode(i, j, grid::OSSG, ::Center, ::Face  ) = @inbounds grid.λᶜᶠᵃ[i, j]
@inline λnode(i, j, grid::OSSG, ::Face  , ::Face  ) = @inbounds grid.λᶠᶠᵃ[i, j]

@inline φnode(i, j, grid::OSSG, ::Center, ::Center) = @inbounds grid.φᶜᶜᵃ[i, j]
@inline φnode(i, j, grid::OSSG, ::Face  , ::Center) = @inbounds grid.φᶠᶜᵃ[i, j]
@inline φnode(i, j, grid::OSSG, ::Center, ::Face  ) = @inbounds grid.φᶜᶠᵃ[i, j]
@inline φnode(i, j, grid::OSSG, ::Face  , ::Face  ) = @inbounds grid.φᶠᶠᵃ[i, j]

@inline xnode(i, j, grid::OSSG, ℓx, ℓy) = grid.radius * deg2rad(λnode(i, j, grid, ℓx, ℓy)) * hack_cosd((φnode(i, j, grid, ℓx, ℓy)))
@inline ynode(i, j, grid::OSSG, ℓx, ℓy) = grid.radius * deg2rad(φnode(i, j, grid, ℓx, ℓy))

# convenience
@inline λnode(i, j, k, grid::OSSG, ℓx, ℓy, ℓz) = λnode(i, j, grid, ℓx, ℓy)
@inline φnode(i, j, k, grid::OSSG, ℓx, ℓy, ℓz) = φnode(i, j, grid, ℓx, ℓy)
@inline xnode(i, j, k, grid::OSSG, ℓx, ℓy, ℓz) = xnode(i, j, grid, ℓx, ℓy)
@inline ynode(i, j, k, grid::OSSG, ℓx, ℓy, ℓz) = ynode(i, j, grid, ℓx, ℓy)

# Definitions for node
@inline ξnode(i, j, k, grid::OSSG, ℓx, ℓy, ℓz) = λnode(i, j, grid, ℓx, ℓy)
@inline ηnode(i, j, k, grid::OSSG, ℓx, ℓy, ℓz) = φnode(i, j, grid, ℓx, ℓy)

ξname(::OSSG) = :λ
ηname(::OSSG) = :φ
rname(::OSSG) = :z

#####
##### Grid spacings in x, y, z (in meters)
#####

@inline xspacings(grid::OSSG, ℓx, ℓy) = xspacings(grid, ℓx, ℓy, nothing)
@inline yspacings(grid::OSSG, ℓx, ℓy) = yspacings(grid, ℓx, ℓy, nothing)

@inline λspacings(grid::OSSG, ℓx, ℓy) = λspacings(grid, ℓx, ℓy, nothing)
@inline φspacings(grid::OSSG, ℓx, ℓy) = φspacings(grid, ℓx, ℓy, nothing)
