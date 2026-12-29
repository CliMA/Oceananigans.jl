using Oceananigans.Grids: halo_size,
                          size_summary,
                          topology,
                          grid_name,
                          nodes,
                          validate_topology
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: SplitExplicitFreeSurfaces,
                                                                                  FixedSubstepNumber, ConnectedTopology
using Oceananigans.MultiRegion: MultiRegionGrids, multiregion_split_explicit_halos, augmented_kernel_size,
                                augmented_kernel_offsets
using Oceananigans.OrthogonalSphericalShellGrids: ConformalCubedSpherePanelGrid, CubedSphereConformalMapping,
                                                  non_uniform_conformal_mapping_coordinates, compute_corner_cosines!,
                                                  Circumcentric, circumcentric_cube_geometry,
                                                  set_panel_geometry!, panel_geometry, with_orthogonalization
import Oceananigans.OrthogonalSphericalShellGrids: orthogonalization

using CubedSphere: GeometricSpacing, conformal_cubed_sphere_mapping
using CubedSphere.SphericalGeometry: cartesian_to_lat_lon, lat_lon_to_cartesian
using JLD2: jldopen
using Oceananigans.Grids: fill_metric_halo_regions!

const ConformalCubedSphereGrid{FT, TX, TY, TZ, CZ} = MultiRegionGrid{FT, TX, TY, TZ, CZ, <:CubedSpherePartition}

const ImmersedConformalCubedSphereGrid{FT, TX, TY, TZ, CZ} =
    ImmersedBoundaryGrid{<:Any, <:Any, <:Any, <:Any, <:ConformalCubedSphereGrid{FT, TX, TY, TZ, CZ}, <:Any, <:Any, <:Any, <:AbstractSerialArchitecture}

const ConformalCubedSphereGridOfSomeKind{FT, TX, TY, TZ, CZ} =
    Union{ConformalCubedSphereGrid{FT, TX, TY, TZ, CZ}, ImmersedConformalCubedSphereGrid{FT, TX, TY, TZ, CZ}}

"""
$(SIGNATURES)

Return a `ConformalCubedSphereGrid` that comprises of six [`ConformalCubedSpherePanelGrid`](@ref)s; we refer to each
of these grids as a "panel". Each panel corresponds to a face of the cube.

The keyword arguments prescribe the properties of each of the panels. Only the topology in the vertical direction can be
prescribed and that's done via the `z_topology` keyword argument (default: `Bounded`). Topologies in both horizontal
directions for a `ConformalCubedSphereGrid` are always connected.

Halo size in both horizontal dimensions _must_ be equal; this is prescribed via the `horizontal_direction_halo :: Integer`
keyword argument. The number of halo points in the ``z``-direction is prescribed by the `z_halo :: Integer` keyword argument.

The connectivity between the `ConformalCubedSphereGrid` panels is depicted below.

```
                          +==========+==========+
                          ∥    ↑     ∥    ↑     ∥
                          ∥    1W    ∥    1S    ∥
                          ∥←3N P5 6W→∥←5E P6 2S→∥
                          ∥    4N    ∥    4E    ∥
                          ∥    ↓     ∥    ↓     ∥
               +==========+==========+==========+
               ∥    ↑     ∥    ↑     ∥
               ∥    5W    ∥    5S    ∥
               ∥←1N P3 4W→∥←3E P4 6S→∥
               ∥    2N    ∥    2E    ∥
               ∥    ↓     ∥    ↓     ∥
    +==========+==========+==========+
    ∥    ↑     ∥    ↑     ∥
    ∥    3W    ∥    3S    ∥
    ∥←5N P1 2W→∥←1E P2 4S→∥
    ∥    6N    ∥    6E    ∥
    ∥    ↓     ∥    ↓     ∥
    +==========+==========+
```

The North Pole of the sphere lies in the center of panel 3 (P3) and the South Pole in the center of panel 6 (P6).

The `partition` keyword argument prescribes the partitioning in regions within each panel; see
[`CubedSpherePartition`](@ref). For example, a `CubedSpherePartition(; R=2)` implies that each of the panels are
partitioned into 2 regions in each dimension; this adds up, e.g., to 24 regions for the  whole sphere. In the depiction
below, the intra-panel `x, y` indices are depicted in the center of each region and the overall region index is shown at
the bottom right of each region.

```
                                                +==========+==========+==========+==========+
                                                ∥    ↑     |    ↑     ∥    ↑     |    ↑     ∥
                                                ∥          |          ∥          |          ∥
                                                ∥← (1, 2) →|← (2, 2) →∥← (1, 2) →|← (2, 2) →∥
                                                ∥          |          ∥          |          ∥
                                                ∥    ↓  19 |    ↓  20 ∥    ↓  23 |    ↓  24 ∥
                                                +-------- P 5 --------+-------- P 6 --------+
                                                ∥    ↑     |    ↑     ∥    ↑     |    ↑     ∥
                                                ∥          |          ∥          |          ∥
                                                ∥← (1, 1) →|← (2, 1) →∥← (1, 1) →|← (2, 1) →∥
                                                ∥          |          ∥          |          ∥
                                                ∥    ↓  17 |    ↓  18 ∥    ↓  21 |    ↓  22 ∥
                          +==========+==========+==========+==========+==========+==========+
                          ∥    ↑     |    ↑     ∥    ↑     |    ↑     ∥
                          ∥          |          ∥          |          ∥
                          ∥← (1, 2) →|← (2, 2) →∥← (1, 2) →|← (2, 2) →∥
                          ∥          |          ∥          |          ∥
                          ∥    ↓ 11  |    ↓  12 ∥    ↓  15 |    ↓  16 ∥
                          +-------- P 3 --------+-------- P 4 --------+
                          ∥    ↑     |    ↑     ∥    ↑     |    ↑     ∥
                          ∥          |          ∥          |          ∥
                          ∥← (1, 1) →|← (2, 1) →∥← (1, 1) →|← (2, 1) →∥
                          ∥          |          ∥          |          ∥
                          ∥    ↓  9  |    ↓  10 ∥    ↓  13 |    ↓  14 ∥
    +==========+==========+==========+==========+==========+==========+
    ∥    ↑     |    ↑     ∥    ↑     |    ↑     ∥
    ∥          |          ∥          |          ∥
    ∥← (1, 2) →|← (2, 2) →∥← (1, 2) →|← (2, 2) →∥
    ∥          |          ∥          |          ∥
    ∥    ↓   3 |    ↓   4 ∥    ↓   7 |    ↓   8 ∥
    +-------- P 1 --------+-------- P 2 --------+
    ∥    ↑     |    ↑     ∥    ↑     |    ↑     ∥
    ∥          |          ∥          |          ∥
    ∥← (1, 1) →|← (2, 1) →∥← (1, 1) →|← (2, 1) →∥
    ∥          |          ∥          |          ∥
    ∥    ↓   1 |    ↓   2 ∥    ↓   5 |    ↓   6 ∥
    +==========+==========+==========+==========+
```

Below, we show in detail panels 1 and 2 and the connectivity
of each panel.

```
+===============+==============+==============+===============+
∥       ↑       |      ↑       ∥      ↑       |      ↑        ∥
∥      11W      |      9W      ∥      9S      |     10S       ∥
∥←19N (2, 1) 4W→|←3E (2, 2) 7W→∥←4E (2, 1) 8W→|←7E (2, 2) 13S→∥
∥       1N      |      2N      ∥      5N      |      6N       ∥
∥       ↓     3 |      ↓     4 ∥      ↓     7 |      ↓      8 ∥
+------------- P 1 ------------+------------ P 2 -------------+
∥       ↑       |      ↑       ∥      ↑       |      ↑        ∥
∥       3S      |      4S      ∥      7S      |      8S       ∥
∥←20N (1, 1) 2W→|←1E (2, 1) 5W→∥←2E (1, 1) 6W→|←5E (2, 1) 14S→∥
∥      23N      |     24N      ∥     24N      |     22N       ∥
∥       ↓     1 |      ↓     2 ∥      ↓     5 |      ↓      6 ∥
+===============+==============+==============+===============+
```

Example
=======

```jldoctest cubedspheregrid
julia> using Oceananigans

julia> using Oceananigans.MultiRegion: ConformalCubedSphereGrid

julia> grid = ConformalCubedSphereGrid(panel_size=(12, 12, 1), z=(-1, 0), radius=1)
ConformalCubedSphereGrid{Float64, Connected, Connected, Bounded} partitioned on CPU:
├── region_grids: 12×12×1 OrthogonalSphericalShellGrid{Float64, Connected, Connected, Bounded} on CPU with 3×3×3 halo
├── partition: CubedSpherePartition with (1 region in each panel)
└── connectivity: CubedSphereConnectivity
```

The connectivities of the regions of our grid are stored in `grid.connectivity`.
For example, to find out all connectivites on the South boundary of each region we call

```jldoctest cubedspheregrid
julia> using Oceananigans.MultiRegion: East, North, West, South

julia> for region in 1:length(grid); println(grid.connectivity.connections[region].south); end
CubedSphereRegionalConnectivity
├── from: Oceananigans.BoundaryConditions.North side, region 6
├── to:   Oceananigans.BoundaryConditions.South side, region 1
└── no rotation
CubedSphereRegionalConnectivity
├── from: Oceananigans.BoundaryConditions.East side, region 6
├── to:   Oceananigans.BoundaryConditions.South side, region 2
└── counter-clockwise rotation ↺
CubedSphereRegionalConnectivity
├── from: Oceananigans.BoundaryConditions.North side, region 2
├── to:   Oceananigans.BoundaryConditions.South side, region 3
└── no rotation
CubedSphereRegionalConnectivity
├── from: Oceananigans.BoundaryConditions.East side, region 2
├── to:   Oceananigans.BoundaryConditions.South side, region 4
└── counter-clockwise rotation ↺
CubedSphereRegionalConnectivity
├── from: Oceananigans.BoundaryConditions.North side, region 4
├── to:   Oceananigans.BoundaryConditions.South side, region 5
└── no rotation
CubedSphereRegionalConnectivity
├── from: Oceananigans.BoundaryConditions.East side, region 4
├── to:   Oceananigans.BoundaryConditions.South side, region 6
└── counter-clockwise rotation ↺
```
"""
function ConformalCubedSphereGrid(arch::AbstractArchitecture=CPU(),
                                  FT=Oceananigans.defaults.FloatType;
                                  panel_size,
                                  z,
                                  horizontal_direction_halo = 3,
                                  z_halo = horizontal_direction_halo,
                                  horizontal_topology = Connected,
                                  z_topology = Bounded,
                                  radius = Oceananigans.defaults.planet_radius,
                                  non_uniform_conformal_mapping = false,
                                  spacing = GeometricSpacing(),
                                  provided_conformal_mapping = nothing,
                                  orthogonalization = nothing,
                                  partition = CubedSpherePartition(; R = 1))

    Nx, Ny, _ = panel_size
    region_topology = validate_topology((horizontal_topology, horizontal_topology, z_topology))
    region_halo = (horizontal_direction_halo, horizontal_direction_halo, z_halo)

    Nx !== Ny && error("Horizontal sizes for ConformalCubedSphereGrid must be equal; Nx=Ny.")

    # First we construct the grid on CPU, and then convert to user-prescribed architecture later...
    connectivity = CubedSphereConnectivity(partition)

    region_size = []
    region_η = []
    region_ξ = []
    region_rotation = []

    for r in 1:length(partition)
        Lξ_total, Lη_total = 2, 2 # a cube's face has (ξ, η) ∈ [-1, 1] x [-1, 1]
        Lξᵢⱼ = Lξ_total / Rx(r, partition)
        Lηᵢⱼ = Lη_total / Ry(r, partition)

        pᵢ = intra_panel_index_x(r, partition)
        pⱼ = intra_panel_index_y(r, partition)

        push!(region_size, (panel_size[1] ÷ Rx(r, partition), panel_size[2] ÷ Ry(r, partition), panel_size[3]))
        push!(region_ξ, (-1 + Lξᵢⱼ * (pᵢ - 1), -1 + Lξᵢⱼ * pᵢ))
        push!(region_η, (-1 + Lηᵢⱼ * (pⱼ - 1), -1 + Lηᵢⱼ * pⱼ))
        push!(region_rotation, connectivity.rotations[panel_index(r, partition)])
    end

    # The optimization of the non-uniform coordinates depends only on the region size and
    # spacing, so it is carried out once and shared by all regions.
    if non_uniform_conformal_mapping && isnothing(provided_conformal_mapping) && allequal(region_size)
        Nξ, Nη, _ = first(region_size)
        provided_conformal_mapping = CubedSphereConformalMapping(nothing, non_uniform_conformal_mapping_coordinates(FT, Nξ, Nη, spacing)...)
    end

    region_size = MultiRegionObject(tuple(region_size...))
    region_ξ = Iterate(region_ξ)
    region_η = Iterate(region_η)
    region_rotation = Iterate(region_rotation)

    # As mentioned above, construct the grid on CPU and convert to user-prescribed architecture later...
    region_grids = construct_regionally(ConformalCubedSpherePanelGrid, CPU(), FT;
                                        size = region_size,
                                        z,
                                        topology = region_topology,
                                        ξ = region_ξ,
                                        η = region_η,
                                        radius,
                                        halo = region_halo,
                                        rotation = region_rotation,
                                        non_uniform_conformal_mapping,
                                        spacing,
                                        provided_conformal_mapping)

    # Propagate the vertical coordinate type in the `MultiRegionGrid`.
    CZ = typeof(getregion(region_grids, 1).z)

    grid = MultiRegionGrid{FT, region_topology..., CZ}(CPU(),
                                                       partition,
                                                       connectivity,
                                                       region_grids)

    fill_halo_regions!(grid)

    if !isnothing(orthogonalization)
        # The starting points of the solve are computed in Float64 whatever `FT` is
        conformal_grid = FT == Float64 ? grid :
            ConformalCubedSphereGrid(CPU(), Float64; panel_size, z = (0, 1), radius, horizontal_direction_halo,
                                     z_halo, non_uniform_conformal_mapping, spacing, partition)
        grid = orthogonalize(grid, conformal_grid, orthogonalization)
    end

    # Now convert to user-prescribed architecture.
    region_grids = grid.region_grids
    @apply_regionally new_region_grids = on_architecture(arch, region_grids)
    new_region_grids = MultiRegionObject(new_region_grids.regional_objects)

    new_grid = MultiRegionGrid{FT, region_topology..., CZ}(arch,
                                                           partition,
                                                           connectivity,
                                                           new_region_grids)

    return new_grid
end

"""
    orthogonalization(grid)

Return the orthogonalization of a cubed sphere grid: `nothing` for the conformal grid, or `Circumcentric()`.
"""
orthogonalization(grid::ConformalCubedSphereGridOfSomeKind) = orthogonalization(getregion(grid, 1))

# Cell centres and vertices of the panels on the unit sphere
function unit_sphere_points(grid, λ_name, φ_name, Nx)
    return [[lat_lon_to_cartesian(Float64(getproperty(getregion(grid, p), φ_name)[i, j]),
                                  Float64(getproperty(getregion(grid, p), λ_name)[i, j])) |> Tuple
             for i in 1:Nx, j in 1:Nx] for p in 1:6]
end

# The vertices at the panel corners: each is a cube vertex, and two of them are owned by no panel, so the halo
# exchange does not determine them
function set_cube_vertices!(grid, geometry)
    for p in 1:6
        panel = getregion(grid, p)
        N = panel.Nx
        for name in (:λᶠᶠᵃ, :φᶠᶠᵃ, :Δxᶠᶠᵃ, :Δyᶠᶠᵃ, :Azᶠᶠᵃ), j in (1, N+1), i in (1, N+1)
            getproperty(panel, name)[i, j] = geometry[p][name][i, j]
        end
    end
    return nothing
end

# Replace the geometry of a CPU conformal cube (halos filled) by the orthogonalized one
function orthogonalize(grid, conformal_grid, method::Circumcentric)
    number_of_regions(grid) == 6 || throw(ArgumentError("orthogonalization requires one region per panel"))
    N = size(getregion(grid, 1), 1)

    centers = unit_sphere_points(conformal_grid, :λᶜᶜᵃ, :φᶜᶜᵃ, N)
    vertices = unit_sphere_points(conformal_grid, :λᶠᶠᵃ, :φᶠᶠᵃ, N+1)
    geometry = circumcentric_cube_geometry(method, centers, vertices, Float64(getregion(grid, 1).radius))

    for p in 1:6
        set_panel_geometry!(getregion(grid, p), geometry[p])
        fill_metric_halo_regions!(getregion(grid, p))
    end

    fill_halo_regions!(grid)
    set_cube_vertices!(grid, geometry)

    region_grids = MultiRegionObject(Tuple(with_orthogonalization(getregion(grid, p), method) for p in 1:6))

    return MultiRegionGrid{eltype(grid), topology(grid)..., typeof(getregion(region_grids, 1).z)}(CPU(), grid.partition,
                                                                                                grid.connectivity,
                                                                                                region_grids)
end

"""
$(TYPEDSIGNATURES)

Save the coordinates and metrics of the cubed sphere `grid`, halos included, to `filepath`, from which
`ConformalCubedSphereGrid(filepath; Nz, z, panel_halo)` restores them. `panel_halo` must equal the halo of `grid`.
"""
function save_cubed_sphere_grid(filepath::AbstractString, grid::ConformalCubedSphereGridOfSomeKind)
    number_of_regions(grid) == 6 || throw(ArgumentError("saving requires one region per panel"))
    underlying = grid isa ImmersedBoundaryGrid ? grid.underlying_grid : grid
    method = orthogonalization(underlying)

    jldopen(filepath, "w") do file
        for p in 1:6
            panel = getregion(underlying, p)
            for name in (:λᶜᶜᵃ, :λᶠᶜᵃ, :λᶜᶠᵃ, :λᶠᶠᵃ, :φᶜᶜᵃ, :φᶠᶜᵃ, :φᶜᶠᵃ, :φᶠᶠᵃ,
                         :Δxᶜᶜᵃ, :Δxᶠᶜᵃ, :Δxᶜᶠᵃ, :Δxᶠᶠᵃ, :Δyᶜᶜᵃ, :Δyᶠᶜᵃ, :Δyᶜᶠᵃ, :Δyᶠᶠᵃ,
                         :Azᶜᶜᵃ, :Azᶠᶜᵃ, :Azᶜᶠᵃ, :Azᶠᶠᵃ)
                file["panel$p/$name"] = Array(parent(getproperty(panel, name)))
            end
            file["panel$p/halo"] = halo_size(panel)
            isnothing(method) || (file["panel$p/orthogonalization"] = method)
        end
    end

    return filepath
end

function BoundaryConditions.fill_halo_regions!(grid::ConformalCubedSphereGridOfSomeKind{FT, TX, TY, TZ}) where {FT, TX, TY, TZ}
    Nx, Ny, Nz = size(grid)

    λᶜᶜᵃ  = Field{Center, Center, Nothing}(grid)
    φᶜᶜᵃ  = Field{Center, Center, Nothing}(grid)
    Azᶜᶜᵃ = Field{Center, Center, Nothing}(grid)
    λᶠᶠᵃ  = Field{Face,   Face,   Nothing}(grid)
    φᶠᶠᵃ  = Field{Face,   Face,   Nothing}(grid)
    Azᶠᶠᵃ = Field{Face,   Face,   Nothing}(grid)

    for (field, name) in zip(( λᶜᶜᵃ, φᶜᶜᵃ,   Azᶜᶜᵃ,  λᶠᶠᵃ,  φᶠᶠᵃ,  Azᶠᶠᵃ),
                             (:λᶜᶜᵃ, :φᶜᶜᵃ, :Azᶜᶜᵃ, :λᶠᶠᵃ, :φᶠᶠᵃ, :Azᶠᶠᵃ))

        for region in 1:number_of_regions(grid)
            getregion(field, region).data .= getproperty(getregion(grid, region), name)
        end

        if TX == TwoSided{Connected, Connected}
            fill_halo_regions!(field)
        end

        for region in 1:number_of_regions(grid)
            getproperty(getregion(grid, region), name) .= getregion(field, region).data
        end
    end

    Δxᶜᶜᵃ = Field{Center, Center, Nothing}(grid)
    Δxᶠᶜᵃ = Field{Face,   Center, Nothing}(grid)
    Δyᶠᶜᵃ = Field{Face,   Center, Nothing}(grid)
    λᶠᶜᵃ  = Field{Face,   Center, Nothing}(grid)
    φᶠᶜᵃ  = Field{Face,   Center, Nothing}(grid)
    Azᶠᶜᵃ = Field{Face,   Center, Nothing}(grid)
    Δxᶠᶠᵃ = Field{Face,   Face,   Nothing}(grid)

    fields₁ = ( Δxᶜᶜᵃ,   Δxᶠᶜᵃ,   Δyᶠᶜᵃ,   λᶠᶜᵃ,    φᶠᶜᵃ,    Azᶠᶜᵃ ,  Δxᶠᶠᵃ)
    names₁  = (:Δxᶜᶜᵃ,  :Δxᶠᶜᵃ,  :Δyᶠᶜᵃ,  :λᶠᶜᵃ,   :φᶠᶜᵃ,   :Azᶠᶜᵃ , :Δxᶠᶠᵃ)

    Δyᶜᶜᵃ = Field{Center, Center, Nothing}(grid)
    Δyᶜᶠᵃ = Field{Center, Face,   Nothing}(grid)
    Δxᶜᶠᵃ = Field{Center, Face,   Nothing}(grid)
    λᶜᶠᵃ  = Field{Center, Face,   Nothing}(grid)
    φᶜᶠᵃ  = Field{Center, Face,   Nothing}(grid)
    Azᶜᶠᵃ = Field{Center, Face,   Nothing}(grid)
    Δyᶠᶠᵃ = Field{Face,   Face,   Nothing}(grid)

    fields₂ = ( Δyᶜᶜᵃ,   Δyᶜᶠᵃ,   Δxᶜᶠᵃ,   λᶜᶠᵃ,    φᶜᶠᵃ,    Azᶜᶠᵃ ,  Δyᶠᶠᵃ)
    names₂  = (:Δyᶜᶜᵃ,  :Δyᶜᶠᵃ,  :Δxᶜᶠᵃ,  :λᶜᶠᵃ,   :φᶜᶠᵃ,   :Azᶜᶠᵃ , :Δyᶠᶠᵃ)

    for (field₁, field₂, name₁, name₂) in zip(fields₁, fields₂, names₁, names₂)
        for region in 1:number_of_regions(grid)
            getregion(field₁, region).data .= getproperty(getregion(grid, region), name₁)
            getregion(field₂, region).data .= getproperty(getregion(grid, region), name₂)
        end

        if TX == TwoSided{Connected, Connected}
            # Two metrics that trade places across rotated panel edges, so they are filled as an unsigned pair
            fill_halo_regions!(field₁, field₂; signed = false)
        end

        for region in 1:number_of_regions(grid)
            getproperty(getregion(grid, region), name₁) .= getregion(field₁, region).data
            getproperty(getregion(grid, region), name₂) .= getregion(field₂, region).data
        end
    end

    ###################################################
    ## Code specific to one-region-per panel partitions

    ## hardcoding NW/SE corner values only works for a one-region-per panel partition

    number_of_regions(grid) !== 6 && error("requires cubed sphere grids with 1 region per panel")

    for region in 1:number_of_regions(grid)
        if isodd(region)
            # Coordinates of "missing" NW corner points on odd panels can't be read from the interior
            # so we compute them via conformal_cubed_sphere_mapping
            φc, λc = cartesian_to_lat_lon(conformal_cubed_sphere_mapping(1, -1)...)
            getregion(grid, region).φᶠᶠᵃ[1, Ny+1] = φc
            getregion(grid, region).λᶠᶠᵃ[1, Ny+1] = λc
        elseif iseven(region)
            # Coordinates of "missing" SE corner points on even panels can't be read from the interior
            # so we compute them via conformal_cubed_sphere_mapping
            φc, λc = -1 .* cartesian_to_lat_lon(conformal_cubed_sphere_mapping(-1, -1)...)
            getregion(grid, region).φᶠᶠᵃ[Nx+1, 1] = φc
            getregion(grid, region).λᶠᶠᵃ[Nx+1, 1] = λc
        end

        getregion(grid, region).λᶜᶜᵃ[getregion(grid, region).λᶜᶜᵃ .== -180] .= 180
        getregion(grid, region).λᶠᶜᵃ[getregion(grid, region).λᶠᶜᵃ .== -180] .= 180
        getregion(grid, region).λᶜᶠᵃ[getregion(grid, region).λᶜᶠᵃ .== -180] .= 180
        getregion(grid, region).λᶠᶠᵃ[getregion(grid, region).λᶠᶠᵃ .== -180] .= 180
    end

    ## End code specific to one-region-per panel partitions
    #######################################################

    # The vertex halos are now those of the neighboring panels
    for region in 1:number_of_regions(grid)
        compute_corner_cosines!(getregion(grid, region))
    end
end

"""
$(SIGNATURES)

Load a `ConformalCubedSphereGrid` from `filepath`.
"""
function ConformalCubedSphereGrid(filepath::AbstractString,
                                  arch::AbstractArchitecture=CPU(),
                                  FT=Oceananigans.defaults.FloatType;
                                  Nz,
                                  z,
                                  panel_halo = (4, 4, 4),
                                  panel_topology = (Connected, Connected, Bounded),
                                  radius = Oceananigans.defaults.planet_radius)

    panel_topology = validate_topology(panel_topology)

    # only 6-panel partition, i.e. R = 1, are allowed when loading a ConformalCubedSphereGrid from file
    partition = CubedSpherePartition(R = 1)
    region_Nz = MultiRegionObject(Tuple(repeat([Nz], length(partition))))
    region_panels = Iterate(Array(1:length(partition)))

    region_grids = construct_regionally(ConformalCubedSpherePanelGrid, filepath, arch, FT;
                                        panel = region_panels,
                                        Nz = region_Nz,
                                        z,
                                        topology = panel_topology,
                                        radius,
                                        halo = panel_halo)

    connectivity = CubedSphereConnectivity(partition)

    CZ = typeof(getregion(region_grids, 1).z)

    return MultiRegionGrid{FT, panel_topology..., CZ}(arch, partition, connectivity, region_grids)
end

function Grids.with_halo(new_halo, csg::ConformalCubedSphereGrid{FT, TX, TY, TZ}) where {FT, TX, TY, TZ}
    arch = csg.architecture
    partition = csg.partition
    connectivity = csg.connectivity

    region_rotation = []
    for region in 1:length(partition)
        push!(region_rotation, csg[region].conformal_mapping.rotation)
    end

    region_grids = csg.region_grids
    region_grids = construct_regionally(with_halo, new_halo, region_grids;
                                        arch = CPU(), rotation = Iterate(region_rotation))

    CZ = typeof(getregion(region_grids, 1).z)

    grid = MultiRegionGrid{FT, TX, TY, TZ, CZ}(CPU(),
                                               partition,
                                               connectivity,
                                               region_grids)

    fill_halo_regions!(grid)

    if !isnothing(orthogonalization(csg))
        geometry = [panel_geometry(on_architecture(CPU(), getregion(csg, p))) for p in 1:6]
        set_cube_vertices!(grid, geometry)
    end

    # Now convert to user-prescribed architecture
    region_grids = grid.region_grids
    @apply_regionally new_region_grids = on_architecture(arch, region_grids)
    new_region_grids = MultiRegionObject(new_region_grids.regional_objects)

    new_grid = MultiRegionGrid{FT, TX, TY, TZ, CZ}(arch,
                                                   partition,
                                                   connectivity,
                                                   new_region_grids)

    return new_grid
end

function Grids.nodes(iccsg::ImmersedConformalCubedSphereGrid, ℓx, ℓy, ℓz; reshape=false, with_halos=false)
    @apply_regionally immersed_nodes = nodes(iccsg.underlying_grid, ℓx, ℓy, ℓz, reshape, with_halos)
    return immersed_nodes
end

function Base.summary(grid::ConformalCubedSphereGridOfSomeKind{FT}) where FT
    nTX, nTY, nTZ = map(prettysummary, topology(grid))
    return string(size_summary(grid),
                  " ConformalCubedSphereGrid{$FT, $nTX, $nTY, $nTZ} on ", summary(architecture(grid)),
                  " with ", size_summary(halo_size(grid)), " halo")
end

radius(mrg::ConformalCubedSphereGridOfSomeKind) = first(mrg).radius

Grids.grid_name(mrg::ConformalCubedSphereGridOfSomeKind) = "ConformalCubedSphereGrid"

function SplitExplicitFreeSurfaces.maybe_extend_halos(TX, TY, grid::ConformalCubedSphereGridOfSomeKind, substepping::FixedSubstepNumber; stages = 1)
    old_halos = halo_size(grid)
    step_halo = stages * length(substepping.averaging_weights) + 2

    Hx = TX() isa ConnectedTopology ? max(step_halo, old_halos[1]) : old_halos[1]
    Hy = TY() isa ConnectedTopology ? max(step_halo, old_halos[2]) : old_halos[2]

    new_halos = (Hx, Hy, old_halos[3])

    if new_halos == old_halos
        return grid
    else
        return with_halo(new_halos, grid)
    end
end

function SplitExplicitFreeSurfaces.materialize_kernel_parameters(TX, TY, grid::ConformalCubedSphereGridOfSomeKind, substepping::FixedSubstepNumber, strategy)
    @apply_regionally kernel_parameters = materialize_kernel_parameters(TX, TY, grid, substepping, strategy)
    return kernel_parameters
end
