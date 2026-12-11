using Oceananigans.DistributedComputations: Distributed, child_architecture, concatenate_local_sizes, insert_connected_topology,
                                            local_size

const DistributedConformalConicGrid{FT, TX, TY, TZ, Z, CC, FC, CF, FF} =
    OrthogonalSphericalShellGrid{FT, TX, TY, TZ, Z, <:ConformalConic, CC, FC, CF, FF, <:Distributed}

# The map with its first cell moved by `(i₀, j₀)` cells
function shift_conformal_conic(mapping::ConformalConic, i₀, j₀)
    x₁ = mapping.x₁ + i₀ * mapping.Δx
    y₁ = mapping.y₁ + j₀ * mapping.Δy
    return ConformalConic(ntuple(n -> getfield(mapping, n), 10)..., x₁, y₁, mapping.Δx, mapping.Δy)
end

# The number of cells before the rank's first cell, in x and y
function rank_offsets(arch::Distributed, (Nx, Ny, _))
    ri, rj, _ = arch.local_index
    i₀ = sum(local_size(Nx, arch.partition.x, r) for r in 1:ri-1; init = 0)
    j₀ = sum(local_size(Ny, arch.partition.y, r) for r in 1:rj-1; init = 0)
    return i₀, j₀
end

# The rank's piece, filled from its own map (halos included) on the child architecture
function local_conformal_conic_grid(arch, FT, mapping, size, halo, topology, z)
    piece = OrthogonalSphericalShellGrid(child_architecture(arch), FT; size, z, halo, topology,
                                         radius = mapping.radius, conformal_mapping = mapping)

    fill_conformal_conic_coordinates_and_metrics!(piece)

    TX, TY, TZ = topology
    Nx, Ny, Nz = size
    Hx, Hy, Hz = halo

    return OrthogonalSphericalShellGrid{TX, TY, TZ}(arch, Nx, Ny, Nz, Hx, Hy, Hz, piece.Lz,
                                                    piece.λᶜᶜᵃ, piece.λᶠᶜᵃ, piece.λᶜᶠᵃ, piece.λᶠᶠᵃ,
                                                    piece.φᶜᶜᵃ, piece.φᶠᶜᵃ, piece.φᶜᶠᵃ, piece.φᶠᶠᵃ,
                                                    piece.z,
                                                    piece.Δxᶜᶜᵃ, piece.Δxᶠᶜᵃ, piece.Δxᶜᶠᵃ, piece.Δxᶠᶠᵃ,
                                                    piece.Δyᶜᶜᵃ, piece.Δyᶠᶜᵃ, piece.Δyᶜᶠᵃ, piece.Δyᶠᶠᵃ,
                                                    piece.Azᶜᶜᵃ, piece.Azᶠᶜᵃ, piece.Azᶜᶠᵃ, piece.Azᶠᶠᵃ,
                                                    piece.radius, mapping)
end

"""
$(SIGNATURES)

Return the rank's piece of the `ConformalConicGrid` that the same keyword arguments build on one architecture.
`size` is the global size; the grid may be partitioned in `x`, `y` or both.
"""
function ConformalConicGrid(arch::Distributed,
                            FT::DataType = Oceananigans.defaults.FloatType;
                            size,
                            z,
                            center = nothing,
                            spacing = nothing,
                            extent = nothing,
                            x = nothing,
                            y = nothing,
                            standard_parallel = nothing,
                            standard_parallels = nothing,
                            central_longitude = nothing,
                            latitude_of_origin = nothing,
                            false_easting = 0,
                            false_northing = 0,
                            radius = Oceananigans.defaults.planet_radius,
                            halo = nothing,
                            topology = (Bounded, Bounded, Bounded),
                            warn = true)

    Rx, Ry, Rz = arch.ranks
    Rz == 1 || throw(ArgumentError("ConformalConicGrid cannot be partitioned in z."))

    TX, TY, TZ = validate_conformal_conic_topology(topology)
    size = validate_size(TX, TY, TZ, size)
    halo = validate_halo(TX, TY, TZ, size, halo)
    z = validate_dimension_specification(TZ, z, :z, size[3], FT)

    global_map = conformal_conic_mapping(FT, size; center, spacing, extent, x, y,
                                         standard_parallel, standard_parallels,
                                         central_longitude, latitude_of_origin,
                                         false_easting, false_northing, radius)

    validate_conformal_conic_projected_domain(global_map, size; warn = warn && arch.local_rank == 0)

    ri, rj, _ = arch.local_index
    local_topology = (insert_connected_topology(TX, Rx, ri), insert_connected_topology(TY, Ry, rj), TZ)
    local_map = shift_conformal_conic(global_map, rank_offsets(arch, size)...)

    return local_conformal_conic_grid(arch, FT, local_map, local_size(arch, size), halo, local_topology, z)
end

function Grids.with_halo(new_halo, grid::DistributedConformalConicGrid)
    FT = eltype(grid)
    z = validate_dimension_specification(topology(grid, 3), cpu_face_constructor_z(grid), :z, size(grid, 3), FT)
    return local_conformal_conic_grid(architecture(grid), FT, grid.conformal_mapping, size(grid), new_halo, topology(grid), z)
end

function DistributedComputations.reconstruct_global_grid(grid::DistributedConformalConicGrid)
    arch = architecture(grid)
    FT = eltype(grid)
    Nx, Ny, Nz = map(sum, concatenate_local_sizes(size(grid), arch))
    i₀, j₀ = rank_offsets(arch, (Nx, Ny, Nz))
    global_map = shift_conformal_conic(grid.conformal_mapping, -i₀, -j₀)

    return ConformalConicGrid(child_architecture(arch), FT;
                              size = (Nx, Ny, Nz),
                              halo = halo_size(grid),
                              x = (global_map.x₁, global_map.x₁ + Nx * global_map.Δx),
                              y = (global_map.y₁, global_map.y₁ + Ny * global_map.Δy),
                              z = cpu_face_constructor_z(grid),
                              topology = (Bounded, Bounded, topology(grid, 3)),
                              standard_parallels = (radians_to_degrees(FT, global_map.standard_parallel_1),
                                                    radians_to_degrees(FT, global_map.standard_parallel_2)),
                              central_longitude = radians_to_degrees(FT, global_map.central_longitude),
                              latitude_of_origin = radians_to_degrees(FT, global_map.latitude_of_origin),
                              false_easting = global_map.false_easting,
                              false_northing = global_map.false_northing,
                              radius = global_map.radius,
                              warn = false)
end
