#####
##### Kinetic energy and divergence flux of the vector-invariant momentum advection near the cube corners
#####
##### The eight cube corners are singular points of the conformal map. In the cells around them the x-faces (and
##### likewise the y-faces) of a cell are not parallel, and an x-face is not perpendicular to a y-face, at every
##### resolution. `Khᶜᶜᶜ`'s sum of squared face velocities then has an 𝒪(1) error, so its gradient has an 𝒪(1/h) one.
##### Instead, the velocity vector is rebuilt at each of the four corners of a cell from the two face-normal
##### components that meet there, and the four squared speeds are averaged. Where faces are orthogonal this is
##### exactly the standard `Khᶜᶜᶜ`, and no average is taken before squaring, so grid-scale velocities keep their energy.
#####

# Tangent at the unit vector `a` of the great circle toward `b`
@inline function unit_tangent(a, b)
    t = b .- sum(a .* b) .* a
    return t ./ sqrt(sum(abs2, t))
end

"""
    compute_corner_cosines!(grid::ConformalCubedSpherePanelGrid)

Store in `grid.conformal_mapping.corner_cosines[i, j, c]` the cosine of the angle between the normals (toward
increasing `i` and increasing `j`) of the two faces that meet at corner `c` of cell `(i, j)`, for the corners
`c = 1, 2, 3, 4` at south-west, south-east, north-west and north-east. The cosines follow from the vertex
coordinates, so this must be called again if their halos change. Cells without four distinct vertices, which occur
only in the diagonal halo blocks, get zero.
"""
function compute_corner_cosines!(grid::ConformalCubedSpherePanelGrid)
    stored = grid.conformal_mapping.corner_cosines
    λ = on_architecture(CPU(), grid.λᶠᶠᵃ)
    φ = on_architecture(CPU(), grid.φᶠᶠᵃ)
    cosines = zeros(eltype(grid), size(parent(stored)))

    vertex(i, j) = (cosd(Float64(φ[i, j])) * cosd(Float64(λ[i, j])),
                    cosd(Float64(φ[i, j])) * sind(Float64(λ[i, j])),
                    sind(Float64(φ[i, j])))

    # The normals to two edges with tangents `tx` (toward increasing i) and `ty` (toward increasing j)
    # have the cosine -tx ⋅ ty
    normal_cosine(tx, ty) = - sum(tx .* ty)
    valid(c) = abs(c) < 0.9 # also false for the NaN of a degenerate cell

    for J in axes(cosines, 2), I in axes(cosines, 1)
        i, j = I - grid.Hx, J - grid.Hy
        all((i, i+1) .∈ Ref(axes(λ, 1))) && all((j, j+1) .∈ Ref(axes(λ, 2))) || continue
        sw, se, nw, ne = vertex(i, j), vertex(i+1, j), vertex(i, j+1), vertex(i+1, j+1)

        c = (normal_cosine(   unit_tangent(sw, se),    unit_tangent(sw, nw)),
             normal_cosine(.- unit_tangent(se, sw),    unit_tangent(se, ne)),
             normal_cosine(   unit_tangent(nw, ne), .- unit_tangent(nw, sw)),
             normal_cosine(.- unit_tangent(ne, nw), .- unit_tangent(ne, se)))

        all(valid, c) && (cosines[I, J, :] .= c)
    end

    copyto!(parent(stored), on_architecture(architecture(grid), cosines))

    return nothing
end

# Squared speed of the vector with components `u` and `v` along two unit vectors whose dot product is `c`
@inline corner_speed²(u, v, c) = (u^2 + v^2 - 2 * c * u * v) / (1 - c^2)

@inline corner_cosines(grid::ConformalCubedSpherePanelGrid) = grid.conformal_mapping.corner_cosines
@inline corner_cosines(grid::ImmersedBoundaryGrid) = corner_cosines(grid.underlying_grid)

@inline function Advection.Khᶜᶜᶜ(i, j, k, grid::ConformalCubedSpherePanelGridOfSomeKind, u, v)
    c = corner_cosines(grid)
    @inbounds begin
        u₁, u₂ = u[i, j, k], u[i+1, j, k]
        v₁, v₂ = v[i, j, k], v[i, j+1, k]
        return (corner_speed²(u₁, v₁, c[i, j, 1]) + corner_speed²(u₂, v₁, c[i, j, 2]) +
                corner_speed²(u₁, v₂, c[i, j, 3]) + corner_speed²(u₂, v₂, c[i, j, 4])) / 8
    end
end

# The self-upwinded kinetic energy gradient interpolates the differences of u² and v² separately. Each of them is
# singular at a cube corner, so their interpolation errors there grow like 1/h: near a corner the gradient of the
# whole kinetic energy is taken, which has nothing to upwind. Likewise, the two halves of the divergence are large
# near a corner and cancel only if they are interpolated alike, so the whole divergence is upwinded: the flux then
# vanishes with the discrete divergence. By default both are done everywhere on a panel; `cube_corner_cells` limits
# them to the faces around the vertices.

@inline total_divergence(i, j, k, grid, u, v) = Advection.divergence_smoothness(i, j, k, grid, u, v) + Az_Δr_∂t_σ(i, j, k, grid)

@inline cube_corner_cells(upwinding) = nothing
@inline cube_corner_cells(upwinding::OnlySelfUpwinding) = upwinding.cube_corner_cells

# Is the face within `cells` cells of a vertex of its panel in both directions? A u face sits on a grid line in x,
# numbered 1 to Nx+1, and in a cell in y, numbered 1 to Ny; a v face the other way around.
@inline near_cube_vertexᶠᶜ(i, j, grid, cells) = (min(i - 1, grid.Nx + 1 - i) <= cells) & (min(j - 1, grid.Ny - j) <= cells)
@inline near_cube_vertexᶜᶠ(i, j, grid, cells) = (min(i - 1, grid.Nx - i) <= cells) & (min(j - 1, grid.Ny + 1 - j) <= cells)

@inline whole_bernoulli_head_U(i, j, k, grid, u, v) = δxᶠᶜᶜ(i, j, k, grid, Advection.Khᶜᶜᶜ, u, v) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline whole_bernoulli_head_V(i, j, k, grid, u, v) = δyᶜᶠᶜ(i, j, k, grid, Advection.Khᶜᶜᶜ, u, v) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)

@inline function total_divergence_flux_Uᶠᶜᶜ(i, j, k, grid, scheme, u, v)
    @inbounds û = u[i, j, k]
    δᴿ = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme.divergence_scheme, bias(û), total_divergence,
                                  scheme.upwinding.δU_stencil, u, v)
    return û * δᴿ
end

@inline function total_divergence_flux_Vᶜᶠᶜ(i, j, k, grid, scheme, u, v)
    @inbounds v̂ = v[i, j, k]
    δᴿ = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme.divergence_scheme, bias(v̂), total_divergence,
                                  scheme.upwinding.δV_stencil, u, v)
    return v̂ * δᴿ
end

@inline Advection.bernoulli_head_U(i, j, k, grid::ConformalCubedSpherePanelGridOfSomeKind, scheme::VectorInvariantKineticEnergyUpwinding, u, v) =
    corner_bernoulli_head_U(i, j, k, grid, cube_corner_cells(scheme.upwinding), scheme, u, v)

@inline corner_bernoulli_head_U(i, j, k, grid, ::Nothing, scheme, u, v) = whole_bernoulli_head_U(i, j, k, grid, u, v)

@inline corner_bernoulli_head_U(i, j, k, grid, cells, scheme, u, v) =
    ifelse(near_cube_vertexᶠᶜ(i, j, grid, cells), whole_bernoulli_head_U(i, j, k, grid, u, v),
           Advection.self_bernoulli_head_U(i, j, k, grid, scheme, u, v))

@inline Advection.bernoulli_head_V(i, j, k, grid::ConformalCubedSpherePanelGridOfSomeKind, scheme::VectorInvariantKineticEnergyUpwinding, u, v) =
    corner_bernoulli_head_V(i, j, k, grid, cube_corner_cells(scheme.upwinding), scheme, u, v)

@inline corner_bernoulli_head_V(i, j, k, grid, ::Nothing, scheme, u, v) = whole_bernoulli_head_V(i, j, k, grid, u, v)

@inline corner_bernoulli_head_V(i, j, k, grid, cells, scheme, u, v) =
    ifelse(near_cube_vertexᶜᶠ(i, j, grid, cells), whole_bernoulli_head_V(i, j, k, grid, u, v),
           Advection.self_bernoulli_head_V(i, j, k, grid, scheme, u, v))

@inline Advection.upwinded_divergence_flux_Uᶠᶜᶜ(i, j, k, grid::ConformalCubedSpherePanelGridOfSomeKind, scheme::VectorInvariantSelfVerticalUpwinding, u, v) =
    corner_upwinded_divergence_flux_Uᶠᶜᶜ(i, j, k, grid, cube_corner_cells(scheme.upwinding), scheme, u, v)

@inline corner_upwinded_divergence_flux_Uᶠᶜᶜ(i, j, k, grid, ::Nothing, scheme, u, v) = total_divergence_flux_Uᶠᶜᶜ(i, j, k, grid, scheme, u, v)

@inline corner_upwinded_divergence_flux_Uᶠᶜᶜ(i, j, k, grid, cells, scheme, u, v) =
    ifelse(near_cube_vertexᶠᶜ(i, j, grid, cells), total_divergence_flux_Uᶠᶜᶜ(i, j, k, grid, scheme, u, v),
           Advection.self_upwinded_divergence_flux_Uᶠᶜᶜ(i, j, k, grid, scheme, u, v))

@inline Advection.upwinded_divergence_flux_Vᶜᶠᶜ(i, j, k, grid::ConformalCubedSpherePanelGridOfSomeKind, scheme::VectorInvariantSelfVerticalUpwinding, u, v) =
    corner_upwinded_divergence_flux_Vᶜᶠᶜ(i, j, k, grid, cube_corner_cells(scheme.upwinding), scheme, u, v)

@inline corner_upwinded_divergence_flux_Vᶜᶠᶜ(i, j, k, grid, ::Nothing, scheme, u, v) = total_divergence_flux_Vᶜᶠᶜ(i, j, k, grid, scheme, u, v)

@inline corner_upwinded_divergence_flux_Vᶜᶠᶜ(i, j, k, grid, cells, scheme, u, v) =
    ifelse(near_cube_vertexᶜᶠ(i, j, grid, cells), total_divergence_flux_Vᶜᶠᶜ(i, j, k, grid, scheme, u, v),
           Advection.self_upwinded_divergence_flux_Vᶜᶠᶜ(i, j, k, grid, scheme, u, v))
