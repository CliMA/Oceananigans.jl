#####
##### The circumcentric cubed sphere: a discretely orthogonal variant of the conformal cubed sphere
#####
# The cell centres of the conformal cube are moved by the least distance such that the centres around every vertex
# lie on a circle. Each vertex is then placed at its circumcentre and each face point at the midpoint of the arc
# joining the two cell centres, so that every cell side is the perpendicular bisector of that arc:
#
#   * Δxᶠᶜᵃ, Δyᶜᶠᵃ are the lengths of the arcs joining cell centres (dual edges);
#   * Δyᶠᶜᵃ, Δxᶜᶠᵃ are the lengths of the cell sides (primal edges);
#   * Azᶠᶠᵃ is the area of the polygon of cell centres around a vertex (a triangle at the eight cube vertices);
#   * Azᶜᶜᵃ is the area of the cell; Azᶠᶜᵃ = Δxᶠᶜᵃ Δyᶠᶜᵃ and Azᶜᶠᵃ = Δxᶜᶠᵃ Δyᶜᶠᵃ.
#
# The constraints couple the six panels, so this is computed for the whole cube at once, on the CPU.

using LinearAlgebra: Symmetric, cholesky
using SparseArrays: sparse

"""
    Circumcentric(; maximum_iterations = 20, tolerance = 1e-10)

Orthogonalization of a `ConformalCubedSphereGrid`: move the cell centres by the least distance such that the centres
around every vertex are concyclic, put vertices at circumcentres and face points at the midpoints of the arcs joining
cell centres. The dual arcs then cross the cell sides at right angles.

The constraints are solved by Newton iteration with a sparse Cholesky factorization. The iteration stops when the
largest displacement of a step is smaller than `tolerance` times the mean cell width.

Use it as `ConformalCubedSphereGrid(...; orthogonalization = Circumcentric())`.
"""
Base.@kwdef struct Circumcentric
    maximum_iterations :: Int = 20
    tolerance :: Float64 = 1e-10
end

const CubePoint = NTuple{3, Float64}

@inline cube_dot(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
@inline cube_cross(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
@inline cube_unit(a) = a ./ sqrt(cube_dot(a, a))
@inline cube_arc(a, b) = (n = cube_cross(a, b); atan(sqrt(cube_dot(n, n)), cube_dot(a, b)))

# Signed area of the spherical triangle abc on the unit sphere
@inline cube_triangle_area(a, b, c) = 2 * atan(cube_dot(a, cube_cross(b, c)),
                                               1 + cube_dot(a, b) + cube_dot(b, c) + cube_dot(c, a))

# Area of the spherical polygon with `corners` (in order) that contains `o`
cube_polygon_area(o, corners) = abs(sum(cube_triangle_area(o, corners[n], corners[mod1(n+1, length(corners))])
                                        for n in eachindex(corners)))

# Order `ids`, whose positions are `points[ids]`, counterclockwise around `o`
function counterclockwise(o, ids, points)
    reference = abs(o[3]) < 0.9 ? (0.0, 0.0, 1.0) : (1.0, 0.0, 0.0)
    e₁ = cube_unit(reference .- cube_dot(reference, o) .* o)
    e₂ = cube_cross(o, e₁)
    return sort(ids; by = n -> atan(cube_dot(points[n], e₂), cube_dot(points[n], e₁)))
end

#####
##### Topology of the six panels
#####

# `panel_vertices[p][i, j]` is the global number of vertex (i, j), 1 ≤ i, j ≤ N+1, of panel p. Vertices that panels
# share are identified by position.
function merge_cube_vertices(panel_points)
    vertices = CubePoint[]
    buckets = Dict{NTuple{3, Int}, Vector{Int}}()

    function vertex_number(x)
        key = floor.(Int, x ./ 1e-3)
        for Δ₁ in -1:1, Δ₂ in -1:1, Δ₃ in -1:1
            for q in get(buckets, key .+ (Δ₁, Δ₂, Δ₃), ())
                d = vertices[q] .- x
                sqrt(cube_dot(d, d)) < 1e-5 && return q
            end
        end
        push!(vertices, x)
        push!(get!(() -> Int[], buckets, key), length(vertices))
        return length(vertices)
    end

    panel_vertices = [map(vertex_number, points) for points in panel_points]

    return vertices, panel_vertices
end

#####
##### The concyclicity solve
#####

# Move `centers` by the least distance such that the four centres around each four-cell vertex are coplanar,
# keeping them on the unit sphere. Return the number of iterations.
function make_concyclic!(centers, vertex_cells, method::Circumcentric)
    Nc = length(centers)
    quads = [cells for cells in vertex_cells if length(cells) == 4]
    Nq = length(quads)
    h = sqrt(4π / Nc)
    scale = 1 / h^3

    for iteration in 1:method.maximum_iterations
        I, J, V = Int[], Int[], Float64[]
        sizehint!(I, 12Nq + 3Nc); sizehint!(J, 12Nq + 3Nc); sizehint!(V, 12Nq + 3Nc)
        g = zeros(Nq + Nc)

        for (r, cells) in enumerate(quads)
            x₁, x₂, x₃, x₄ = centers[cells[1]], centers[cells[2]], centers[cells[3]], centers[cells[4]]
            a, b, c = x₂ .- x₁, x₃ .- x₁, x₄ .- x₁
            g[r] = scale * cube_dot(a, cube_cross(b, c))
            d₂, d₃, d₄ = cube_cross(b, c), cube_cross(c, a), cube_cross(a, b)
            d₁ = .-(d₂ .+ d₃ .+ d₄)
            for (cell, d) in zip(cells, (d₁, d₂, d₃, d₄)), k in 1:3
                push!(I, r); push!(J, 3 * (cell - 1) + k); push!(V, scale * d[k])
            end
        end

        for c in 1:Nc
            r = Nq + c
            g[r] = (cube_dot(centers[c], centers[c]) - 1) / 2
            for k in 1:3
                push!(I, r); push!(J, 3 * (c - 1) + k); push!(V, centers[c][k])
            end
        end

        A = sparse(I, J, V, Nq + Nc, 3Nc)
        y = cholesky(Symmetric(A * A'); shift = 1e-14) \ g
        δ = A' * y

        largest = 0.0
        for c in 1:Nc
            step = (δ[3c-2], δ[3c-1], δ[3c])
            centers[c] = centers[c] .- step
            largest = max(largest, sqrt(cube_dot(step, step)))
        end

        largest < method.tolerance * h && break
        iteration == method.maximum_iterations &&
            error("Circumcentric orthogonalization did not converge: last step $(largest / h) cell widths")
    end

    map!(cube_unit, centers, centers)

    return nothing
end

#####
##### Geometry of the circumcentric cube
#####

# Snap round-off to zero so that the longitude of a pole is the same as on the conformal grid
function cube_longitude_latitude(x)
    x, y, z = map(a -> abs(a) < 1e-12 ? 0.0 : a, x)
    φ, λ = cartesian_to_lat_lon(x, y, z)
    λ = λ == -180 ? 180.0 : λ
    return λ, φ
end

"""
    circumcentric_cube_geometry(method, panel_centers, panel_points, radius)

Return the coordinates and horizontal metrics of the circumcentric cubed sphere as a vector (one per panel) of
named tuples of arrays, indexed `1:N` or `1:N+1` according to their location. `panel_centers[p]` (`N × N`) and
`panel_points[p]` (`(N+1) × (N+1)`) are the cell centres and vertices of the conformal cube on the unit sphere.
"""
function circumcentric_cube_geometry(method::Circumcentric, panel_centers, panel_points, radius)
    N = size(first(panel_centers), 1)
    Nc = 6N^2

    vertices, V = merge_cube_vertices(panel_points)
    length(vertices) == 6N^2 + 2 || error("found $(length(vertices)) cube vertices, expected $(6N^2 + 2)")
    Nv = length(vertices)

    cell(p, i, j) = (p - 1) * N^2 + (j - 1) * N + i
    centers = Vector{CubePoint}(undef, Nc)
    cell_vertices = Vector{NTuple{4, Int}}(undef, Nc)
    vertex_cells = [Int[] for _ in 1:Nv]

    for p in 1:6, j in 1:N, i in 1:N
        c = cell(p, i, j)
        centers[c] = panel_centers[p][i, j]
        cell_vertices[c] = (V[p][i, j], V[p][i+1, j], V[p][i+1, j+1], V[p][i, j+1])
        for q in cell_vertices[c]
            push!(vertex_cells[q], c)
        end
    end

    for q in 1:Nv
        vertex_cells[q] = counterclockwise(vertices[q], vertex_cells[q], centers)
    end

    # The edges: the two cells and the two vertices of each
    edge_number = Dict{Tuple{Int, Int}, Int}()
    edge_vertices = Tuple{Int, Int}[]
    edge_cells = Vector{Int}[]
    vertex_edges = [Int[] for _ in 1:Nv]

    for c in 1:Nc, n in 1:4
        a, b = cell_vertices[c][n], cell_vertices[c][mod1(n+1, 4)]
        e = get!(edge_number, minmax(a, b)) do
            push!(edge_vertices, minmax(a, b))
            push!(edge_cells, Int[])
            e = length(edge_vertices)
            push!(vertex_edges[a], e)
            push!(vertex_edges[b], e)
            e
        end
        push!(edge_cells[e], c)
    end

    all(cells -> length(cells) == 2, edge_cells) || error("the cube is not closed")

    make_concyclic!(centers, vertex_cells, method)

    # Vertices at the circumcentres of the surrounding centres
    for q in 1:Nv
        cells = vertex_cells[q]
        x₁, x₂, x₃ = centers[cells[1]], centers[cells[2]], centers[cells[3]]
        n = length(cells) == 4 ? cube_cross(x₃ .- x₁, centers[cells[4]] .- x₂) : cube_cross(x₂ .- x₁, x₃ .- x₁)
        n = cube_unit(n)
        vertices[q] = cube_dot(n, vertices[q]) > 0 ? n : .-n
    end

    face_point = [cube_unit(centers[a] .+ centers[b]) for (a, b) in edge_cells]
    dual_length = [cube_arc(centers[a], centers[b]) for (a, b) in edge_cells]
    side_length = [cube_arc(vertices[a], vertices[b]) for (a, b) in edge_vertices]

    dual_area = [cube_polygon_area(vertices[q], centers[vertex_cells[q]]) for q in 1:Nv]
    cell_area = [cube_polygon_area(centers[c], [vertices[q] for q in cell_vertices[c]]) for c in 1:Nc]

    # The distance across vertex q between the two face points that continue the line of edge e
    function across(q, e)
        for f in vertex_edges[q]
            f != e && isdisjoint(edge_cells[f], edge_cells[e]) && return cube_arc(face_point[e], face_point[f])
        end
        return 2 * cube_arc(vertices[q], face_point[e]) # cube vertex
    end

    R = radius

    return map(1:6) do p
        v(i, j) = V[p][i, j]
        ex(i, j) = edge_number[minmax(v(i, j), v(i, j+1))] # edge of the u-face at (i, j)
        ey(i, j) = edge_number[minmax(v(i, j), v(i+1, j))] # edge of the v-face at (i, j)

        ccp = [cube_longitude_latitude(centers[cell(p, i, j)]) for i in 1:N, j in 1:N]
        fcp = [cube_longitude_latitude(face_point[ex(i, j)]) for i in 1:N+1, j in 1:N]
        cfp = [cube_longitude_latitude(face_point[ey(i, j)]) for i in 1:N, j in 1:N+1]
        ffp = [cube_longitude_latitude(vertices[v(i, j)]) for i in 1:N+1, j in 1:N+1]

        Δxᶠᶜᵃ = [R * dual_length[ex(i, j)] for i in 1:N+1, j in 1:N]
        Δyᶠᶜᵃ = [R * side_length[ex(i, j)] for i in 1:N+1, j in 1:N]
        Δxᶜᶠᵃ = [R * side_length[ey(i, j)] for i in 1:N, j in 1:N+1]
        Δyᶜᶠᵃ = [R * dual_length[ey(i, j)] for i in 1:N, j in 1:N+1]

        Δxᶜᶜᵃ = [R * cube_arc(face_point[ex(i, j)], face_point[ex(i+1, j)]) for i in 1:N, j in 1:N]
        Δyᶜᶜᵃ = [R * cube_arc(face_point[ey(i, j)], face_point[ey(i, j+1)]) for i in 1:N, j in 1:N]

        Δxᶠᶠᵃ = map(Iterators.product(1:N+1, 1:N+1)) do (i, j)
            2 ≤ i ≤ N ? R * cube_arc(face_point[ey(i-1, j)], face_point[ey(i, j)]) :
                        R * across(v(i, j), ey(min(i, N), j))
        end

        Δyᶠᶠᵃ = map(Iterators.product(1:N+1, 1:N+1)) do (i, j)
            2 ≤ j ≤ N ? R * cube_arc(face_point[ex(i, j-1)], face_point[ex(i, j)]) :
                        R * across(v(i, j), ex(i, min(j, N)))
        end

        Azᶜᶜᵃ = [R^2 * cell_area[cell(p, i, j)] for i in 1:N, j in 1:N]
        Azᶠᶠᵃ = [R^2 * dual_area[v(i, j)] for i in 1:N+1, j in 1:N+1]

        (; λᶜᶜᵃ = first.(ccp), λᶠᶜᵃ = first.(fcp), λᶜᶠᵃ = first.(cfp), λᶠᶠᵃ = first.(ffp),
           φᶜᶜᵃ = last.(ccp),  φᶠᶜᵃ = last.(fcp),  φᶜᶠᵃ = last.(cfp),  φᶠᶠᵃ = last.(ffp),
           Δxᶜᶜᵃ, Δxᶠᶜᵃ, Δxᶜᶠᵃ, Δxᶠᶠᵃ,
           Δyᶜᶜᵃ, Δyᶠᶜᵃ, Δyᶜᶠᵃ, Δyᶠᶠᵃ,
           Azᶜᶜᵃ, Azᶠᶜᵃ = Δxᶠᶜᵃ .* Δyᶠᶜᵃ, Azᶜᶠᵃ = Δxᶜᶠᵃ .* Δyᶜᶠᵃ, Azᶠᶠᵃ)
    end
end
