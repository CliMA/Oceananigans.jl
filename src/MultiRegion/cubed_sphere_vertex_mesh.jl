#####
##### The cells and faces around the cube vertices with the panels joined, from the positions of the nodes on the unit sphere,
##### and linear operators on them. Used on the CPU to compute weights once.
#####

# ids sorted counterclockwise about o
function counterclockwise(o, points, ids)
    e₁, e₂ = tangent_basis(o)
    return ids[sortperm([atan(dot³(p, e₂), dot³(p, e₁)) for p in points])]
end

#####
##### The cells around the vertices, with the panels joined
#####

struct PatchMesh
    vertices :: Vector{Point}
    centers :: Vector{Point}
    cell_faces :: Vector{NTuple{4, Int}}      # opposite faces are 1 and 2, 3 and 4
    face_points :: Vector{Point}
    face_ends :: Vector{NTuple{2, Int}}
    face_cells :: Vector{NTuple{2, Int}}      # in the direction of the stored velocity; 0 outside the patch
    face_normals :: Vector{Point}
    face_owners :: Vector{NTuple{4, Int}}     # (panel, i, j, 1 for u or 2 for v), with 1 ≤ i, j ≤ N
    cell_owners :: Vector{NTuple{3, Int}}
    vertex_owners :: Vector{NTuple{3, Int}}   # one panel's (panel, i, j), with 1 ≤ i, j ≤ N+1
    vertex_faces :: Vector{Vector{Int}}
    vertex_signs :: Vector{Vector{Float64}}   # of the faces in the counterclockwise circulation
    vertex_cells :: Vector{Vector{Int}}
end

# Identify points that two panels share. Panels store them with separate roundoff
struct PointFinder
    buckets :: Dict{NTuple{3, Int}, Vector{Int}}
    points :: Vector{Point}
end

PointFinder() = PointFinder(Dict{NTuple{3, Int}, Vector{Int}}(), Point[])

function find_or_add!(finder, x; width = 1e-3, tolerance = 1e-5)
    first_key, last_key = floor.(Int, (x .- tolerance) ./ width), floor.(Int, (x .+ tolerance) ./ width)
    for a in first_key[1]:last_key[1], b in first_key[2]:last_key[2], c in first_key[3]:last_key[3], n in get(finder.buckets, (a, b, c), ())
        norm³(finder.points[n] .- x) < tolerance && return n, false
    end
    push!(finder.points, x)
    push!(get!(() -> Int[], finder.buckets, floor.(Int, x ./ width)), length(finder.points))
    return length(finder.points), true
end

# The cells within a square of `width` cells at each panel corner
function PatchMesh(grid, width)
    N = size(getregion(grid, 1), 1)
    return PatchMesh((p, i, j) -> min(i - 1, N - i) < width && min(j - 1, N - j) < width, grid)
end

# The cells (i, j) of panel p where `near(p, i, j)`
function PatchMesh(near::Function, grid)
    N = size(getregion(grid, 1), 1)

    vertices, faces = PointFinder(), PointFinder()
    centers, cell_faces, cell_owners = Point[], NTuple{4, Int}[], NTuple{3, Int}[]
    face_ends, face_normals, face_owners, adjacent = NTuple{2, Int}[], Point[], NTuple{4, Int}[], Vector{Int}[]
    vertex_owners = NTuple{3, Int}[]

    for p in 1:6
        g = on_architecture(CPU(), getregion(grid, p))
        node(λ, φ, i, j) = cartesian(Float64(λ[i, j]), Float64(φ[i, j]))

        function vertex(i, j)
            q, new = find_or_add!(vertices, node(g.λᶠᶠᵃ, g.φᶠᶠᵃ, i, j))
            new && push!(vertex_owners, (p, i, j))
            return q
        end

        function face(i, j, d)
            r = d == 1 ? node(g.λᶠᶜᵃ, g.φᶠᶜᵃ, i, j) : node(g.λᶜᶠᵃ, g.φᶜᶠᵃ, i, j)
            f, new = find_or_add!(faces, r)
            a, b = vertex(i, j), d == 1 ? vertex(i, j + 1) : vertex(i + 1, j)
            t = unit³(tangent³(vertices.points[b] .- vertices.points[a], r))
            n = d == 1 ? cross³(t, r) : cross³(r, t)

            if new
                push!(face_ends, (a, b)); push!(face_normals, n); push!(face_owners, (p, i, j, d)); push!(adjacent, Int[])
            elseif i <= N && j <= N     # this panel stores the velocity
                face_ends[f], face_normals[f], face_owners[f] = (a, b), n, (p, i, j, d)
            end

            return f
        end

        for j in 1:N, i in 1:N
            near(p, i, j) || continue
            push!(centers, node(g.λᶜᶜᵃ, g.φᶜᶜᵃ, i, j))
            push!(cell_owners, (p, i, j))
            push!(cell_faces, (face(i, j, 1), face(i+1, j, 1), face(i, j, 2), face(i, j+1, 2)))
            for f in cell_faces[end]
                push!(adjacent[f], length(centers))
            end
        end
    end

    face_cells = map(eachindex(face_ends)) do f
        length(adjacent[f]) == 2 || return (0, 0)
        a, b = adjacent[f]
        return dot³(centers[b] .- centers[a], face_normals[f]) > 0 ? (a, b) : (b, a)
    end

    vertex_faces = [Int[] for _ in vertices.points]
    for f in eachindex(face_ends), q in face_ends[f]
        push!(vertex_faces[q], f)
    end

    vertex_signs = [[sign(dot³(r, cross³(faces.points[f] .- r, face_normals[f]))) for f in vertex_faces[q]]
                    for (q, r) in enumerate(vertices.points)]

    vertex_cells = [counterclockwise(r, centers[ids], ids)
                    for (r, ids) in zip(vertices.points, [unique(c for f in fs for c in adjacent[f]) for fs in vertex_faces])]

    return PatchMesh(vertices.points, centers, cell_faces, faces.points, face_ends, face_cells, face_normals,
                     face_owners, cell_owners, vertex_owners, vertex_faces, vertex_signs, vertex_cells)
end

interior_face(m, f) = m.face_cells[f] != (0, 0)
interior_vertex(m, q) = all(f -> interior_face(m, f), m.vertex_faces[q])
cell_vertices(m, c) = unique(q for f in m.cell_faces[c] for q in m.face_ends[f])

# where three faces meet
cube_vertices(m) = [q for q in eachindex(m.vertices) if length(m.vertex_faces[q]) == 3 && interior_vertex(m, q)]

function edges_to_cube_vertex(m)
    vertices = cube_vertices(m)
    length(vertices) == 8 || error("found $(length(vertices)) cube vertices instead of 8")
    return edges_to(m, vertices)
end

# number of edges to the nearest of `vertices`
function edges_to(m, vertices)
    distance = fill(typemax(Int), length(m.vertices))
    front = copy(vertices)
    distance[front] .= 0
    steps = 0

    while !isempty(front)
        steps += 1
        next = Int[]
        for q in front, f in m.vertex_faces[q], p in m.face_ends[f]
            distance[p] > steps && (distance[p] = steps; push!(next, p))
        end
        front = next
    end

    return distance
end

#####
##### Linear operators on circulations c = (line mean) × (length of the center line)
#####

const Row = Vector{Pair{Int, Float64}}

struct PatchGeometry
    mesh :: PatchMesh
    length :: Vector{Float64}          # of the center line: two great-circle arcs that meet at the face point
    rotation :: Vector{Point}          # the circulation of the rotation Ω × r is dot(Ω, rotation)
    direction :: Vector{Point}         # from the first to the second cell center
    middle :: Vector{Point}
    face_width :: Vector{Float64}
end

function PatchGeometry(m)
    F = eachindex(m.face_points)
    ends(f) = (m.centers[m.face_cells[f][1]], m.centers[m.face_cells[f][2]])
    on_interior(g, default) = [interior_face(m, f) ? g(f) : default for f in F]
    zero³ = (0.0, 0.0, 0.0)

    len = on_interior(0.0) do f
        a, b = ends(f)
        arc(a, m.face_points[f]) + arc(m.face_points[f], b)
    end

    # ∫ r × dr along an arc from x to y
    arc_vector(x, y) = arc(x, y) .* unit³(cross³(x, y))
    rotation = on_interior(zero³) do f
        a, b = ends(f)
        arc_vector(a, m.face_points[f]) .+ arc_vector(m.face_points[f], b)
    end

    direction = on_interior(f -> unit³(ends(f)[2] .- ends(f)[1]), zero³)
    middle = on_interior(f -> unit³(ends(f)[1] .+ ends(f)[2]), zero³)
    width = [arc(m.vertices[a], m.vertices[b]) for (a, b) in m.face_ends]

    return PatchGeometry(m, len, rotation, direction, middle, width)
end

rotation_value(row, vectors) = reduce((x, y) -> x .+ y, (w .* vectors[f] for (f, w) in row); init = (0.0, 0.0, 0.0))

function collect_row(entries)
    row = Dict{Int, Float64}()
    for (f, w) in entries
        row[f] = get(row, f, 0.0) + w
    end
    return sort!([f => w for (f, w) in row if w != 0]; by = first)
end

# Circulation around the dual cell of vertex q, divided by its area
function vorticity_row(g, q)
    m = g.mesh
    r = m.vertices[q]
    points = vcat(m.centers[m.vertex_cells[q]], m.face_points[m.vertex_faces[q]])
    ring = points[counterclockwise(r, points, collect(eachindex(points)))]
    area = abs(sum(triangle_area(r, ring[n], ring[mod1(n + 1, end)]) for n in eachindex(ring)))
    return Row([f => s / area for (f, s) in zip(m.vertex_faces[q], m.vertex_signs[q])])
end

# Without the metric operator each face keeps half of (face width) / (length of the center line)
function patch_flux_piece(g::PatchGeometry, q, with_metric_operator)
    m = g.mesh
    faces = m.vertex_faces[q]
    with_metric_operator || return Matrix(Diagonal([g.face_width[f] / g.length[f] / 2 for f in faces]))
    return flux_piece(m.vertices[q], [m.centers[collect(m.face_cells[f])] for f in faces], m.vertex_signs[q])
end

function flux_row(g, pieces, f)
    entries = Pair{Int, Float64}[]
    for q in g.mesh.face_ends[f]
        faces = g.mesh.vertex_faces[q]
        n = findfirst(==(f), faces)
        append!(entries, faces .=> pieces[q][n, :])
    end
    return collect_row(entries)
end
