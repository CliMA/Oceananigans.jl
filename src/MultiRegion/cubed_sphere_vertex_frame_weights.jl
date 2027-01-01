#####
##### Weights of `VertexFrames` near the cube vertices, computed once on the CPU from the positions of the
##### nodes on the unit sphere.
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
    key = floor.(Int, x ./ width)
    for a in -1:1, b in -1:1, c in -1:1, n in get(finder.buckets, key .+ (a, b, c), ())
        norm³(finder.points[n] .- x) < tolerance && return n, false
    end
    push!(finder.points, x)
    push!(get!(() -> Int[], finder.buckets, key), length(finder.points))
    return length(finder.points), true
end

function PatchMesh(grid, width)
    N = size(getregion(grid, 1), 1)
    near(i, j) = min(i - 1, N - i) < width && min(j - 1, N - j) < width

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
            near(i, j) || continue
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

# number of edges to the nearest cube vertex, where three faces meet
function edges_to_cube_vertex(m)
    distance = fill(typemax(Int), length(m.vertices))
    front = [q for q in eachindex(m.vertices) if length(m.vertex_faces[q]) == 3 && interior_vertex(m, q)]
    length(front) == 8 || error("found $(length(front)) cube vertices instead of 8")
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
    ring = vcat(m.centers[m.vertex_cells[q]], m.face_points[m.vertex_faces[q]])
    ring = ring[counterclockwise(r, ring, collect(eachindex(ring)))]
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

# Circulation along, and transport to the left of, the center line of face f, for the six flows that are linear in the plane
# tangent at o: the rotations about s, t and o, which are exact rotations of the sphere, and the gradients of x² + y², x² - y²
# and x y, where x and y are the distances from o along s and t in units of h
function linear_flow_functionals(g, f, o, s, t, h)
    a, b = g.mesh.centers[collect(g.mesh.face_cells[f])]
    p = g.mesh.face_points[f]
    x(r) = dot³(r, s) / h
    y(r) = dot³(r, t) / h
    potentials(r) = (x(r)^2 + y(r)^2, x(r)^2 - y(r)^2, x(r) * y(r)) ./ 2
    gradients(r) = (x(r) .* s .+ y(r) .* t, x(r) .* s .- y(r) .* t, (y(r) .* s .+ x(r) .* t) ./ 2)

    transports = zeros(3)
    for (start, stop) in ((a, p), (p, b))
        θ = arc(start, stop)
        n = unit³(cross³(cross³(start, stop), start))
        for (ξ, w) in three_gauss_points
            α = θ * (1 + ξ) / 2
            r = cos(α) .* start .+ sin(α) .* n
            left = cross³(r, cos(α) .* n .- sin(α) .* start)
            transports .+= (θ * w) .* dot³.(gradients(r), Ref(left))
        end
    end

    rotations(v) = [dot³(v, s), dot³(v, t), dot³(v, o) / h]
    return vcat(rotations(g.rotation[f]), collect(h .* (potentials(b) .- potentials(a)))), vcat(rotations(a .- b), transports)
end

# Transport to the left of the center line of face e, from the circulations that the fluxes through the seven faces of its two
# cells read. It starts from the four-face mean, made exact for every rotation with the smallest change of the seven weights. If
# `exact`, the smallest change of the weights of the circulations then makes it exact for all flows that are linear in the tangent
# plane. Without that, its outflow from the cell around a cube vertex is 1.8 times that of a smooth divergent flow, at any resolution
function transport_row(g, flux_rows, e, exact)
    m = g.mesh
    a, b = m.face_cells[e]
    left = cross³(g.middle[e], g.direction[e])
    faces = unique(f for c in (a, b) for f in m.cell_faces[c])
    crosses(f) = isempty(intersect(m.face_ends[f], m.face_ends[e])) == false && f != e
    w = [crosses(f) ? sign(dot³(m.face_normals[f], left)) / 4 : 0.0 for f in faces]
    combine(w) = collect_row(h => wᶠ * wʰ for (f, wᶠ) in zip(faces, w) for (h, wʰ) in flux_rows[f])
    exact || return combine(w)

    M = reduce(hcat, [vector(rotation_value(flux_rows[f], g.rotation)) for f in faces])
    target = vector(m.centers[a] .- m.centers[b])
    w .+= pinv(M) * (target - M * w)
    row = combine(w)

    o, h = m.face_points[e], g.length[e]
    s = unit³(tangent³(g.direction[e], o))
    functionals(f) = linear_flow_functionals(g, f, o, s, cross³(o, s), h)
    M = reduce(hcat, [first(functionals(f)) for (f, _) in row])
    weights = last.(row)
    weights .+= M' * (Symmetric(M * M') \ (last(functionals(e)) - M * weights))
    return Row(first.(row) .=> weights)
end

# Two-point vorticity mean at face e, plus the smallest change over the six vertices of its two cells that makes
# (transport) × (vorticity) exact for every rotation
function face_vorticity_row(g, vorticity_rows, e)
    m = g.mesh
    a, b = m.face_cells[e]
    vertices = unique(vcat(cell_vertices(m, a), cell_vertices(m, b)))
    w = [q in m.face_ends[e] ? 0.5 : 0.0 for q in vertices]
    M = reduce(hcat, [vector(rotation_value(vorticity_rows[q], g.rotation)) for q in vertices])
    w .+= pinv(M) * (vector(m.centers[a] .+ m.centers[b]) - M * w)
    return Row(vertices .=> w)
end

#####
##### Fits of quadratic polynomials
#####

const velocity_fit_faces = 28
const vorticity_fit_vertices = 14

monomials(x, y) = (1.0, x, y, x^2, x * y, y^2)

struct LocalFrame
    origin :: Point
    s :: Point          # the two orthogonal directions
    t :: Point
    scale :: Float64
end

coordinates(frame, r) = (dot³(r, frame.s) / frame.scale, dot³(r, frame.t) / frame.scale)

# Mean along the arc from a to b of the tangential component of each quadratic vector field
function arc_functional(frame, a, b)
    θ = arc(a, b)
    n = unit³(cross³(cross³(a, b), a))
    values = zeros(12)
    for (ξ, w) in three_gauss_points
        s = θ * (1 + ξ) / 2
        r = cos(s) .* a .+ sin(s) .* n
        d = cos(s) .* n .- sin(s) .* a
        basis = monomials(coordinates(frame, r)...)
        for l in 1:6
            values[l] += w * basis[l] * dot³(d, frame.s)
            values[l + 6] += w * basis[l] * dot³(d, frame.t)
        end
    end
    return values
end

# Mean along the center line of face f
function face_functional(frame, g, f)
    a, b = g.mesh.centers[collect(g.mesh.face_cells[f])]
    p = g.mesh.face_points[f]
    ℓ₁, ℓ₂ = arc(a, p), arc(p, b)
    return (ℓ₁ .* arc_functional(frame, a, p) .+ ℓ₂ .* arc_functional(frame, p, b)) ./ (ℓ₁ + ℓ₂)
end

# The weights w with the smallest sum of (penalty w)² that satisfy functionals' w = target. A sample that nearly
# coincides with a native value takes that value
function minimum_norm_weights(functionals, penalty, target)
    W = functionals ./ penalty .^ 2
    return W * (Symmetric(functionals' * W) \ target)
end

# cells within `rings` steps, across faces, of `cells`
function neighborhood(m, cells; rings = 5)
    found = Set(cells)
    front = collect(cells)
    for _ in 1:rings
        next = Int[]
        for c in front, f in m.cell_faces[c], d in m.face_cells[f]
            d == 0 || d in found || (push!(found, d); push!(next, d))
        end
        front = next
    end
    return sort!(collect(found))
end

# Line mean from a to b of the velocity component along the line, as weights of the native line means
function velocity_sample_row(frame, g, faces, functionals, a, b, along)
    middle = unit³(a .+ b)
    distance = [norm³(middle .- g.middle[f]) / frame.scale for f in faces]
    misalignment = [1 - min(1.0, dot³(g.direction[f], along)^2) for f in faces]
    nearest = partialsortperm(distance, 1:velocity_fit_faces)
    penalty = 1e-2 .+ distance[nearest] .^ 2 .+ misalignment[nearest]
    w = minimum_norm_weights(functionals[nearest, :], penalty, arc_functional(frame, a, b))
    return Row(faces[nearest] .=> w)
end

great_circle(origin, direction, s) = cos(s) .* origin .+ sin(s) .* direction

# Six samples along each of two orthogonal lines through the center of cell c. The lines are the orthogonal pair
# closest to the two grid directions
function kinetic_energy_rows(g, c)
    m = g.mesh
    w, e, s, n = m.cell_faces[c]
    r = m.centers[c]
    a = unit³(tangent³(g.middle[e] .- g.middle[w], r))
    b = unit³(tangent³(g.middle[n] .- g.middle[s], r))
    d₁, d₂ = unit³(a .+ b), unit³(a .- b)
    along = (unit³(d₁ .+ d₂), unit³(d₁ .- d₂))
    spacing = ((g.length[w] + g.length[e]) / 2, (g.length[s] + g.length[n]) / 2)

    frame = LocalFrame(r, along..., (spacing[1] + spacing[2]) / 2)
    faces = [f for f in unique(f for d in neighborhood(m, (c,)) for f in m.cell_faces[d]) if interior_face(m, f)]
    functionals = permutedims(reduce(hcat, [face_functional(frame, g, f) for f in faces]))

    return [velocity_sample_row(frame, g, faces, functionals,
                                great_circle(r, along[l], (k - 4) * spacing[l]),
                                great_circle(r, along[l], (k - 3) * spacing[l]), along[l]) for l in 1:2 for k in 1:6]
end

# Six vorticity samples on the line that crosses the center line of face e at a right angle, spaced by the face width
function vorticity_sample_rows(g, e)
    m = g.mesh
    a, b = m.face_cells[e]
    r = g.middle[e]
    t = unit³(cross³(m.centers[a], m.centers[b]))
    frame = LocalFrame(r, cross³(t, r), t, g.length[e])

    vertices = [q for q in unique(q for c in neighborhood(m, (a, b)) for q in cell_vertices(m, c)) if interior_vertex(m, q)]
    functionals = permutedims(reduce(hcat, [collect(monomials(coordinates(frame, m.vertices[q])...)) for q in vertices]))

    return map(1:6) do k
        sample = great_circle(r, t, (k - 3.5) * g.face_width[e])
        distance = [norm³(sample .- m.vertices[q]) / frame.scale for q in vertices]
        nearest = partialsortperm(distance, 1:vorticity_fit_vertices)
        w = minimum_norm_weights(functionals[nearest, :], 1e-2 .+ distance[nearest] .^ 2,
                                 collect(monomials(coordinates(frame, sample)...)))
        Row(vertices[nearest] .=> w)
    end
end

#####
##### The native values that the same formulas read far from the vertices, following the grid lines
#####

# 1 up to `radius`, 0 from `fade_radius`, linear in between
fitted_fraction(distance, radius, fade_radius) =
    distance <= radius ? 1.0 : distance >= fade_radius ? 0.0 : (fade_radius - distance) / (fade_radius - radius)

blend(λ, fitted, native) = λ == 1 ? fitted : collect_row(vcat([q => λ * w for (q, w) in fitted], [q => (1 - λ) * w for (q, w) in native]))

opposite_face(m, c, f) = (n = findfirst(==(f), m.cell_faces[c]); m.cell_faces[c][isodd(n) ? n + 1 : n - 1])

# The faces crossed by the grid line that leaves cell c through face f
function faces_along_line(m, c, f, n)
    faces = [f]
    while length(faces) < n
        c = only(d for d in m.face_cells[f] if d != c)
        f = opposite_face(m, c, f)
        push!(faces, f)
    end
    return faces
end

function native_velocity_sample_rows(g, c)
    m = g.mesh
    w, e, s, n = m.cell_faces[c]
    lines = ((faces_along_line(m, c, w, 3), faces_along_line(m, c, e, 3)), (faces_along_line(m, c, s, 3), faces_along_line(m, c, n, 3)))
    r = m.centers[c]
    return [begin
                along = tangent³(g.middle[after[1]] .- g.middle[before[1]], r)
                f = k <= 3 ? before[4-k] : after[k-3]
                Row([f => sign(dot³(g.direction[f], along))])
            end for (before, after) in lines for k in 1:6]
end

# The vertices on the grid line through face e, starting from its end vertex q
function vertices_along_line(m, e, q, n)
    vertices = [q]
    while length(vertices) < n
        e = only(f for f in m.vertex_faces[q] if isempty(intersect(m.face_cells[f], m.face_cells[e])))
        q = only(p for p in m.face_ends[e] if p != q)
        push!(vertices, q)
    end
    return vertices
end

function native_vorticity_sample_rows(g, e)
    m = g.mesh
    a, b = m.face_cells[e]
    t = cross³(m.centers[a], m.centers[b])
    right, left = sort(collect(m.face_ends[e]); by = q -> dot³(m.vertices[q], t))
    vertices = vcat(reverse(vertices_along_line(m, e, right, 3)), vertices_along_line(m, e, left, 3))
    return [Row([q => 1.0]) for q in vertices]
end

#####
##### Storage
#####

# Row n of the operator is Σ weights[:, n] q[columns[:, n]]; short rows are padded with zero weights
struct FixedStencils{C, W}
    columns :: C
    weights :: W
end

function FixedStencils(arch, FT, rows, renumber)
    width = maximum(length, rows)
    columns = ones(Int32, width, length(rows))
    weights = zeros(FT, width, length(rows))
    for (n, row) in enumerate(rows), (l, (column, weight)) in enumerate(row)
        columns[l, n] = renumber[column]
        weights[l, n] = weight
    end
    return FixedStencils(on_architecture(arch, columns), on_architecture(arch, weights))
end

Adapt.adapt_structure(to, s::FixedStencils) = FixedStencils(adapt(to, s.columns), adapt(to, s.weights))

struct VertexPatch{S, L, T, A, F}
    circulation :: S             # line-mean velocities to relative vorticity
    transport :: S               # line-mean velocities to the transport across the center line over the grid's spacing
    vorticity_samples :: S       # six rows per face
    vorticity_correction :: S    # fitted two-point mean minus the mean of samples 3 and 4
    velocity_samples :: S        # twelve rows per cell
    u_points :: L                # per panel, columns (i, j, buffer row): what to read ...
    v_points :: L
    u_targets :: L               # ... and where the results go
    v_targets :: L
    cell_targets :: L
    velocity_points :: T         # the same for all panels at once, one column per buffer row: `array_position`
    face_targets :: T
    kinetic_energy_targets :: T
    planetary_vorticity :: F
    velocity :: A                # buffers, (row, k)
    vorticity :: A
end

Base.summary(p::VertexPatch) = string("VertexPatch with ", size(p.transport.columns, 2), " faces and ",
                                      size(p.velocity_samples.columns, 2) ÷ 12, " cells")
Base.show(io::IO, p::VertexPatch) = print(io, summary(p))

panel_points(arch, entries) =
    ntuple(p -> on_architecture(arch, reshape(Int32[x for (r, i, j, n) in entries if r == p for x in (i, j, n)], 3, :)), 6)

# Column n of the table belongs to buffer row n
function array_points(grid, number, entries)
    table = zeros(Int32, 2, number)
    for (field, list) in enumerate(entries), (p, i, j, n) in list
        table[:, n] .= array_position(grid, i, j, p, field)
    end
    all(>(0), table) || error("a row near a vertex has no point on the panels")
    return on_architecture(architecture(grid), table)
end

renumbering(rows...) = Dict(old => new for (new, old) in enumerate(sort!(unique(first(e) for list in rows for row in list for e in row))))

function VertexPatch(grid, radius, fade_radius, transport_radius, planetary_vorticity)
    arch = architecture(grid)
    FT = eltype(grid)
    R = Float64(getregion(grid, 1).radius)
    N, _, Nz = size(getregion(grid, 1))
    N >= 12 || throw(ArgumentError("the fits near the vertices need panels of at least 12 × 12 cells"))

    # a fit reaches five cells farther than its target, and its vorticities one more
    m = PatchMesh(grid, max(radius, fade_radius - 1) + 8)
    g = PatchGeometry(m)
    distance = edges_to_cube_vertex(m)
    fraction(vertices) = fitted_fraction(minimum(distance[q] for q in vertices), radius, fade_radius)
    faces = filter(f -> interior_face(m, f) && fraction(m.face_ends[f]) > 0, eachindex(m.face_points))
    cells = filter(c -> fraction(cell_vertices(m, c)) > 0, eachindex(m.centers))

    pieces = Dict(q => patch_flux_piece(g, q, distance[q] <= volume_flux_operator(grid).radius) for q in eachindex(m.vertices) if interior_vertex(m, q))
    vorticity_rows = Dict(q => vorticity_row(g, q) for q in keys(pieces))
    flux_rows = Dict(f => flux_row(g, pieces, f) for f in eachindex(m.face_points) if all(q -> haskey(pieces, q), m.face_ends[f]))

    transport = Vector{Row}(undef, length(faces))
    correction = Vector{Row}(undef, length(faces))
    vorticity_samples = Vector{Row}(undef, 6length(faces))
    velocity_samples = Vector{Row}(undef, 12length(cells))

    Threads.@threads for n in eachindex(faces)
        f = faces[n]
        λ = fraction(m.face_ends[f])
        samples = vorticity_sample_rows(g, f)
        vorticity_samples[6n-5:6n] .= λ == 1 ? samples : blend.(λ, samples, native_vorticity_sample_rows(g, f))
        # the two-point mean of the native samples needs no correction
        middle = [q => -w / 2 for k in 3:4 for (q, w) in samples[k]]
        correction[n] = Row([q => λ * w for (q, w) in collect_row(vcat(face_vorticity_row(g, vorticity_rows, f), middle))])
        transport[n] = transport_row(g, flux_rows, f, minimum(distance[q] for q in m.face_ends[f]) <= transport_radius)
    end

    Threads.@threads for n in eachindex(cells)
        c = cells[n]
        λ = fraction(cell_vertices(m, c))
        samples = kinetic_energy_rows(g, c)
        velocity_samples[12n-11:12n] .= λ == 1 ? samples : blend.(λ, samples, native_velocity_sample_rows(g, c))
    end

    # From circulations on the unit sphere to the velocities the model stores: circulation = u × (grid spacing) / R
    panels = [on_architecture(CPU(), getregion(grid, p)) for p in 1:6]
    metric(gu, gv, f) = ((p, i, j, d) = m.face_owners[f]; Float64(d == 1 ? gu(i, j, 1, panels[p]) : gv(i, j, 1, panels[p])) / R)
    spacing = Dict(f => metric(Δxᶠᶜᶜ, Δyᶜᶠᶜ, f) for f in eachindex(m.face_points) if interior_face(m, f))
    rescale(row, scale) = Row([f => w * spacing[f] * scale(f) for (f, w) in row])

    transport = [rescale(row, _ -> 1 / spacing[f]) for (f, row) in zip(faces, transport)]
    velocity_samples = [rescale(row, f -> 1 / g.length[f]) for row in velocity_samples]

    vertex_numbers = renumbering(vorticity_samples, correction)
    vertices = sort!(collect(keys(vertex_numbers)); by = q -> vertex_numbers[q])
    circulation = [rescale(vorticity_rows[q], _ -> 1 / R) for q in vertices]
    face_numbers = renumbering(circulation, transport, velocity_samples)

    f_vertices = map(vertices) do q
        isnothing(planetary_vorticity) && return 0.0
        p, i, j = m.vertex_owners[q]
        return Float64(fᶠᶠᵃ(i, j, 1, panels[p], planetary_vorticity))
    end

    points(d) = [(p, i, j, n) for (f, n) in face_numbers for (p, i, j, e) in (m.face_owners[f],) if e == d]
    targets(d) = [(p, i, j, n) for (n, f) in enumerate(faces) for (p, i, j, e) in (m.face_owners[f],) if e == d]
    all(o -> o[2] <= N && o[3] <= N, m.face_owners[collect(keys(face_numbers))]) || error("a face near a vertex has no owner")

    cell_points = [(m.cell_owners[c]..., n) for (n, c) in enumerate(cells)]

    stencils(rows, numbers) = FixedStencils(arch, FT, rows, numbers)
    buffer(n) = on_architecture(arch, zeros(FT, n, Nz))

    return VertexPatch(stencils(circulation, face_numbers), stencils(transport, face_numbers),
                       stencils(vorticity_samples, vertex_numbers), stencils(correction, vertex_numbers),
                       stencils(velocity_samples, face_numbers),
                       panel_points(arch, sort!(points(1))), panel_points(arch, sort!(points(2))),
                       panel_points(arch, targets(1)), panel_points(arch, targets(2)),
                       panel_points(arch, cell_points),
                       array_points(grid, length(face_numbers), (points(1), points(2))),
                       array_points(grid, length(faces), (targets(1), targets(2))),
                       array_points(grid, length(cells), (cell_points,)),
                       on_architecture(arch, FT.(f_vertices)),
                       buffer(length(face_numbers)), buffer(length(vertices)))
end

#####
##### Transports on every face
#####

# Weights of the normal velocities on the seven faces of two cells in the transport between their centers: as in
# `transport_row`, but on the panels, from the normal velocities of the rotations about three axes
function build_transport_weights(grid, transport_radius)
    fluxes = (Field{Face, Center, Nothing}(grid), Field{Center, Face, Nothing}(grid))
    velocities = (u = Field{Face, Center, Nothing}(grid), v = Field{Center, Face, Nothing}(grid))
    rotations = map(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))) do axis
        set_line_mean_velocity!(velocities, r -> cross³(axis, r))
        apply_star!(fluxes..., volume_flux_operator(grid), velocities.u, velocities.v, 1)
        fill_halo_regions!(fluxes)
        return map(field -> ntuple(p -> deepcopy(on_architecture(CPU(), getregion(field, p).data)), 6), fluxes)
    end
    return ntuple(p -> panel_transport_weights(grid, p, rotations, transport_radius), 6)
end

function panel_transport_weights(grid, p, rotations, transport_radius)
    g = on_architecture(CPU(), getregion(grid, p))
    FT = eltype(grid)
    N = size(g, 1)
    center(i, j) = cartesian(Float64(g.λᶜᶜᵃ[i, j]), Float64(g.φᶜᶜᵃ[i, j]))
    distance(i, j) = min(i - 1, N + 1 - i) + min(j - 1, N + 1 - j)
    width(i, j, d) = Float64(d == 1 ? Δyᶠᶜᶜ(i, j, 1, g) : Δxᶜᶠᶜ(i, j, 1, g))
    flux(i, j, d) = [Float64(rotation[d][p][i, j, 1]) * width(i, j, d) / g.radius for rotation in rotations]

    # `faces` are (i, j, 1 for ũ or 2 for ṽ); the transport is to the left of the line from center a to center b
    function face_weights(faces, sign, a, b, exact, spacing)
        w = [0, 0, 0, sign, sign, sign, sign] ./ 4
        if exact
            M = reduce(hcat, [flux(face...) for face in faces])
            w .+= pinv(M) * (vector(a .- b) - M * w)
        end
        return [w[n] * width(faces[n]...) / spacing for n in 1:7]
    end

    tu, tv = zeros(FT, 7, N, N), zeros(FT, 7, N, N)
    Threads.@threads for j in 1:N
        for i in 1:N
            exact = min(distance(i, j), distance(i, j+1)) <= transport_radius
            tu[:, i, j] .= face_weights(((i, j, 1), (i-1, j, 1), (i+1, j, 1), (i-1, j, 2), (i, j, 2), (i-1, j+1, 2), (i, j+1, 2)), 1,
                                        center(i-1, j), center(i, j), exact, Δxᶠᶜᶜ(i, j, 1, g))
            exact = min(distance(i, j), distance(i+1, j)) <= transport_radius
            tv[:, i, j] .= face_weights(((i, j, 2), (i, j-1, 2), (i, j+1, 2), (i, j-1, 1), (i, j, 1), (i+1, j-1, 1), (i+1, j, 1)), -1,
                                        center(i, j-1), center(i, j), exact, Δyᶜᶠᶜ(i, j, 1, g))
        end
    end

    return on_architecture(architecture(grid), tu), on_architecture(architecture(grid), tv)
end
