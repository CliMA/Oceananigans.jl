#####
##### Weights of `VertexFrames` near the cube vertices, computed once on the CPU from the positions of the
##### nodes on the unit sphere.
#####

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

other(pair, n) = only(p for p in pair if p != n)

# The faces crossed by the grid line that leaves cell c through face f
function faces_along_line(m, c, f, n)
    faces = [f]
    while length(faces) < n
        c = other(m.face_cells[f], c)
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

continuing_face(m, e, q) = only(f for f in m.vertex_faces[q] if isempty(intersect(m.face_cells[f], m.face_cells[e])))

# The vertices on the grid line through face e, starting from its end vertex q
function vertices_along_line(m, e, q, n)
    vertices = [q]
    while length(vertices) < n
        e = continuing_face(m, e, q)
        q = other(m.face_ends[e], q)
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
##### The fraction of the fitted values over an immersed boundary
#####

# Number of levels, from the bottom, at which each face of the mesh is solid
function solid_levels(grid::ImmersedBoundaryGrid, m)
    panels = [on_architecture(CPU(), getregion(grid, p)) for p in 1:6]
    Nz = size(panels[1], 3)
    return map(m.face_owners) do (p, i, j, d)
        location = d == 1 ? (Face(), Center(), Center()) : (Center(), Face(), Center())
        count(k -> immersed_peripheral_node(i, j, k, panels[p], location...), 1:Nz)
    end
end

# Number of solid levels of each cell of the mesh
function solid_cell_levels(grid::ImmersedBoundaryGrid, m, cells)
    panels = [on_architecture(CPU(), getregion(grid, p)) for p in 1:6]
    Nz = size(panels[1], 3)
    return [((p, i, j) = m.cell_owners[c]; count(k -> immersed_cell(i, j, k, panels[p]), 1:Nz)) for c in cells]
end

read_faces(row) = (f for (f, _) in row)

# `cell_solid` and `face_solid` are the highest level at which the fits of each cell and face read a solid point, and
# `cell_floor` and `face_floor` the number of levels at which the cell and face themselves are solid.
# A face takes the mean of its two cells, but native values where its own fits read a solid point
function face_fractions(m, cells, faces, cell_fraction, reads_solid)
    index = Dict(c => n for (n, c) in enumerate(cells))
    of_cell(c, k) = haskey(index, c) ? cell_fraction[index[c], k] : 1.0
    return [reads_solid(n, k) ? 0.0 : (of_cell(m.face_cells[f][1], k) + of_cell(m.face_cells[f][2], k)) / 2
            for (n, f) in enumerate(faces), k in axes(cell_fraction, 2)]
end

# The fraction of a cell rises from 0 where its fits read solid to 1 `blend_levels` levels higher, and likewise around it
function fitted_fractions(fitting::LevelwiseFitting, m, cells, faces, cell_solid, face_solid, cell_floor, face_floor, Nz)
    width = fitting.blend_levels
    index = Dict(c => n for (n, c) in enumerate(cells))
    cell_fraction = ones(length(cells), Nz)

    for (source, c) in enumerate(cells)
        cell_solid[source] > 0 || continue
        front, visited = [c], Set(c)
        for r in 0:width-1
            for d in front
                n = get(index, d, 0)
                n == 0 || (cell_fraction[n, :] .= min.(cell_fraction[n, :], clamp.(((1:Nz) .- cell_solid[source] .+ r) ./ width, 0, 1)))
            end
            front = [d for b in front for f in m.cell_faces[b] for d in m.face_cells[f] if d != 0 && !(d in visited)]
            union!(visited, front)
        end
    end

    return cell_fraction, face_fractions(m, cells, faces, cell_fraction, (n, k) -> k <= face_solid[n])
end

function fitted_fractions(::ColumnwiseFitting, m, cells, faces, cell_solid, face_solid, cell_floor, face_floor, Nz)
    cell_fraction = [Float64(cell_solid[n] <= cell_floor[n]) for n in eachindex(cells), k in 1:Nz]
    return cell_fraction, face_fractions(m, cells, faces, cell_fraction, (n, k) -> face_solid[n] > face_floor[n])
end

fitted_fractions(::NoFitting, m, cells, faces, cell_solid, face_solid, cell_floor, face_floor, Nz) =
    zeros(length(cells), Nz), zeros(length(faces), Nz)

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

struct VertexPatch{S, L, T, A, F, W, Q, X}
    boundary_scheme :: W         # the scheme whose stencils the native reconstructions read
    face_fraction :: Q           # of the fitted values, (row, k); `nothing` without an immersed boundary
    cell_fraction :: Q
    transports :: X              # `(u, v)` transports across center lines, kept for the blend over an immersed boundary
    circulation :: S             # line-mean velocities to relative vorticity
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
    vertex_points :: T
    planetary_vorticity :: F
    velocity :: A                # buffers, (row, k)
    vorticity :: A
end

Base.summary(p::VertexPatch) = string("VertexPatch with ", size(p.face_targets, 2), " faces and ",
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

function VertexPatch(grid, boundary_scheme, s)
    (; radius, fade_radius, planetary_vorticity, immersed_fitting) = s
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

    vorticity_rows = Dict(q => vorticity_row(g, q) for q in eachindex(m.vertices) if interior_vertex(m, q))

    vorticity_correction = Vector{Row}(undef, length(faces))
    vorticity_samples = Vector{Row}(undef, 6length(faces))
    velocity_samples = Vector{Row}(undef, 12length(cells))

    Threads.@threads for n in eachindex(faces)
        f = faces[n]
        λ = fraction(m.face_ends[f])
        samples = vorticity_sample_rows(g, f)
        vorticity_samples[6n-5:6n] .= λ == 1 ? samples : blend.(λ, samples, native_vorticity_sample_rows(g, f))
        # the two-point mean of the native samples needs no correction
        middle = [q => -w / 2 for k in 3:4 for (q, w) in samples[k]]
        vorticity_correction[n] = Row([q => λ * w for (q, w) in collect_row(vcat(face_vorticity_row(g, vorticity_rows, f), middle))])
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

    velocity_rows = [rescale(row, f -> 1 / g.length[f]) for row in velocity_samples]

    vertex_numbers = renumbering(vorticity_samples, vorticity_correction)
    vertices = sort!(collect(keys(vertex_numbers)); by = q -> vertex_numbers[q])
    circulation = [rescale(vorticity_rows[q], _ -> 1 / R) for q in vertices]
    face_numbers = renumbering(circulation, velocity_rows)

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

    face_fraction, cell_fraction, transports = nothing, nothing, nothing
    if grid isa ImmersedBoundaryGrid
        solid = solid_levels(grid, m)
        highest(rows) = maximum(solid[f] for row in rows for f in read_faces(row); init = 0)
        cell_solid = [highest(view(velocity_samples, 12n-11:12n)) for n in eachindex(cells)]
        face_solid = map(eachindex(faces)) do n
            highest(vorticity_rows[q] for row in (view(vorticity_samples, 6n-5:6n)..., vorticity_correction[n]) for (q, _) in row)
        end
        face_floor = [solid[f] for f in faces]
        fractions = fitted_fractions(immersed_fitting, m, cells, faces, cell_solid, face_solid,
                                     solid_cell_levels(grid, m, cells), face_floor, Nz)
        cell_fraction, face_fraction = map(a -> on_architecture(arch, FT.(a)), fractions)
        transports = (u = XFaceField(grid), v = YFaceField(grid))
    end

    return VertexPatch(boundary_scheme, face_fraction, cell_fraction, transports,
                       stencils(circulation, face_numbers),
                       stencils(vorticity_samples, vertex_numbers), stencils(vorticity_correction, vertex_numbers),
                       stencils(velocity_rows, face_numbers),
                       panel_points(arch, sort!(points(1))), panel_points(arch, sort!(points(2))),
                       panel_points(arch, targets(1)), panel_points(arch, targets(2)),
                       panel_points(arch, cell_points),
                       array_points(grid, length(face_numbers), (points(1), points(2))),
                       array_points(grid, length(faces), (targets(1), targets(2))),
                       array_points(grid, length(cells), (cell_points,)),
                       array_points(grid, length(vertices), ([(m.vertex_owners[q]..., n) for (n, q) in enumerate(vertices)],)),
                       on_architecture(arch, FT.(f_vertices)),
                       buffer(length(face_numbers)), buffer(length(vertices)))
end

#####
##### Transports across center lines, at every face
#####

# The faces that the transport at a u or v face reads, as (m, n, 1 for ũ or 2 for ṽ): the face, the two opposite to it in its two
# cells, the four others of these cells, and the two that continue it along the grid line
const u_transport_points = ((0, 0, 1), (-1, 0, 1), (1, 0, 1), (-1, 0, 2), (0, 0, 2), (-1, 1, 2), (0, 1, 2), (0, -1, 1), (0, 1, 1))
const v_transport_points = map(((m, n, d),) -> (n, m, 3 - d), u_transport_points)

# to the left of the center line of face e
function transports(flows::LinearFlows, g, e)
    (; s, t, h) = flows
    a, b = g.mesh.centers[collect(g.mesh.face_cells[e])]
    p = g.mesh.face_points[e]
    strains = (0.0, 0.0, 0.0)
    for (start, stop) in ((a, p), (p, b))
        θ = arc(start, stop)
        n = unit³(cross³(cross³(start, stop), start))
        for (ξ, w) in three_gauss_points
            α = θ * (1 + ξ) / 2
            r = cos(α) .* start .+ sin(α) .* n
            left = cross³(r, cos(α) .* n .- sin(α) .* start)
            x, y, sˡ, tˡ = dot³(r, s) / h, dot³(r, t) / h, dot³(s, left), dot³(t, left)
            strains = strains .+ (θ * w) .* (x * sˡ + y * tˡ, x * sˡ - y * tˡ, y * sˡ + x * tˡ)
        end
    end
    return (rotations(flows, a .- b)..., strains...)    # the stream function of a rotation is linear in the position
end

# Transport to the left of the center line of face e, from the volume fluxes through up to nine faces. The weights are those of the mean of
# the four faces that share a vertex with e and belong to its two cells, and if `exact`, plus the smallest change that makes the transport exact for the six
# flows that are linear in the tangent plane. Without the two faces that continue e, a rotation about e and the strain 2xy have almost the
# same fluxes, and the weights that tell them apart are large
function transport_row(g, flux_rows, e, exact; tolerance = 1e-2)
    m = g.mesh
    a, b = m.face_cells[e]
    left = cross³(g.middle[e], g.direction[e])
    cell_faces = unique(f for c in (a, b) for f in m.cell_faces[c])
    faces = unique(vcat(cell_faces, [f for q in m.face_ends[e] for f in m.vertex_faces[q]]))
    crosses(f) = f != e && f in cell_faces && !isempty(intersect(m.face_ends[f], m.face_ends[e]))
    weights = [crosses(f) ? sign(dot³(m.face_normals[f], left)) / 4 : 0.0 for f in faces]
    exact || return Row(faces .=> weights)

    flows = LinearFlows(g, e, 1.0)
    M = zeros(6, length(faces))
    for (n, f) in enumerate(faces)
        M[:, n] .= combine(flux_rows[f], h -> circulations(flows, g, h)) ./ flows.h
    end
    weights .+= pinv(M; rtol = tolerance) * (collect(transports(flows, g, e)) ./ flows.h .- M * weights)
    return Row(faces .=> weights)
end

# The rows of the quarters of the panels around one cube vertex. A third of them is enough: the three panels are images of each other
struct TransportTable
    numbers :: Vector{FaceNumbers}    # for the eight vertices
    faces :: Matrix{Int}              # 9 × the faces numbered on the first panel; 0 if there are fewer
    weights :: Matrix{Float64}
end

function TransportTable(grid, transport_radius)
    N = size(getregion(grid, 1), 1)
    half = N ÷ 2 + 1
    width = min(half + 5, N)        # the transports read the next faces, whose corrected fluxes read two more
    numbers = [FaceNumbers(N, 2half + 6, corners) for (_, corners) in cube_vertex_corners(grid)]
    corners = first(numbers).corners

    function near(p, i, j)
        k = findfirst(c -> c[1] == p, corners)
        return !isnothing(k) && abs(i - corners[k][2]) < width && abs(j - corners[k][3]) < width
    end

    m = PatchMesh(near, grid)
    g = PatchGeometry(m)
    H = volume_flux_operator(grid)
    interior = [interior_vertex(m, q) for q in eachindex(m.vertices)]
    distance(q) = ((_, i, j) = m.vertex_owners[q]; corner_distance(i, j, N))
    pieces = Vector{Matrix{Float64}}(undef, length(m.vertices))
    Threads.@threads for q in findall(interior)
        pieces[q] = patch_flux_piece(g, q, distance(q) <= H.radius)
    end
    flux_rows = [Row() for _ in m.face_points]
    Threads.@threads for f in eachindex(m.face_points)
        all(q -> interior[q], m.face_ends[f]) && (flux_rows[f] = flux_row(g, pieces, f))
    end
    correct_flux_rows!(flux_rows, m, H.correction)

    number = [face_number(first(numbers), owner) for owner in m.face_owners]
    on_first_panel = number_of_faces(first(numbers)) ÷ 3
    faces, weights = zeros(Int, 9, on_first_panel), zeros(9, on_first_panel)
    Threads.@threads for e in eachindex(number)
        n, σᵉ = number[e]
        1 <= n <= on_first_panel || continue
        _, line, cell = Tuple(CartesianIndices((2, first(numbers).reach + 1, first(numbers).reach + 1))[n])
        line <= half && cell <= half || continue
        row = transport_row(g, flux_rows, e, minimum(distance(q) for q in m.face_ends[e]) <= transport_radius)
        for (l, (f, w)) in enumerate(row)
            nᶠ, σᶠ = number[f]
            faces[l, n], weights[l, n] = nᶠ, w * σᵉ * σᶠ
        end
    end

    return TransportTable(numbers, faces, weights)
end

# Weights of the normal velocities at `u_transport_points` and `v_transport_points` in the transport over the spacing of the cell centers.
# The transport across the center line of a v face is along -x. Near a cube vertex a face may be at two of the points; the first one gets the weight
function build_transport_weights(grid, transport_radius)
    table = TransportTable(grid, transport_radius)
    N = size(getregion(grid, 1), 1)
    FT = eltype(grid)
    halo = Dict(point => (source, sign) for (point, source, sign) in halo_sources(grid, vector_locations; rings = 1))
    panels = [on_architecture(CPU(), getregion(grid, p)) for p in 1:6]
    source(i, j, p, d) = 1 <= i <= N && 1 <= j <= N ? ((i, j, p, d), 1) : get(halo, (i, j, p, d), ((0, 0, 0, 0), 0))
    spacing(i, j, p, d) = Float64(d == 1 ? Δxᶠᶜᶜ(i, j, 1, panels[p]) : Δyᶜᶠᶜ(i, j, 1, panels[p]))
    width((i, j, p, d)) = Float64(d == 1 ? Δyᶠᶜᶜ(i, j, 1, panels[p]) : Δxᶜᶠᶜ(i, j, 1, panels[p]))
    on_first_panel = size(table.faces, 2)
    number(numbers, ((i, j, p, d), sign)) = p == 0 ? (0, 0) : ((n, σ) = face_number(numbers, (p, i, j, d)); (n, σ * sign))

    return ntuple(6) do p
        numbers_at = Dict((i, j) => only(n for n in table.numbers if (p, i, j) in n.corners) for i in (1, N), j in (1, N))
        weights = (zeros(FT, 9, N, N), zeros(FT, 9, N, N))
        Threads.@threads for j in 1:N
            for i in 1:N, d in 1:2
                last_i, last_j = d == 1 ? (N + 2, N + 1) : (N + 1, N + 2)     # i and last_i - i are images
                numbers = numbers_at[(2i <= last_i ? 1 : N, 2j <= last_j ? 1 : N)]
                n, σᵉ = face_number(numbers, (p, i, j, d))
                panel, e = divrem(n - 1, on_first_panel) .+ (0, 1)
                points = map(((m, n, dᵖ),) -> source(i + m, j + n, p, dᵖ), d == 1 ? u_transport_points : v_transport_points)
                candidates = map(s -> number(numbers, s), points)
                for l in 1:9
                    table.faces[l, e] == 0 && continue
                    f = mod1(table.faces[l, e] + panel * on_first_panel, 3on_first_panel)
                    slot = findfirst(c -> c[1] == f, candidates)
                    isnothing(slot) && error("the transport at face $((i, j, p, d)) reads a face that is not next to it")
                    weights[d][slot, i, j] = table.weights[l, e] * σᵉ * candidates[slot][2] * width(first(points[slot])) / spacing(i, j, p, d)
                end
                all(iszero, view(weights[d], :, i, j)) && error("no transport at face $((i, j, p, d))")
            end
        end
        return map(w -> on_architecture(architecture(grid), w), weights)
    end
end
