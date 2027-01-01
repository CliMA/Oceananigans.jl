#####
##### A symmetric correction of the seven-face volume fluxes around the cube vertices
#####
##### The seven-face fluxes are exact for uniform flow. Near the cube vertices, where the grid is not smooth, their error for flows
##### that vary linearly does not fall relative to the vorticity with refinement, and a sheared flow without divergence gets one. The
##### correction D adds the circulations of up to 14 more faces, so that the fluxes H + D are close to exact for linear flows too. D is
##### symmetric, as H is: the pressure gradient and the divergence stay adjoint, and H + D defines an energy if it is positive definite.
#####

"""
    LinearFlowCorrection(; inner = 1/30, outer = 1/6)

**Experimental, opt-in.** A `correction` for [`StarVolumeFlux`](@ref) that makes the volume fluxes around the cube vertices nearly exact
for the flows that vary linearly in the tangent plane. It is complete up to `inner` edges from the cube vertices, and goes to zero at `outer` edges,
both as a fraction of the number of cells along a panel edge.
"""
struct LinearFlowCorrection{W, T}
    inner :: Float64
    outer :: Float64
    weights :: W     # a `RegionalCorrection` per panel; `nothing` until in a grid
    table :: T       # a `CorrectionTable`
end

function LinearFlowCorrection(; inner = 1/30, outer = 1/6)
    0 <= inner < outer < 1/2 || throw(ArgumentError("LinearFlowCorrection needs 0 ≤ inner < outer < 1/2"))
    return LinearFlowCorrection(Float64(inner), Float64(outer), nothing, nothing)
end

Base.summary(c::LinearFlowCorrection) = string("LinearFlowCorrection(inner=", c.inner, ", outer=", c.outer, ")")
Base.show(io::IO, c::LinearFlowCorrection) = print(io, summary(c))

Architectures.on_architecture(arch, c::LinearFlowCorrection) = LinearFlowCorrection(c.inner, c.outer, map(w -> on_architecture(arch, w), c.weights), c.table)

panel_correction(::Nothing, p) = nothing
panel_correction(c::LinearFlowCorrection, p) = c.weights[p]

#####
##### Numbers for the faces around a cube vertex
#####

# The eight vertices are images of each other, so the correction is computed around one of them, for faces numbered from the
# vertex: on each of its three panels, counterclockwise, axes x and y point away from the vertex, with y to the left of x
struct FaceNumbers
    N :: Int
    reach :: Int                              # the largest x + y
    corners :: NTuple{3, NTuple{3, Int}}      # (panel, i, j) of the cells at the vertex, counterclockwise
end

number_of_faces(numbers) = 6 * (numbers.reach + 1)^2

# The number of the face that panel p stores at (i, j), for u (d = 1) or v (d = 2), and 1 or -1 if the stored velocity points
# away from the vertex or toward it. The number is 0 outside the reach
function face_number(numbers, (p, i, j, d))
    (; N, reach, corners) = numbers
    k = findfirst(c -> c[1] == p, corners)
    isnothing(k) && return 0, 0
    _, iᶜ, jᶜ = corners[k]
    line = d == 1 ? (iᶜ == 1 ? i - 1 : N + 1 - i) : (jᶜ == 1 ? j - 1 : N + 1 - j)
    cell = d == 1 ? (jᶜ == 1 ? j - 1 : N - j) : (iᶜ == 1 ? i - 1 : N - i)
    line + cell <= reach || return 0, 0
    sign = (d == 1 ? iᶜ : jᶜ) == 1 ? 1 : -1
    along_x = (d == 1) == ((iᶜ == 1) == (jᶜ == 1))
    n, turned = join_number(numbers, along_x, line, cell, k)
    return n, sign * turned
end

# The number of a face across the x axis of panel k or across its y axis, and -1 if its direction is opposite in that number
function join_number((; reach), along_x, line, cell, k)
    sign = 1
    if along_x && line == 0    # on the y axis, which is the x axis of the next panel
        k, along_x, sign = mod1(k + 1, 3), false, -1
    end
    return 1 + (along_x ? 0 : 1) + 2 * (line + (reach + 1) * (cell + (reach + 1) * (k - 1))), sign
end

# The numbers and signs of the image of face n: after a mirror that exchanges the axes of the first panel, and after `turns` thirds of a turn
function image_number(numbers, n, turns, mirror)
    n, along_y = divrem(n - 1, 2)
    n, line = divrem(n, numbers.reach + 1)
    k, cell = divrem(n, numbers.reach + 1)
    k = mirror ? mod(-k, 3) : k
    return join_number(numbers, (along_y == 0) != mirror, line, cell, mod1(k + turns + 1, 3))
end

# The three cells at each of the eight cube vertices
function cube_vertex_corners(grid)
    N = size(getregion(grid, 1), 1)
    found = Tuple{Point, Vector{Tuple{NTuple{3, Int}, Point}}}[]
    for p in 1:6
        g = on_architecture(CPU(), getregion(grid, p))
        for j in (1, N), i in (1, N)
            r = cartesian(Float64(g.λᶠᶠᵃ[i + (i == N), j + (j == N)]), Float64(g.φᶠᶠᵃ[i + (i == N), j + (j == N)]))
            entry = ((p, i, j), cartesian(Float64(g.λᶜᶜᵃ[i, j]), Float64(g.φᶜᶜᵃ[i, j])))
            n = findfirst(v -> norm³(v[1] .- r) < 1e-4, found)
            isnothing(n) ? push!(found, (r, [entry])) : push!(found[n][2], entry)
        end
    end
    length(found) == 8 && all(v -> length(v[2]) == 3, found) || error("the panels do not meet at eight cube vertices")
    return [r => Tuple(cells[n][1] for n in counterclockwise(r, last.(cells), 1:3)) for (r, cells) in found]
end

#####
##### The correction around one vertex
#####

# Row e holds the faces and weights of the circulations in the additional flux through e, both directed away from the vertex
struct CorrectionTable
    numbers :: Vector{FaceNumbers}    # for the eight vertices
    starts :: Vector{Int}
    faces :: Vector{Int}
    weights :: Vector{Float64}
end

row_entries(table, e) = e == 0 ? (1:0) : (table.starts[e]:table.starts[e+1]-1)

# The six flows that are linear in the plane tangent at the middle o of the center line of face e, with size one at the distance h: the
# rotations about s, t and o, which are rotations of the sphere, and the gradients of x² + y², x² - y² and 2xy
struct LinearFlows
    o :: Point
    s :: Point
    t :: Point
    h :: Float64
    uniform_weight :: Float64    # multiplies the first two, uniform at o
end

LinearFlows(g, e, uniform_weight) = LinearFlows(g.middle[e], g.direction[e], cross³(g.middle[e], g.direction[e]), g.length[e], uniform_weight)

rotations((; o, s, t, h, uniform_weight)::LinearFlows, v) = (uniform_weight * dot³(v, s), uniform_weight * dot³(v, t), dot³(v, o) / h)

# along the center line of face f
function circulations(flows::LinearFlows, g, f)
    (; s, t, h) = flows
    a, b = g.mesh.face_cells[f]
    function potentials(r)
        x, y = dot³(r, s) / h, dot³(r, t) / h
        return (x^2 + y^2, x^2 - y^2, 2x * y) .* (h / 2)
    end
    return (rotations(flows, g.rotation[f])..., (potentials(g.mesh.centers[b]) .- potentials(g.mesh.centers[a]))...)
end

# through face f, in the direction of the stored velocity
function volume_fluxes(flows::LinearFlows, g, f)
    (; s, t, h) = flows
    m = g.mesh
    a, b = m.vertices[m.face_ends[f][1]], m.vertices[m.face_ends[f][2]]
    dot³(cross³(b .- a, m.face_points[f]), m.face_normals[f]) < 0 && ((a, b) = (b, a))
    θ = arc(a, b)
    n = unit³(cross³(cross³(a, b), a))
    strains = (0.0, 0.0, 0.0)
    for (ξ, w) in four_gauss_points
        α = θ * (1 + ξ) / 2
        r = cos(α) .* a .+ sin(α) .* n
        normal = cross³(cos(α) .* n .- sin(α) .* a, r)
        x, y, sⁿ, tⁿ = dot³(r, s) / h, dot³(r, t) / h, dot³(s, normal), dot³(t, normal)
        strains = strains .+ (θ * w / 2) .* (x * sⁿ + y * tⁿ, x * sⁿ - y * tⁿ, y * sⁿ + x * tⁿ)
    end
    return (rotations(flows, b .- a)..., strains...)    # the stream function of a rotation is linear in the position
end

combine(row, values) = reduce((x, y) -> x .+ y, (w .* values(f) for (f, w) in row))

# The correction around the cube vertices `vertices`, as triples (e, f, x) with each pair of faces once: the circulation at f enters the flux through e
# with weight x, and that at e the flux through f. Face f can be a partner of e if it touches a vertex of the two cells of e.
#
# The weights x are the smallest that bring the fluxes of the six linear flows from those of `flux_rows` to their exact values, at all faces up
# to `inner` edges from the nearest of them; between `inner` and `outer` this change goes to zero. Exactness at every face at once is out of reach by a small
# margin, so a small multiple of the identity, `ridge`, is added to the normal equations. The iterations of conjugate gradients would grow with the
# square of `outer`, so these equations are solved by a sparse factorization. Where the
# grid is symmetric, that is done for one face of each set of `images`; see `symmetrize!`. Uniform flows, which the seven-face fluxes already
# have right, get a larger weight.
function symmetric_correction(g, flux_rows, vertices, inner, outer; ridge = 1e-3, uniform_weight = 30.0, tolerance = 1e-8, images = ())
    m = g.mesh
    distance = edges_to(m, vertices)
    ring(e) = minimum(distance[p] for p in m.face_ends[e])
    fade(k) = k <= inner ? 1.0 : k >= outer ? 0.0 : (1 + cospi((k - inner) / (outer - inner))) / 2

    pairs = Tuple{Int, Int}[]
    for e in eachindex(m.face_points)
        interior_face(m, e) && ring(e) <= ceil(outer) || continue
        for p in unique(p for c in m.face_cells[e] for p in cell_vertices(m, c)), f in m.vertex_faces[p]
            push!(pairs, minmax(e, f))
        end
    end
    unique!(sort!(pairs))

    # Entry l is a face and one of its partners. Those of row n are starts[n]:starts[n+1]-1, and each pair has one in two rows, or in one
    # if it is a face with itself
    rows = sort!(unique(vcat(first.(pairs), last.(pairs))))
    row_number = zeros(Int, length(m.face_points))
    row_number[rows] .= eachindex(rows)
    starts = zeros(Int, length(rows) + 1)
    starts[1] = 1
    for (a, b) in pairs, e in (a == b ? (a,) : (a, b))
        starts[row_number[e] + 1] += 1
    end
    cumsum!(starts, starts)
    next = starts[1:end-1]
    entries = zeros(Int, 2, length(pairs))
    entry_pair, entry_row = zeros(Int, starts[end] - 1), zeros(Int, starts[end] - 1)
    for (k, (a, b)) in enumerate(pairs), side in 1:(a == b ? 1 : 2)
        n = row_number[side == 1 ? a : b]
        l = entries[side, k] = next[n]
        next[n] += 1
        entry_pair[l], entry_row[l] = k, n
    end

    partner_circulations = zeros(6, length(entry_pair))
    target = zeros(6, length(rows))
    Threads.@threads for n in eachindex(rows)
        e = rows[n]
        flows = LinearFlows(g, e, uniform_weight)
        circulation(f) = circulations(flows, g, f) ./ flows.h
        entries_of_row = starts[n]:starts[n+1]-1
        for l in entries_of_row
            a, b = pairs[entry_pair[l]]
            partner_circulations[:, l] .= circulation(e == a ? b : a)
        end
        scale = fade(ring(e))
        scale > 0 && (target[:, n] .= scale .* (volume_fluxes(flows, g, e) ./ flows.h .- combine(flux_rows[e], circulation)))
    end

    # The weight of pair k is the sum of partner_circulations[:, l] ⋅ y[:, row] over its entries l
    partner((l, k)) = entries[1, k] == l ? entries[2, k] : entries[1, k]    # the other entry of pair k, or 0
    x = zeros(length(pairs))
    function weights!(x, y)
        Threads.@threads for k in eachindex(x)
            x[k] = sum(dot(view(partner_circulations, :, l), view(y, :, entry_row[l])) for l in view(entries, :, k) if l > 0)
        end
    end

    function residual(y)
        weights!(x, y)
        r = target .- ridge .* y
        Threads.@threads for n in axes(r, 2)
            for l in starts[n]:starts[n+1]-1, c in 1:6
                r[c, n] -= partner_circulations[c, l] * x[entry_pair[l]]
            end
        end
        return r
    end

    # The unknowns of row n are `factors[:, n]` times those of row `original[n]`
    partner_face(l) = ((a, b) = pairs[entry_pair[l]]; a == rows[entry_row[l]] ? b : a)
    group = symmetrize!(partner_circulations, target, images, rows, row_number, starts, partner_face)
    original, factors, free, members = orbits(group, g.middle[rows], rows, row_number)
    originals = [n for n in eachindex(rows) if original[n] == n]
    neighbors = [[original[entry_row[q]] for l in starts[n]:starts[n+1]-1 for q in partner((l, entry_pair[l])) if q > 0] for n in eachindex(rows)]
    order = nested_dissection(g.middle[rows], neighbors, originals)
    position = zeros(Int, length(rows))
    position[order] .= eachindex(order)

    # The lower triangle of the normal equations, with the rows in an order that keeps their factor sparse
    columns = map(order) do n
        blocks = Dict(position[n] => zeros(6, 6) + ridge * I)
        for l in starts[n]:starts[n+1]-1
            c, q = view(partner_circulations, :, l), partner((l, entry_pair[l]))
            blocks[position[n]] .+= c .* c'
            q > 0 || continue
            partner_row = entry_row[q]
            below = position[original[partner_row]]
            below >= position[n] && (get!(() -> zeros(6, 6), blocks, below) .+= factors[:, partner_row] .* partner_circulations[:, q] .* c')
        end
        for (below, block) in blocks
            block .*= members[n] .* free[:, order[below]] .* free[:, n]'
        end
        blocks[position[n]] .+= Diagonal(1 .- free[:, n])
        sort!(collect(blocks); by = first)
    end
    pointers, indices, values = Int[1], Int[], Float64[]
    for (n, column) in enumerate(columns), d in 1:6
        for (m, block) in column, c in 1:6
            m == n && c < d && continue
            push!(indices, 6 * (m - 1) + c)
            push!(values, block[c, d])
        end
        push!(pointers, length(indices) + 1)
    end
    unknowns = 6 * length(order)
    @debug "The star correction has $unknowns unknowns, with $(length(group)) symmetries of the grid"
    factor = cholesky(Symmetric(SparseMatrixCSC(unknowns, unknowns, pointers, indices, values), :L); perm = 1:unknowns)
    solve(r) = factors .* reshape(factor \ vec(members[order]' .* free[:, order] .* r[:, order]), 6, :)[:, position[original]]

    y = solve(target)
    y .+= solve(residual(y))    # the equations are ill-conditioned, by the inverse of `ridge`
    remaining = norm(residual(y)) / norm(target)
    remaining <= tolerance ||
        error("the flux weights near the cube vertices leave a relative residual of $remaining, more than $tolerance")
    return [(a, b, w) for ((a, b), w) in zip(pairs, x)]
end

# An order of elimination in which the factor of a symmetric matrix stays sparse: first the points on one side of a line through the middle, then
# those on the other side, and last the ones that separate the two. `neighbors[n]` are the points coupled to n
nested_dissection(points, neighbors, set = collect(eachindex(points))) = dissect!(Int[], zeros(Int, length(points)), Ref(0), points, neighbors, set)

# `side[n]` is the part that point n is in, with a new number for every part
function dissect!(order, side, parts, points, neighbors, set)
    length(set) <= 32 && return append!(order, set)
    extents = [maximum(points[n][d] for n in set) - minimum(points[n][d] for n in set) for d in 1:3]
    sorted = sort(set; by = n -> (points[n][argmax(extents)], n))
    half = length(sorted) ÷ 2
    first_half, second_half = sorted[1:half], sorted[half+1:end]
    part = parts[] += 1
    side[second_half] .= part
    separates(n) = any(m -> side[m] == part, neighbors[n])
    separator = filter(separates, first_half)
    rest = filter(!separates, first_half)
    dissect!(order, side, parts, points, neighbors, rest)
    dissect!(order, side, parts, points, neighbors, second_half)
    return append!(order, separator)
end

# An image of all faces under a symmetry of the grid around the vertex: face f goes to `faces[f]`, 0 if that is not in the mesh, and `signs[f]` is -1
# if their directions do not correspond
struct FaceImage
    faces :: Vector{Int}
    signs :: Vector{Int}
    mirror :: Bool
end

function face_images(numbers, number)
    face = zeros(Int, number_of_faces(numbers))
    for (f, (n, _)) in enumerate(number)
        n > 0 && (face[n] = f)
    end
    return [begin
        images = map(number) do (n, σ)
            n == 0 && return 0, 0
            nᵢ, turned = image_number(numbers, n, turns, mirror)
            f = face[nᵢ]
            return f, f == 0 ? 0 : σ * turned * number[f][2]
        end
        FaceImage(first.(images), last.(images), mirror)
    end for mirror in (false, true) for turns in 0:2]
end

# The signs between the six flows of `LinearFlows` at the image of a face and the images of the flows at the face
flow_signs(sign, mirror) = mirror ? (-sign, sign, -1, 1, 1, -1) : (sign, sign, 1, 1, 1, 1)

# Returns those of the `images` that leave the normal equations unchanged to roundoff: all six, or the three rotations, or none. The equations become
# the mean of their images, without which the roundoff would be amplified by the inverse of `ridge`. The roundoff grows with the size of the
# panels, and is below 2e-10 of the largest entry with 360 cells
function symmetrize!(partner_circulations, target, images, rows, row_number, starts, partner_face; tolerance = 1e-8)
    limits = tolerance * maximum(abs, partner_circulations), tolerance * maximum(abs, target)

    # The image of row n, and those of its entries; `nothing` if the image is not a symmetry
    function row_image(image, n)
        f = image.faces[rows[n]]
        nᵢ = f == 0 ? 0 : row_number[f]
        nᵢ == 0 && return nothing
        entries, entriesᵢ = starts[n]:starts[n+1]-1, starts[nᵢ]:starts[nᵢ+1]-1
        length(entries) == length(entriesᵢ) || return nothing
        sign = image.signs[rows[n]]
        signs = flow_signs(sign, image.mirror)
        all(c -> abs(sign * signs[c] * target[c, nᵢ] - target[c, n]) <= limits[2], 1:6) || return nothing
        positions = map(entries) do l
            g = partner_face(l)
            q = findfirst(lᵢ -> partner_face(lᵢ) == image.faces[g], entriesᵢ)
            isnothing(q) && return 0, 0
            lᵢ, signᵍ = entriesᵢ[q], image.signs[g]
            same = all(c -> abs(signᵍ * signs[c] * partner_circulations[c, lᵢ] - partner_circulations[c, l]) <= limits[1], 1:6)
            return same ? (lᵢ, signᵍ) : (0, 0)
        end
        return any(p -> first(p) == 0, positions) ? nothing : (; n = nᵢ, sign, signs, positions)
    end

    row_images = [[row_image(image, n) for n in eachindex(rows)] for image in images]
    holding = [k for k in eachindex(images) if !any(isnothing, row_images[k])]
    length(holding) == 6 || (holding = filter(k -> !images[k].mirror, holding))
    length(holding) in (3, 6) || return FaceImage[]

    circulations, targets = zero(partner_circulations), zero(target)
    for k in holding, n in eachindex(rows)
        (; sign, signs, positions) = row_images[k][n]
        targets[:, n] .+= sign .* signs .* target[:, row_images[k][n].n] ./ length(holding)
        for (l, (lᵢ, signᵍ)) in zip(starts[n]:starts[n+1]-1, positions)
            circulations[:, l] .+= signᵍ .* signs .* partner_circulations[:, lᵢ] ./ length(holding)
        end
    end
    partner_circulations .= circulations
    target .= targets
    return images[holding]
end

# One row for each set of rows that are images of each other, the one nearest to some point, so that these rows are in one piece; the
# factors from its unknowns to those of its images; 0 for its unknowns that change sign under an image that leaves the face where it is, and
# must be zero; and the number of rows in the set
function orbits(group, points, rows, row_number)
    original, members = zeros(Int, length(rows)), zeros(Int, length(rows))
    factors, free = ones(6, length(rows)), ones(6, length(rows))
    isempty(group) && return collect(eachindex(rows)), factors, free, ones(Int, length(rows))

    image_row(image, n) = row_number[image.faces[rows[n]]]
    center = points[argmax([length(unique(image_row(image, n) for image in group)) for n in eachindex(rows)])]
    for n in sort(eachindex(rows); by = n -> -dot³(points[n], center))
        original[n] == 0 || continue
        for image in group
            m, sign = image_row(image, n), image.signs[rows[n]]
            signs = sign .* flow_signs(sign, image.mirror)
            if m == n
                free[:, n] .*= signs .== 1
            end
            if original[m] == 0
                original[m] = n
                factors[:, m] .= m == n ? 1 : signs
                members[n] += 1
            end
        end
    end
    return original, factors, free, members
end

function CorrectionTable(grid, inner, outer)
    N = size(getregion(grid, 1), 1)
    reach = ceil(Int, outer * N) + 8     # of the cells that the fluxes of the partners read
    reach <= N || throw(ArgumentError("LinearFlowCorrection needs panels with more cells"))
    vertices = cube_vertex_corners(grid)
    numbers = [FaceNumbers(N, reach, corners) for (_, corners) in vertices]
    position, corners = first(vertices)

    function near(p, i, j)
        k = findfirst(c -> c[1] == p, corners)
        isnothing(k) && return false
        _, iᶜ, jᶜ = corners[k]
        return abs(i - iᶜ) + abs(j - jᶜ) < reach
    end

    m = PatchMesh(near, grid)
    g = PatchGeometry(m)
    q = argmin(norm³(r .- position) for r in m.vertices)
    interior = [interior_vertex(m, v) for v in eachindex(m.vertices)]
    pieces = Dict(v => patch_flux_piece(g, v, true) for v in eachindex(m.vertices) if interior[v])
    flux_rows = Dict(f => flux_row(g, pieces, f) for f in eachindex(m.face_points) if all(v -> interior[v], m.face_ends[f]))
    number = [face_number(first(numbers), owner) for owner in m.face_owners]
    triples = symmetric_correction(g, flux_rows, [q], inner * N, outer * N; images = face_images(first(numbers), number))
    all(((a, b, _),) -> number[a][1] > 0 && number[b][1] > 0, triples) || error("a face near the cube vertex has no number")
    starts = zeros(Int, number_of_faces(first(numbers)) + 1)
    starts[1] = 1
    for (a, b, _) in triples, e in (a == b ? (a,) : (a, b))
        starts[number[e][1] + 1] += 1
    end
    cumsum!(starts, starts)
    next = starts[1:end-1]
    faces, weights = zeros(Int, starts[end] - 1), zeros(starts[end] - 1)
    for (a, b, x) in triples, (e, f) in (a == b ? ((a, b),) : ((a, b), (b, a)))
        (nᵉ, σᵉ), (nᶠ, σᶠ) = number[e], number[f]
        faces[next[nᵉ]], weights[next[nᵉ]] = nᶠ, x * σᵉ * σᶠ
        next[nᵉ] += 1
    end

    return CorrectionTable(numbers, starts, faces, weights)
end

#####
##### Weights on the panels
#####

# Adds the correction to the seven weights of `panel_flux_weights`, and returns the others. A point in the halo stands for the
# face that fills it. Near a cube vertex some faces are in the halo twice; the first one gets the weight
function add_correction!(star_weights, table, grid)
    N = size(getregion(grid, 1), 1)
    FT = eltype(grid)
    halo = Dict(point => (source, sign) for (point, source, sign) in halo_sources(grid, vector_locations; rings = 2))
    panels = [on_architecture(CPU(), getregion(grid, p)) for p in 1:6]
    source(i, j, p, d) = 1 <= i <= N && 1 <= j <= N ? ((i, j, p, d), 1) : get(halo, (i, j, p, d), ((0, 0, 0, 0), 0))
    spacing((i, j, p, d)) = Float64(d == 1 ? Δxᶠᶜᶜ(i, j, 1, panels[p]) : Δyᶜᶠᶜ(i, j, 1, panels[p]))
    width(i, j, p, d) = Float64(d == 1 ? Δyᶠᶜᶜ(i, j, 1, panels[p]) : Δxᶜᶠᶜ(i, j, 1, panels[p]))
    number(numbers, ((i, j, p, d), sign)) = p == 0 ? (0, 0) : ((n, σ) = face_number(numbers, (p, i, j, d)); (n, σ * sign))

    return ntuple(6) do p
        star = map(w -> Float64.(Array(w)), star_weights[p])
        extra = ntuple(_ -> zeros(14, N + 1, N + 1), 2)
        reach = zeros(Int, N + 1)

        Threads.@threads for j in 1:N+1
            for i in 1:N+1, d in 1:2
                (d == 1 ? j : i) > N && continue
                points = d == 1 ? (u_star_points..., u_extra_points...) : (v_star_points..., v_extra_points...)
                face = source(i, j, p, d)
                sources = nothing

                for numbers in table.numbers
                    any(c -> c[1] == p, numbers.corners) || continue
                    e, σᵉ = number(numbers, face)
                    row = row_entries(table, e)
                    isempty(row) && continue
                    isnothing(sources) && (sources = map(((m, n, dᵖ),) -> source(i + m, j + n, p, dᵖ), points))
                    candidates = map(s -> number(numbers, s), sources)
                    reach[j] = max(reach[j], corner_distance(i, j, N))

                    for l in row
                        n = findfirst(c -> c[1] == table.faces[l], candidates)
                        isnothing(n) && error("a face in the correction is not within reach of face $((i, j, p, d))")
                        w = table.weights[l] * σᵉ * candidates[n][2] * spacing(first(sources[n])) / width(i, j, p, d)
                        n <= 7 ? (star[d][n, i, j] += w) : (extra[d][n - 7, i, j] += w)
                    end
                end
            end
        end

        convert_all(arrays) = map(w -> on_architecture(architecture(grid), FT.(w)), arrays)
        return convert_all(star), RegionalCorrection(maximum(reach), convert_all(extra)...)
    end
end

materialize_correction(::Nothing, weights, grid) = weights, nothing

function materialize_correction(c::LinearFlowCorrection, weights, grid)
    minimum(halo_size(getregion(grid, 1))[1:2]) >= 2 || throw(ArgumentError("LinearFlowCorrection needs a horizontal halo of at least 2"))
    table = CorrectionTable(grid, c.inner, c.outer)
    panels = add_correction!(weights, table, grid)
    return map(first, panels), LinearFlowCorrection(c.inner, c.outer, map(last, panels), table)
end

# The same for rows of fluxes on a mesh. Rows that reach beyond the mesh become empty
function correct_flux_rows!(flux_rows, m, correction::LinearFlowCorrection)
    table = correction.table
    complete = map(!isempty, flux_rows)
    for numbers in table.numbers
        number = [face_number(numbers, owner) for owner in m.face_owners]
        face = zeros(Int, number_of_faces(numbers))
        for (f, (n, _)) in enumerate(number)
            n > 0 && interior_face(m, f) && (face[n] = f)
        end
        Threads.@threads for e in eachindex(flux_rows)
            n, σᵉ = number[e]
            row = row_entries(table, n)
            (isempty(row) || !complete[e]) && continue
            if all(l -> face[table.faces[l]] > 0, row)
                additions = [(f = face[table.faces[l]]; f => table.weights[l] * σᵉ * number[f][2]) for l in row]
                flux_rows[e] = collect_row(vcat(flux_rows[e], additions))
            else
                complete[e] = false
                flux_rows[e] = Row()
            end
        end
    end
    return flux_rows
end

correct_flux_rows!(flux_rows, m, ::Nothing) = flux_rows
