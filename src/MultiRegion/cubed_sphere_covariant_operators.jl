#####
##### Static operators of the covariant-velocity C-grid on the conformal cubed sphere
#####
##### The prognostic velocity of a face is the mean tangential velocity v along its dual edge (the great circle from
##### one cell centre to the other). The face-normal velocity is ũ = H v, with H = D⁻¹M, D the diagonal of dual edge ×
##### face length, and M symmetric positive definite. Everything here is built on a global, unstructured copy of the
##### panels on the unit sphere and applied as sparse corrections to the stock stencils.
#####

using LinearAlgebra: LinearAlgebra, Diagonal, Symmetric, cholesky, isposdef, pinv
using SparseArrays: findnz
using Oceananigans.Operators: Δxᶜᶠᶜ, Δyᶠᶜᶜ, Azᶜᶜᶜ, Azᶠᶠᶜ

struct CubedSphereMesh
    N :: Int
    face_position :: Vector{NTuple{3, Float64}}
    face_normal   :: Vector{NTuple{3, Float64}}
    face_length   :: Vector{Float64}           # A: length of the face
    dual_length   :: Vector{Float64}           # Δ: distance between the two cell centres
    face_vertices :: Vector{NTuple{2, Int}}
    face_cells    :: Vector{NTuple{2, Int}}    # the normal points from the first to the second
    face_owner    :: Vector{NTuple{4, Int}}    # (panel, i, j, 1 = u / 2 = v), with i, j ∈ 1:N
    vertex_position :: Vector{NTuple{3, Float64}}
    vertex_area     :: Vector{Float64}         # Azᶠᶠᶜ
    vertex_faces    :: Vector{Vector{Int}}
    vertex_signs    :: Vector{Vector{Float64}} # orientation of each face in the circulation about the vertex
    cell_position :: Vector{NTuple{3, Float64}}
    cell_area     :: Vector{Float64}
    cell_faces    :: Vector{Vector{Int}}
    cube_vertex   :: Vector{Bool}
end

number_of_faces(m::CubedSphereMesh) = length(m.face_position)
number_of_vertices(m::CubedSphereMesh) = length(m.vertex_position)
number_of_cells(m::CubedSphereMesh) = length(m.cell_position)

position_key(r) = round.(Int, r .* 1e8)

function CubedSphereMesh(grid)
    R = Float64(getregion(grid, 1).radius)
    N = getregion(grid, 1).Nx

    face_of = Dict{NTuple{3, Int}, Int}()
    vertex_of = Dict{NTuple{3, Int}, Int}()
    positions = NTuple{3, Float64}[]; areas = Float64[]
    fx = NTuple{3, Float64}[]; fn = NTuple{3, Float64}[]; A = Float64[]; Δ = Float64[]
    ends = NTuple{2, Int}[]; owner = NTuple{4, Int}[]
    cx = NTuple{3, Float64}[]; Ac = Float64[]; cfaces = Vector{Int}[]

    point(λ, φ, i, j) = cartesian_point(Float64(λ[i, j]), Float64(φ[i, j]))

    # The faces with i, j ∈ 1:N of the six panels are all the faces of the sphere, each once
    for p in 1:6
        g = getregion(grid, p)
        vertex(i, j) = begin
            r = point(g.λᶠᶠᵃ, g.φᶠᶠᵃ, i, j)
            get!(vertex_of, position_key(r)) do
                push!(positions, r); push!(areas, Float64(Azᶠᶠᶜ(i, j, 1, g)) / R^2)
                length(positions)
            end
        end

        for d in 1:2, j in 1:N, i in 1:N
            r = d == 1 ? point(g.λᶠᶜᵃ, g.φᶠᶜᵃ, i, j) : point(g.λᶜᶠᵃ, g.φᶜᶠᵃ, i, j)
            face_of[position_key(r)] = length(fx) + 1
            a, b = vertex(i, j), d == 1 ? vertex(i, j+1) : vertex(i+1, j)
            t = unit_vector(tangent_part(positions[b] .- positions[a], r))
            push!(fx, r); push!(fn, d == 1 ? cross₃(t, r) : cross₃(r, t))
            push!(A, Float64(d == 1 ? Δyᶠᶜᶜ(i, j, 1, g) : Δxᶜᶠᶜ(i, j, 1, g)) / R)
            push!(Δ, Float64(d == 1 ? Δxᶠᶜᶜ(i, j, 1, g) : Δyᶜᶠᶜ(i, j, 1, g)) / R)
            push!(ends, (a, b)); push!(owner, (p, i, j, d))
        end
    end

    for p in 1:6
        g = getregion(grid, p)
        face(λ, φ, i, j) = face_of[position_key(point(λ, φ, i, j))]
        for j in 1:N, i in 1:N
            push!(cx, point(g.λᶜᶜᵃ, g.φᶜᶜᵃ, i, j)); push!(Ac, Float64(Azᶜᶜᶜ(i, j, 1, g)) / R^2)
            push!(cfaces, [face(g.λᶠᶜᵃ, g.φᶠᶜᵃ, i, j), face(g.λᶠᶜᵃ, g.φᶠᶜᵃ, i+1, j),
                           face(g.λᶜᶠᵃ, g.φᶜᶠᵃ, i, j), face(g.λᶜᶠᵃ, g.φᶜᶠᵃ, i, j+1)])
        end
    end

    Nf, Nq, Nc = length(fx), length(positions), length(cx)
    Nf == 12N^2 && Nq == 6N^2 + 2 && Nc == 6N^2 || error("could not identify the cubed sphere: $Nf, $Nq, $Nc")

    cells_of = [Int[] for _ in 1:Nf]
    for c in 1:Nc, f in cfaces[c]
        push!(cells_of[f], c)
    end
    cells = map(1:Nf) do f
        a, b = cells_of[f]
        dot₃(cx[b] .- cx[a], fn[f]) > 0 ? (a, b) : (b, a)
    end

    vfaces = [Int[] for _ in 1:Nq]
    for f in 1:Nf, q in ends[f]
        push!(vfaces[q], f)
    end
    vsign = [[sign(dot₃(positions[q], cross₃(fx[f] .- positions[q], fn[f]))) for f in vfaces[q]] for q in 1:Nq]
    cube = [length(v) == 3 for v in vfaces]

    return CubedSphereMesh(N, fx, fn, A, Δ, ends, cells, owner, positions, areas, vfaces, vsign, cx, Ac, cfaces, cube)
end

##### Geometry of the dual edges: quadrature along the great circle between the two cell centres

slerp_point(a, b, s) = (θ = atan(sqrt(dot₃(cross₃(a, b), cross₃(a, b))), dot₃(a, b));
                        (sin((1-s)*θ) .* a .+ sin(s*θ) .* b) ./ sin(θ))

struct DualGeometry
    points   :: Matrix{NTuple{3, Float64}} # 4 quadrature points × faces
    tangents :: Matrix{NTuple{3, Float64}}
    weights  :: Matrix{Float64}            # arc length weights
    areas    :: Vector{Float64}            # dual areas, spherical polygons through the cell centres
end

const gauss₄ = ((-0.8611363115940526, 0.3478548451374538), (-0.3399810435848563, 0.6521451548625461),
                (+0.3399810435848563, 0.6521451548625461), (+0.8611363115940526, 0.3478548451374538))

function DualGeometry(m::CubedSphereMesh)
    Nf = number_of_faces(m)
    x = Matrix{NTuple{3, Float64}}(undef, 4, Nf); e = similar(x); w = zeros(4, Nf)
    for f in 1:Nf
        a, b = m.cell_position[m.face_cells[f][1]], m.cell_position[m.face_cells[f][2]]
        θ = atan(sqrt(dot₃(cross₃(a, b), cross₃(a, b))), dot₃(a, b))
        k = unit_vector(cross₃(a, b))
        for (p, (s, ω)) in enumerate(gauss₄)
            x[p, f] = slerp_point(a, b, (1 + s) / 2); e[p, f] = cross₃(k, x[p, f]); w[p, f] = ω / 2 * θ
        end
    end

    A = map(1:number_of_vertices(m)) do q
        cs = unique(c for f in m.vertex_faces[q] for c in m.face_cells[f])
        e1, e2 = local_frame(m.vertex_position[q])
        sort!(cs; by = c -> atan(dot₃(m.cell_position[c], e2), dot₃(m.cell_position[c], e1)))
        sum(eachindex(cs)) do i
            a, b, c = m.vertex_position[q], m.cell_position[cs[i]], m.cell_position[cs[mod1(i+1, length(cs))]]
            2atan(dot₃(a, cross₃(b, c)), 1 + dot₃(a, b) + dot₃(b, c) + dot₃(c, a))
        end
    end

    return DualGeometry(x, e, w, A)
end

# mean along the dual edge of face f of the tangential component of U(x), and of the component to its left
dual_edge_mean(m, d::DualGeometry, f, U) = sum(d.weights[p, f] * dot₃(U(d.points[p, f]), d.tangents[p, f]) for p in 1:4) / m.dual_length[f]
dual_edge_cross_mean(m, d::DualGeometry, f, U) = sum(d.weights[p, f] * dot₃(U(d.points[p, f]), cross₃(d.points[p, f], d.tangents[p, f])) for p in 1:4) / m.dual_length[f]

##### Patches and stock pairs

# vertices within `R` edges of q
function vertex_patch(m, q, R)
    seen = [q]; front = [q]
    for _ in 1:R
        next = Int[]
        for p in front, f in m.vertex_faces[p], p′ in m.face_vertices[f]
            p′ in seen || (push!(seen, p′); push!(next, p′))
        end
        front = next
    end
    return seen
end

function face_pairs(m; self = false)
    pairs = NTuple{3, Int}[]; seen = Set{NTuple{2, Int}}()
    for q in 1:number_of_vertices(m)
        fs = m.vertex_faces[q]
        for f in fs, g in fs
            (f < g || (self && f == g)) && !((f, g) in seen) && (push!(seen, (f, g)); push!(pairs, (f, g, q)))
        end
    end
    return pairs
end

share_a_cell(m, f, g) = any(c -> c in m.face_cells[g], m.face_cells[f])

# The skew pairing of the stock energy-conserving flux: ΔA_f G_f += c z_q u_g and ΔA_g G_g -= c z_q u_f
function stock_pairs(m)
    seen = Set{NTuple{3, Int}}()
    pairs = Tuple{Int, Int, Int, Float64}[]
    for f in 1:number_of_faces(m), q in m.face_vertices[f], g in m.vertex_faces[q]
        (g != f && share_a_cell(m, f, g)) || continue
        k = (min(f, g), max(f, g), q)
        k in seen && continue
        push!(seen, k)
        tf = cross₃(m.face_position[f], m.face_normal[f])
        σ = sign(dot₃(m.face_normal[g], tf))
        push!(pairs, (f, g, q, σ * m.face_length[f] * m.face_length[g] / 4))
    end
    return pairs
end

# minimum-norm solution of the sparse, consistent system B x = d
function minimum_norm_solution(B, d; ε = 1e-9)
    factor = cholesky(Symmetric(B * B' + ε * sparse(1.0LinearAlgebra.I, size(B, 1), size(B, 1))))
    y = factor \ d
    for _ in 1:8
        y += factor \ (d - B * (B' * y))
    end
    return B' * y
end

tangent_fields(r) = map(a -> (x -> tangent_part(a, x)), local_frame(r))

##### H - I, with H exact for locally uniform flow and M symmetric

function hodge_correction(m, d)
    Nf = number_of_faces(m)
    ΔA = m.dual_length .* m.face_length
    pairs = face_pairs(m; self = true)
    U = [tangent_fields(m.face_position[f]) for f in 1:Nf]
    covariant(f, α, g) = dual_edge_mean(m, d, g, U[f][α])

    rhs = zeros(2Nf)
    for f in 1:Nf, α in 1:2
        rhs[2*f-2+α] = dot₃(U[f][α](m.face_position[f]), m.face_normal[f]) - covariant(f, α, f)
    end

    I, J, S = Int[], Int[], Float64[]
    for (p, (f, g, q)) in enumerate(pairs)
        h = sqrt(ΔA[f] * ΔA[g])
        for α in 1:2
            push!(I, 2*f-2+α); push!(J, p); push!(S, h * covariant(f, α, g) / ΔA[f])
            f == g && continue
            push!(I, 2*g-2+α); push!(J, p); push!(S, h * covariant(g, α, f) / ΔA[g])
        end
    end
    B = sparse(I, J, S, 2Nf, length(pairs))
    γ = minimum_norm_solution(B, rhs)

    MI, MJ, MS = Int[], Int[], Float64[]
    for (p, (f, g, q)) in enumerate(pairs)
        h = γ[p] * sqrt(ΔA[f] * ΔA[g])
        push!(MI, f); push!(MJ, g); push!(MS, h)
        f == g && continue
        push!(MI, g); push!(MJ, f); push!(MS, h)
    end
    δM = sparse(MI, MJ, MS, Nf, Nf)

    return δM, maximum(abs, B * γ - rhs)
end

##### Extra skew pairs: the flux pairing exact for locally uniform flow and vorticity

function pairing_correction(m, d, stock)
    Nf = number_of_faces(m)
    ΔA = m.dual_length .* m.face_length
    pairs = face_pairs(m)
    U = [tangent_fields(m.face_position[f]) for f in 1:Nf]
    normal(f, α, g) = dot₃(U[f][α](m.face_position[g]), m.face_normal[g])

    rhs = zeros(2Nf)
    for f in 1:Nf, α in 1:2
        rhs[2*f-2+α] = dual_edge_cross_mean(m, d, f, U[f][α])
    end
    for (f, g, q, c) in stock, α in 1:2
        rhs[2*f-2+α] -= c * normal(f, α, g) / ΔA[f]
        rhs[2*g-2+α] += c * normal(g, α, f) / ΔA[g]
    end

    I, J, S = Int[], Int[], Float64[]
    for (p, (f, g, q)) in enumerate(pairs)
        h = m.face_length[f] * m.face_length[g] / 4
        for α in 1:2
            push!(I, 2*f-2+α); push!(J, p); push!(S,  h * normal(f, α, g) / ΔA[f])
            push!(I, 2*g-2+α); push!(J, p); push!(S, -h * normal(g, α, f) / ΔA[g])
        end
    end
    B = sparse(I, J, S, 2Nf, length(pairs))
    γ = minimum_norm_solution(B, rhs)

    extra = [(f, g, q, γ[p] * m.face_length[f] * m.face_length[g] / 4) for (p, (f, g, q)) in enumerate(pairs)]

    return extra, maximum(abs, B * γ - rhs)
end

##### Kinetic energy: square of a linear-exact velocity at the centre, plus the squared misfit of the cell's faces

struct KineticFit
    faces :: Vector{Vector{Int}}
    W     :: Vector{Matrix{Float64}} # 2 × nfaces: centre velocity
    E     :: Vector{Matrix{Float64}} # 4 × nfaces: misfit of the four faces of the cell
end

function linear_test_fields(x₀, h)
    e = local_frame(x₀)
    U = Function[x -> tangent_part(a, x) for a in e]
    for a in e, b in e
        push!(U, x -> tangent_part(a .* (dot₃(b, x .- x₀) / h), x))
    end
    return U
end

function KineticFit(m, d; outer = 0.25)
    faces, W, E = Vector{Int}[], Matrix{Float64}[], Matrix{Float64}[]
    cells_of = [Int[] for _ in 1:number_of_faces(m)]
    for c in 1:number_of_cells(m), f in m.cell_faces[c]
        push!(cells_of[f], c)
    end
    for c in 1:number_of_cells(m)
        own = m.cell_faces[c]
        fs = unique([own; [g for f in own for c′ in cells_of[f] for g in m.cell_faces[c′]]])
        U = linear_test_fields(m.cell_position[c], sqrt(m.cell_area[c]))
        M = [dual_edge_mean(m, d, f, U[k]) for f in fs, k in 1:6]
        w = [f in own ? 1.0 : outer for f in fs]
        fit = pinv(sqrt.(w) .* M) * Diagonal(sqrt.(w))
        push!(faces, fs); push!(W, fit[1:2, :])
        push!(E, Matrix(1.0LinearAlgebra.I, 4, length(fs)) - M[1:4, :] * fit)
    end
    return KineticFit(faces, W, E)
end

fitted_kinetic_energy(K::KineticFit, c, v) = sum(abs2, K.W[c] * view(v, K.faces[c])) / 2 +
                                             sum(abs2, K.E[c] * view(v, K.faces[c])) / 4

# graph distance, in edges, of every vertex from the cube vertices
function cube_vertex_distance(m)
    d = fill(typemax(Int), number_of_vertices(m)); front = findall(m.cube_vertex); d[front] .= 0; k = 0
    while !isempty(front)
        k += 1; next = Int[]
        for q in front, f in m.vertex_faces[q], p in m.face_vertices[f]
            d[p] > k && (d[p] = k; push!(next, p))
        end
        front = next
    end
    return d
end
