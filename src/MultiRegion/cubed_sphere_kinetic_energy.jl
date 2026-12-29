#####
##### Linear-exact cell-centre kinetic energy on the conformal cubed sphere C-grid
#####
# K = |U_c|² / 2, where U_c is a least-squares reconstruction of the cell-centre velocity from the faces of the
# four dual cells around the cell (12 faces; 11 at the cells touching a cube vertex), exact for linear flows.
#
# Orientation. The weights multiply signed, ordered face values, so they are only valid in the slot order and sign
# convention in which they were built. They are therefore never halo-filled: every weight is computed on the CPU
# for an owned cell, in that panel's own slot order, with the signs that the signed (u, v) halo exchange produces
# (measured by exchanging face identifiers). K is computed on owned cells and exchanged as a centre scalar.

using LinearAlgebra: Diagonal, I, norm, pinv
using Oceananigans.Fields: CenterField, XFaceField, YFaceField, interior
using Oceananigans.Grids: AbstractGrid, halo_size
using Oceananigans.Utils: MultiRegionObject, launch!
using KernelAbstractions: @kernel, @index

export CubedSphereKineticEnergy, LinearExactKineticEnergy, LinearExactFit, FaceMeanSquare,
       ControlVolumeAverage, DualArcMean, compute_kinetic_energy!

"""
    ControlVolumeAverage()

The stored velocity is the average over the momentum control volume (`Azᶠᶜᶜ` or `Azᶜᶠᶜ`) of the velocity
component along the face normal. On panel seams the control volume is made of two half quadrilaterals.
"""
struct ControlVolumeAverage end

"""
    DualArcMean()

The stored velocity is the mean, along the great-circle arc joining the two cell centres, of the velocity
component tangent to that arc.
"""
struct DualArcMean end

#####
##### Geometry on the unit sphere
#####

const Point3 = NTuple{3, Float64}

@inline dot3(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
@inline cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
@inline norm3(a) = sqrt(dot3(a, a))
@inline unit3(a) = a ./ norm3(a)
@inline tangent(a, r) = a .- dot3(a, r) .* r

cartesian(λ, φ) = (cosd(φ) * cosd(λ), cosd(φ) * sind(λ), sind(φ))
arc_length(a, b) = atan(norm3(cross3(a, b)), dot3(a, b))
slerp(a, b, s) = (θ = arc_length(a, b); (sin((1 - s) * θ) .* a .+ sin(s * θ) .* b) ./ sin(θ))

function tangent_frame(o)
    e₁ = unit3(tangent(abs(o[3]) < 0.9 ? (0.0, 0.0, 1.0) : (1.0, 0.0, 0.0), o))
    return e₁, cross3(o, e₁)
end

const GAUSS₃ = ((-sqrt(3/5), 5/9), (0.0, 8/9), (sqrt(3/5), 5/9))
const GAUSS₄ = ((-0.8611363115940526, 0.3478548451374538), (-0.3399810435848563, 0.6521451548625461),
                ( 0.3399810435848563, 0.6521451548625461), ( 0.8611363115940526, 0.3478548451374538))

# Integrals of g(x, b̂) and of 1 over the spherical quadrilateral p, where b̂ is the normal n carried to x
function quadrilateral_integral(g, n, p₁, p₂, p₃, p₄)
    integral, area = 0.0, 0.0
    for (ξ, wξ) in GAUSS₃, (η, wη) in GAUSS₃
        s = (1 + ξ) / 2
        t = (1 + η) / 2
        Y = ((1-s) * (1-t)) .* p₁ .+ (s * (1-t)) .* p₂ .+ (s * t) .* p₃ .+ ((1-s) * t) .* p₄
        Yₛ = (1-t) .* (p₂ .- p₁) .+ t .* (p₃ .- p₄)
        Yₜ = (1-s) .* (p₄ .- p₁) .+ s .* (p₃ .- p₂)
        r = norm3(Y)
        x = Y ./ r
        w = wξ * wη / 4 * abs(dot3(Y, cross3(Yₛ, Yₜ))) / r^3
        integral += w * g(x, unit3(tangent(n, x)))
        area += w
    end
    return integral, area
end

#####
##### The global mesh of the six panels
#####

struct CubedSphereKineticMesh
    N :: Int
    vertices :: Vector{Point3}
    centers :: Vector{Point3}
    cell_panel :: Vector{Int}
    cell_faces :: Vector{NTuple{4, Int}}
    face_points :: Vector{Point3}
    face_normals :: Vector{Point3}
    face_ends :: Vector{NTuple{2, Int}}
    face_cells :: Vector{NTuple{2, Int}}    # ordered along the normal
    face_areas :: Vector{Float64}           # stored momentum control-volume area, divided by radius²
    vertex_faces :: Vector{Vector{Int}}
    # per panel, indexed [i + Hx, j + Hy]; face identifiers carry the sign of the exchanged velocity
    u_ids :: Vector{Matrix{Int}}
    v_ids :: Vector{Matrix{Int}}
    c_ids :: Vector{Matrix{Int}}
    halo :: NTuple{2, Int}
end

# Merge the vertices that neighbouring panels share
function vertex_id!(vertices, buckets, x; tolerance = 1e-4)
    key = floor.(Int, x ./ 1e-3)
    for Δ₁ in -1:1, Δ₂ in -1:1, Δ₃ in -1:1
        for q in get(buckets, key .+ (Δ₁, Δ₂, Δ₃), ())
            norm3(vertices[q] .- x) < tolerance && return q
        end
    end
    push!(vertices, x)
    push!(get!(() -> Int[], buckets, key), length(vertices))
    return length(vertices)
end

# Fill the halos of (u, v, c) with identifiers: the signed velocity exchange and the scalar exchange
# then say which global face or cell, with which sign, every slot of every panel holds.
function exchanged_identifiers(grid, N)
    u = XFaceField(grid)
    v = YFaceField(grid)
    c = CenterField(grid)

    for p in 1:6
        offset = (p - 1) * 2N^2
        uᵖ = [offset + (j - 1) * N + i for i in 1:N, j in 1:N]
        cᵖ = [(p - 1) * N^2 + (j - 1) * N + i for i in 1:N, j in 1:N]
        arch = architecture(grid)
        interior(getregion(u, p), :, :, 1) .= on_architecture(arch, eltype(u).(uᵖ))
        interior(getregion(v, p), :, :, 1) .= on_architecture(arch, eltype(v).(uᵖ .+ N^2))
        interior(getregion(c, p), :, :, 1) .= on_architecture(arch, eltype(c).(cᵖ))
    end

    fill_halo_regions!((u, v))
    fill_halo_regions!(c)

    Hx, Hy, _ = halo_size(getregion(grid, 1))
    table(f) = [round.(Int, Array(parent(getregion(f, p).data))[1:N+2Hx, 1:N+2Hy, Hz₁(grid)]) for p in 1:6]

    return table(u), table(v), table(c), (Hx, Hy)
end

Hz₁(grid) = halo_size(getregion(grid, 1))[3] + 1

function CubedSphereKineticMesh(grid)
    number_of_regions(grid) == 6 || throw(ArgumentError("LinearExactKineticEnergy needs one region per panel"))
    N = size(getregion(grid, 1), 1)
    size(getregion(grid, 1), 2) == N || throw(ArgumentError("panels must be square"))
    # the exchanged identifiers are stored as floating point numbers
    12N^2 < maxintfloat(eltype(grid)) || throw(ArgumentError("too many faces for $(eltype(grid))"))

    u_ids, v_ids, c_ids, (Hx, Hy) = exchanged_identifiers(grid, N)

    vertices = Point3[]
    buckets = Dict{NTuple{3, Int}, Vector{Int}}()
    F, C = 12N^2, 6N^2
    centers = Vector{Point3}(undef, C)
    cell_panel = Vector{Int}(undef, C)
    cell_faces = Vector{NTuple{4, Int}}(undef, C)
    face_points = Vector{Point3}(undef, F)
    face_normals = Vector{Point3}(undef, F)
    face_ends = Vector{NTuple{2, Int}}(undef, F)
    face_areas = Vector{Float64}(undef, F)

    for p in 1:6
        g = getregion(grid, p)
        host(a) = on_architecture(CPU(), a)
        λᶠᶠ, φᶠᶠ = host(g.λᶠᶠᵃ), host(g.φᶠᶠᵃ)
        λᶠᶜ, φᶠᶜ = host(g.λᶠᶜᵃ), host(g.φᶠᶜᵃ)
        λᶜᶠ, φᶜᶠ = host(g.λᶜᶠᵃ), host(g.φᶜᶠᵃ)
        λᶜᶜ, φᶜᶜ = host(g.λᶜᶜᵃ), host(g.φᶜᶜᵃ)
        Azᶠᶜ, Azᶜᶠ = host(g.Azᶠᶜᵃ), host(g.Azᶜᶠᵃ)
        R² = Float64(g.radius)^2

        vertex(i, j) = vertex_id!(vertices, buckets, cartesian(Float64(λᶠᶠ[i, j]), Float64(φᶠᶠ[i, j])))
        offset = (p - 1) * 2N^2

        for j in 1:N, i in 1:N
            # u face
            f = offset + (j - 1) * N + i
            r = cartesian(Float64(λᶠᶜ[i, j]), Float64(φᶠᶜ[i, j]))
            a, b = vertex(i, j), vertex(i, j+1)
            t = unit3(tangent(vertices[b] .- vertices[a], r))
            face_points[f], face_normals[f], face_ends[f] = r, cross3(t, r), (a, b)
            face_areas[f] = Azᶠᶜ[i, j] / R²

            # v face
            f += N^2
            r = cartesian(Float64(λᶜᶠ[i, j]), Float64(φᶜᶠ[i, j]))
            a, b = vertex(i, j), vertex(i+1, j)
            t = unit3(tangent(vertices[b] .- vertices[a], r))
            face_points[f], face_normals[f], face_ends[f] = r, cross3(r, t), (a, b)
            face_areas[f] = Azᶜᶠ[i, j] / R²

            c = (p - 1) * N^2 + (j - 1) * N + i
            centers[c] = cartesian(Float64(λᶜᶜ[i, j]), Float64(φᶜᶜ[i, j]))
            cell_panel[c] = p
            cell_faces[c] = (abs(u_ids[p][i+Hx, j+Hy]), abs(u_ids[p][i+1+Hx, j+Hy]),
                             abs(v_ids[p][i+Hx, j+Hy]), abs(v_ids[p][i+Hx, j+1+Hy]))
        end
    end

    length(vertices) == 6N^2 + 2 || error("found $(length(vertices)) vertices, expected $(6N^2 + 2)")

    adjacent = [Int[] for _ in 1:F]
    for c in 1:C, f in cell_faces[c]
        push!(adjacent[f], c)
    end

    face_cells = map(1:F) do f
        a, b = adjacent[f]
        dot3(centers[b] .- centers[a], face_normals[f]) > 0 ? (a, b) : (b, a)
    end

    vertex_faces = [Int[] for _ in vertices]
    for f in 1:F, q in face_ends[f]
        push!(vertex_faces[q], f)
    end

    return CubedSphereKineticMesh(N, vertices, centers, cell_panel, cell_faces, face_points, face_normals,
                                  face_ends, face_cells, face_areas, vertex_faces, u_ids, v_ids, c_ids, (Hx, Hy))
end

#####
##### The data functionals: what a stored velocity value means
#####

# The points of the momentum control volume of face f: the transverse face points of its two cells
function control_volume_corners(mesh, f)
    a, b = mesh.face_ends[f]
    c₁, c₂ = mesh.face_cells[f]
    function transverse(c, q)
        for g in mesh.cell_faces[c]
            g != f && q in mesh.face_ends[g] && return mesh.face_points[g]
        end
    end
    return transverse(c₁, a), transverse(c₂, a), transverse(c₂, b), transverse(c₁, b)
end

is_seam_face(mesh, f) = mesh.cell_panel[mesh.face_cells[f][1]] != mesh.cell_panel[mesh.face_cells[f][2]]

"""
Return `(value, area)`: the stored value of face `f` for the velocity field `U(x)` (a Cartesian vector
tangent to the unit sphere) and the area of the set it averages over.
"""
function velocity_functional(::ControlVolumeAverage, mesh, f, U)
    n = mesh.face_normals[f]
    p₁, p₂, p₃, p₄ = control_volume_corners(mesh, f)
    g(x, ñ) = dot3(U(x), ñ)

    if is_seam_face(mesh, f) # two half quadrilaterals through the ends of the face
        q = mesh.vertices[mesh.face_ends[f][1]]
        r = mesh.vertices[mesh.face_ends[f][2]]
        I₁, A₁ = quadrilateral_integral(g, n, p₁, q, r, p₄)
        I₂, A₂ = quadrilateral_integral(g, n, q, p₂, p₃, r)
        return (I₁ + I₂) / (A₁ + A₂), A₁ + A₂
    else
        integral, area = quadrilateral_integral(g, n, p₁, p₂, p₃, p₄)
        return integral / area, area
    end
end

function velocity_functional(::DualArcMean, mesh, f, U)
    a = mesh.centers[mesh.face_cells[f][1]]
    b = mesh.centers[mesh.face_cells[f][2]]
    θ = arc_length(a, b)
    k = unit3(cross3(a, b))
    mean = 0.0
    for (ξ, w) in GAUSS₄
        x = slerp(a, b, (1 + ξ) / 2)
        mean += w / 2 * dot3(U(x), cross3(k, x))
    end
    return mean, θ
end

#####
##### Fit for one cell, and its expression in the slots of one panel
#####

# Six fields linear about x₀: U₁ and U₂ uniform, then each component varying along each direction
function linear_field(k, x, x₀, e, h)
    a = k in (1, 3, 4) ? e[1] : e[2]
    s = k <= 2 ? 1.0 : k in (3, 5) ? dot3(x .- x₀, e[1]) / h : dot3(x .- x₀, e[2]) / h
    return tangent(a .* s, x)
end

"""
Least-squares fit of the velocity at the centre of cell `c`. Returns the global faces of the stencil, the
`2 × length(faces)` matrix of weights in the frame `tangent_frame(center)`, and the linear-reproduction residual.
"""
function cell_velocity_fit(mesh, c, meaning; outer_weight = 0.5)
    own = mesh.cell_faces[c]
    faces = unique([f for g in own for q in mesh.face_ends[g] for f in mesh.vertex_faces[q]])
    x₀ = mesh.centers[c]
    e = tangent_frame(x₀)
    h = sqrt(sum(mesh.face_areas[f] for f in own) / 4)

    B = [velocity_functional(meaning, mesh, f, x -> linear_field(k, x, x₀, e, h))[1] for f in faces, k in 1:6]
    W = Diagonal([f in own ? 1.0 : outer_weight for f in faces])
    A = pinv(W * B) * W
    residual = norm(A * B - I)

    return faces, A[1:2, :], residual
end

#####
##### Kinetic energy weight providers: `cell_kinetic_fit(provider, mesh, c) -> (faces, A, residual)` with
##### `K = |A * data[faces]|² / 2`. A new form of K is a new method; the kernels only see the weights.
#####

"""
Least-squares, linear-exact velocity at the cell centre.

**Rejected as part of scheme C:** combined with the face-averaged pairing it is unstable.
"""
struct LinearExactFit{M}
    meaning :: M
end

LinearExactFit() = LinearExactFit(DualArcMean())

"""The stock C-grid kinetic energy `(mean u² + mean v²) / 2` of the four faces of the cell, as a control."""
struct FaceMeanSquare end

cell_kinetic_fit(fit::LinearExactFit, mesh, c) = cell_velocity_fit(mesh, c, fit.meaning)
cell_kinetic_fit(meaning::Union{ControlVolumeAverage, DualArcMean}, mesh, c) = cell_velocity_fit(mesh, c, meaning)
cell_kinetic_fit(::FaceMeanSquare, mesh, c) =
    (collect(mesh.cell_faces[c]), [i == j ? sqrt(1/2) : 0.0 for i in 1:4, j in 1:4], 0.0)

# Offsets of the twelve slots. At a cube vertex one face appears in two slots (or a slot holds a face that is
# not in the stencil); the duplicate gets zero weight.
const u_slot_offsets = ((0, 0), (1, 0), (0, -1), (1, -1), (0, 1), (1, 1))
const v_slot_offsets = ((0, 0), (0, 1), (-1, 0), (-1, 1), (1, 0), (1, 1))

"""
Weights of the cell at `(i, j)` of panel `p` (which may be a halo cell) in that panel's own slot order and signs:
`(Wu, Wv, residual)` with `Wu[s, d]` multiplying `u[i + Δi, j + Δj]` for Cartesian-frame component `d`.
Return `nothing` if a face of the stencil is not available in the slots of panel `p`.
"""
function cell_slot_weights(mesh, p, i, j, provider)
    Hx, Hy = mesh.halo
    c = mesh.c_ids[p][i+Hx, j+Hy]
    faces, A, residual = cell_kinetic_fit(provider, mesh, c)

    Wu, Wv = zeros(6, size(A, 1)), zeros(6, size(A, 1))
    for (k, f) in enumerate(faces)
        found = false
        for (W, ids, offsets) in ((Wu, mesh.u_ids[p], u_slot_offsets), (Wv, mesh.v_ids[p], v_slot_offsets))
            found && break
            for (s, (Δi, Δj)) in enumerate(offsets)
                I, J = i + Δi + Hx, j + Δj + Hy
                checkbounds(Bool, ids, I, J) || continue
                if abs(ids[I, J]) == f
                    W[s, :] .= sign(ids[I, J]) .* view(A, :, k)
                    found = true
                    break
                end
            end
        end
        found || return nothing
    end

    return Wu, Wv, residual
end

#####
##### The operator (weights only) and its kernel
#####

struct CubedSphereKineticEnergy{P, W, FT}
    weights :: P      # the provider they were built by
    u_weights :: W    # per panel, (Nx, Ny, 6, D)
    v_weights :: W
    residual :: FT    # largest linear-reproduction residual of the fits
end

Base.summary(op::CubedSphereKineticEnergy) = string("CubedSphereKineticEnergy(", nameof(typeof(op.weights)), ")")
Base.show(io::IO, op::CubedSphereKineticEnergy) = print(io, summary(op), ", fit residual ", op.residual)

"""
    CubedSphereKineticEnergy(grid; weights = LinearExactFit(), mesh = CubedSphereKineticMesh(grid))

The cell-centre kinetic energy `K = |A u|² / 2` of the conformal cubed sphere `grid`, with the weights `A`
built on the CPU by the provider `weights`.
"""
function CubedSphereKineticEnergy(grid; weights = LinearExactFit(), mesh = CubedSphereKineticMesh(grid))
    N = mesh.N
    FT = eltype(grid)
    arch = architecture(grid)

    D = size(cell_kinetic_fit(weights, mesh, 1)[2], 1)
    u_weights = [zeros(FT, N, N, 6, D) for p in 1:6]
    v_weights = [zeros(FT, N, N, 6, D) for p in 1:6]
    residual = 0.0

    for p in 1:6, j in 1:N, i in 1:N
        slot_weights = cell_slot_weights(mesh, p, i, j, weights)
        isnothing(slot_weights) && error("incomplete stencil at cell ($i, $j) of panel $p")
        Wu, Wv, r = slot_weights
        u_weights[p][i, j, :, :] .= Wu
        v_weights[p][i, j, :, :] .= Wv
        residual = max(residual, r)
    end

    regional(W) = MultiRegionObject(Tuple(on_architecture(arch, W[p]) for p in 1:6))

    return CubedSphereKineticEnergy(weights, regional(u_weights), regional(v_weights), residual)
end

"""Shorthand for `CubedSphereKineticEnergy` with `weights = LinearExactFit(velocity_meaning)`."""
LinearExactKineticEnergy(grid; velocity_meaning = DualArcMean(), mesh = CubedSphereKineticMesh(grid)) =
    CubedSphereKineticEnergy(grid; mesh, weights = LinearExactFit(velocity_meaning))

@inline function reconstructed_velocity_component(i, j, k, d, u, v, Wu, Wv)
    @inbounds begin
        Uu = Wu[i, j, 1, d] * u[i,   j,   k] + Wu[i, j, 2, d] * u[i+1, j,   k] +
             Wu[i, j, 3, d] * u[i,   j-1, k] + Wu[i, j, 4, d] * u[i+1, j-1, k] +
             Wu[i, j, 5, d] * u[i,   j+1, k] + Wu[i, j, 6, d] * u[i+1, j+1, k]

        Uv = Wv[i, j, 1, d] * v[i,   j,   k] + Wv[i, j, 2, d] * v[i,   j+1, k] +
             Wv[i, j, 3, d] * v[i-1, j,   k] + Wv[i, j, 4, d] * v[i-1, j+1, k] +
             Wv[i, j, 5, d] * v[i+1, j,   k] + Wv[i, j, 6, d] * v[i+1, j+1, k]
    end

    return Uu + Uv
end

@kernel function _compute_linear_exact_kinetic_energy!(K, u, v, Wu, Wv)
    i, j, k = @index(Global, NTuple)
    sum_of_squares = zero(eltype(K))
    for d in 1:size(Wu, 4)
        sum_of_squares += reconstructed_velocity_component(i, j, k, d, u, v, Wu, Wv)^2
    end
    @inbounds K[i, j, k] = sum_of_squares / 2
end

"""
    compute_kinetic_energy!(K, scheme::CubedSphereKineticEnergy, u, v)

Compute `K` on the owned cells from the velocities `u`, `v`, whose halos must have been filled together with
the signed exchange `fill_halo_regions!((u, v))`, then fill the halos of `K` as a centre scalar.
"""
function compute_kinetic_energy!(K, scheme::CubedSphereKineticEnergy, u, v)
    grid = K.grid
    arch = architecture(grid)
    @apply_regionally launch!(arch, grid, :xyz, _compute_linear_exact_kinetic_energy!,
                              K, u, v, scheme.u_weights, scheme.v_weights)
    fill_halo_regions!(K)
    return K
end
