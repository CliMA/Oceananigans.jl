#####
##### Antisymmetric cell pairing for the vortex force on the conformal cubed sphere C-grid
#####
# For each face e (the u or v point), with the sum over its two cells and the three other faces e′ of each,
#
#     vortex_force(e) = Σ W q̃(e, e′) Φ(e′),    q̃(e, e′) = (qᵉ + qᵉ′) / 2,    W = σₑ σₑ′ (yₑ × yₑ′) / A,
#
# where Φ is the transport through a face (along its positive direction), qᵉ is the vertex quantity q
# reconstructed at face e, yₑ is the midpoint of the side in the gnomonic plane of the cell, σ = ±1 makes the
# face normal outward and A is the area of the cell in that plane. The velocity tendency is
# `vortex_force / Δx` for u and `vortex_force / Δy` for v (dual-arc lengths) when Φ is a volume flux over Δz.
#
# W is antisymmetric and q̃ symmetric, so Σₑ Φ(e) vortex_force(e) = 0 for any qᵘ, qᵛ: upwinding q does no work.
# As for the kinetic energy, the weights are built on the CPU for owned faces, in the panel's own slot order and
# signs, and are never halo-filled. qᵘ and qᵛ are computed on owned faces and exchanged as unsigned scalars.

using Oceananigans.Advection: Advection, WENO, DefaultStencil, VelocityStencil, AbstractUpwindBiasedAdvectionScheme,
                              bias, biased_interpolate_xᶜᶠᶜ, biased_interpolate_yᶠᶜᶜ, materialize_advection
using Oceananigans.Fields: XFaceField, YFaceField
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Operators: ζ₃ᶠᶠᶜ, Δx_qᶜᶠᶜ, Δy_qᶠᶜᶜ, ℑxᶠᵃᵃ, ℑxᶜᵃᵃ, ℑyᵃᶠᵃ, ℑyᵃᶜᵃ
using Oceananigans.Utils: getvalue

export StockPairing, CornerLocal, AveragedFaceQ, SharedVertexQ,
       CubedSphereVortexOperator, CubedSpherePairing, CellPairing, FluxPointPairing, KitePairing, compute_face_vorticity!, vortex_force_uᶠᶜᶜ, vortex_force_vᶜᶠᶜ

# Neighbouring faces of a face: (offset) in the u array or in the v array
const u_face_u_slots = ((-1, 0), (1, 0))
const u_face_v_slots = ((-1, 0), (-1, 1), (0, 0), (0, 1))
const v_face_v_slots = ((0, -1), (0, 1))
const v_face_u_slots = ((0, -1), (1, -1), (0, 0), (1, 0))

#####
##### Weights
#####

gnomonic(o, e, x) = (s = dot3(x, o); (dot3(x, e[1]) / s, dot3(x, e[2]) / s))
cross2(a, b) = a[1] * b[2] - a[2] * b[1]

#####
##### Vortex weight providers: `cell_pairing(provider, mesh, c)` returns `W(f, g)` for two global faces of cell
##### `c`, antisymmetric, in the global face orientation. A new scheme is a new method.
#####

"""
Antisymmetric pairing `σ σ′ (y × y′) / A` with edge midpoints `y`.

**REJECTED (scheme C): numerically unstable.** Kept for reference; do not use in simulations.
"""
struct CellPairing end

"""
As `CellPairing`, with the face (mass flux) points in place of the edge midpoints.

**Experimental.** A variant of the REJECTED, numerically unstable scheme C pairing; no stability result of its own.
"""
struct FluxPointPairing end

"""
TRiSK weights (Thuburn et al. 2009, equation 33) with R the fraction of the cell in the spherical kite of each
vertex. A negative control: compatible with mass-flux remapping, not convergent at cube corners.
"""
struct KitePairing end

# the cell in its gnomonic plane: projection, the faces' outward signs and the projected area
function gnomonic_cell(mesh, c)
    o = mesh.centers[c]
    e = tangent_frame(o)
    faces = mesh.cell_faces[c]
    vertices = unique(q for f in faces for q in mesh.face_ends[f])
    points = [gnomonic(o, e, mesh.vertices[q]) for q in vertices]
    points = points[sortperm([atan(p[2], p[1]) for p in points])]
    area = sum(cross2(points[n], points[mod1(n+1, 4)]) for n in 1:4) / 2
    project(x) = gnomonic(o, e, x)
    outward(f) = mesh.face_cells[f][1] == c ? 1.0 : -1.0
    return project, outward, area
end

function cell_pairing(::CellPairing, mesh, c)
    project, outward, area = gnomonic_cell(mesh, c)
    midpoint(f) = (project(mesh.vertices[mesh.face_ends[f][1]]) .+ project(mesh.vertices[mesh.face_ends[f][2]])) ./ 2
    return (f, g) -> outward(f) * outward(g) * cross2(midpoint(f), midpoint(g)) / area
end

function cell_pairing(::FluxPointPairing, mesh, c)
    project, outward, area = gnomonic_cell(mesh, c)
    point(f) = project(mesh.face_points[f])
    return (f, g) -> outward(f) * outward(g) * cross2(point(f), point(g)) / area
end

# area of a spherical triangle with unit-vector corners
triangle_area(a, b, c) =
    abs(2atan(dot3(a, (b[2]*c[3] - b[3]*c[2], b[3]*c[1] - b[1]*c[3], b[1]*c[2] - b[2]*c[1])),
              1 + dot3(a, b) + dot3(b, c) + dot3(c, a)))

function cell_pairing(::KitePairing, mesh, c)
    project, outward, area = gnomonic_cell(mesh, c)
    # faces counter-clockwise, and the vertex shared by each with the next one
    angle(f) = (p = project(mesh.face_points[f]); atan(p[2], p[1]))
    faces = sort(collect(mesh.cell_faces[c]); by = angle)
    vertex(n) = only(intersect(mesh.face_ends[faces[n]], mesh.face_ends[faces[mod1(n+1, 4)]]))
    center = mesh.centers[c]
    kite(n) = (q = mesh.vertices[vertex(n)];
               triangle_area(center, mesh.face_points[faces[n]], q) +
               triangle_area(center, q, mesh.face_points[faces[mod1(n+1, 4)]]))
    kites = [kite(n) for n in 1:4]
    R = kites ./ sum(kites)

    return function (f, g)
        first_face = findfirst(==(f), faces)
        steps = mod(findfirst(==(g), faces) - first_face, 4)
        passed = sum(R[mod1(first_face + n, 4)] for n in 0:steps-1; init = 0.0)
        return outward(f) * outward(g) * (1/2 - passed)
    end
end

cell_pairing(mesh, c) = cell_pairing(CellPairing(), mesh, c)

"""
The energy-conserving weights: exactly ±1/4 for two faces of a cell that share a vertex, zero for opposite faces.
With `SharedVertexQ` this is intended to reproduce the vortex force of
`VectorInvariant(vorticity_scheme = EnergyConserving())`. (`FaceMeanSquare` is not the stock kinetic energy on the
cubed sphere, which accounts for the angle between the faces; leave the kinetic weights at their default for that.)

**Known defect:** it does not match the stock scheme near the panel corners (the cube vertices), where the
difference is of order one. It agrees wherever `i` or `j` is at least three points from the panel edges.
"""
struct StockPairing end

function cell_pairing(::StockPairing, mesh, c)
    geometric = cell_pairing(CellPairing(), mesh, c)
    adjacent(f, g) = !isempty(intersect(mesh.face_ends[f], mesh.face_ends[g]))
    return (f, g) -> adjacent(f, g) ? sign(geometric(f, g)) / 4 : 0.0
end

"""
    CornerLocal(weights; rings = 1, base = StockPairing())

`weights` in the cells within `rings` rings of a cube vertex and `base` everywhere else. Antisymmetry holds cell by
cell, so the vortex force still does no work. For `CubedSphereKineticEnergy` pass `base = FaceMeanSquare()`.
"""
struct CornerLocal{W, B}
    weights :: W
    rings :: Int
    base :: B
end

CornerLocal(weights; rings = 1, base = StockPairing()) = CornerLocal(weights, rings, base)

# whether cell `c` is within `rings` rings (of cells sharing a vertex) of a cube vertex, one with three faces
function near_cube_vertex(mesh, c, rings)
    cells = Set(c)
    for ring in 1:rings
        vertices = Set(q for d in cells for f in mesh.cell_faces[d] for q in mesh.face_ends[f])
        any(q -> length(mesh.vertex_faces[q]) == 3, vertices) && return true
        ring < rings && union!(cells, (d for q in vertices for f in mesh.vertex_faces[q] for d in mesh.face_cells[f]))
    end
    return false
end

cell_pairing(local_::CornerLocal, mesh, c) =
    cell_pairing(near_cube_vertex(mesh, c, local_.rings) ? local_.weights : local_.base, mesh, c)

#####
##### Where q sits in the pair (f, g) of faces
#####

"""
`q̃ = (q_f + q_g) / 2`, with `q_f` the value (centred or upwinded) at face `f`.

**REJECTED (scheme C): numerically unstable.** Kept for reference; do not use in simulations.
"""
struct AveragedFaceQ end

"""
    SharedVertexQ(q = relative_vorticity)

`q̃` is the value of `q` at the vertex that the two faces share (the average of the two faces' values for opposite
faces), centred only. `q` is a `(Face, Face, Center)` field or a function `q(i, j, k, grid, args...)` with the
arguments of the transports; it is read in the tendency kernel, so the operator holds it.
"""
struct SharedVertexQ{Q}
    q :: Q
end

SharedVertexQ() = SharedVertexQ(relative_vorticity)

default_q_location(weights) = AveragedFaceQ()
default_q_location(::Union{StockPairing, CornerLocal}) = SharedVertexQ()

Utils.getregion(l::SharedVertexQ, r) = SharedVertexQ(getregion(l.q, r))
Utils._getregion(l::SharedVertexQ, r) = getregion(l, r)
Adapt.adapt_structure(to, l::SharedVertexQ) = SharedVertexQ(adapt(to, l.q))

# Weights of the u face (d = 1) or v face (d = 2) at (i, j) of panel p, ordered as the slots, in the slot
# signs of that panel. The face may be a halo face (used to test the two panels of a seam against each other).
function face_slot_weights(mesh, p, d, i, j, provider = CellPairing())
    Hx, Hy = mesh.halo
    own_ids = d == 1 ? mesh.u_ids[p] : mesh.v_ids[p]
    other_ids = d == 1 ? mesh.v_ids[p] : mesh.u_ids[p]
    own_slots = d == 1 ? u_face_u_slots : v_face_v_slots
    other_slots = d == 1 ? u_face_v_slots : v_face_u_slots

    id = own_ids[i+Hx, j+Hy]
    f = abs(id)

    slots = vcat([own_ids[i+Δi+Hx, j+Δj+Hy] for (Δi, Δj) in own_slots],
                 [other_ids[i+Δi+Hx, j+Δj+Hy] for (Δi, Δj) in other_slots])

    weights = zeros(6)
    found = 0
    for c in mesh.face_cells[f]
        W = cell_pairing(provider, mesh, c)
        for g in mesh.cell_faces[c]
            g == f && continue
            s = findfirst(n -> abs(n) == g, slots)
            isnothing(s) && error("missing neighbour of face ($i, $j) of panel $p")
            weights[s] = sign(id) * sign(slots[s]) * W(f, g)
            found += 1
        end
    end
    found == 6 || error("expected six neighbours")

    return weights
end

#####
##### The pairing and its storage
#####

struct CubedSphereVortexOperator{W, Qu, Qv, S, L, T, R}
    u_weights :: W       # per panel, (Nx, Ny, 6)
    v_weights :: W
    qᵘ :: Qu             # q reconstructed at u faces
    qᵛ :: Qv
    scheme :: S          # upwind-biased reconstruction of q, or `nothing` for second-order centred
    lower_schemes :: L   # lower orders, used on the cube edges next to the cube vertices
    stencil :: T         # smoothness stencil of the reconstruction
    q_location :: R      # `AveragedFaceQ` or `SharedVertexQ`
end

lower_order_schemes(scheme, grid) = ()
function lower_order_schemes(scheme::WENO{N, FT}, grid) where {N, FT}
    lower(M) = materialize_advection(WENO(FT; order = 2M - 1, boundary_extrapolation = scheme.boundary_extrapolation), grid)
    return ntuple(n -> lower(n + 1), Val(max(N - 2, 0)))
end

"""
    CubedSphereVortexOperator(grid; weights = CellPairing(), scheme = nothing, stencil = VelocityStencil(), mesh)

Weights of the antisymmetric cell pairing of the conformal cubed sphere `grid`, and the storage of `q` at faces.

The default `weights = CellPairing()` is scheme C: **REJECTED, numerically unstable**.
`scheme` is the upwind-biased reconstruction of `q` (for example `WENO(order = 9)`), or `nothing` for centred.
"""
function CubedSphereVortexOperator(grid; weights = CellPairing(), scheme = nothing, stencil = VelocityStencil(),
                                   q_location = default_q_location(weights),
                            mesh = CubedSphereKineticMesh(underlying_multiregion(grid)))
    N = mesh.N
    FT = eltype(grid)
    arch = architecture(grid)

    q_location isa SharedVertexQ && !isnothing(scheme) &&
        throw(ArgumentError("SharedVertexQ is centred: pass scheme = nothing"))

    u_weights = [zeros(FT, N, N, 6) for p in 1:6]
    v_weights = [zeros(FT, N, N, 6) for p in 1:6]
    for p in 1:6, j in 1:N, i in 1:N
        u_weights[p][i, j, :] .= face_slot_weights(mesh, p, 1, i, j, weights)
        v_weights[p][i, j, :] .= face_slot_weights(mesh, p, 2, i, j, weights)
    end

    regional(W) = MultiRegionObject(Tuple(on_architecture(arch, W[p]) for p in 1:6))
    scheme = isnothing(scheme) ? nothing : materialize_advection(scheme, grid)

    return CubedSphereVortexOperator(regional(u_weights), regional(v_weights), XFaceField(grid), YFaceField(grid),
                              scheme, lower_order_schemes(scheme, grid), stencil, q_location)
end

const CubedSpherePairing = CubedSphereVortexOperator

underlying_multiregion(grid) = grid
underlying_multiregion(grid::ImmersedBoundaryGrid) = grid.underlying_grid

Base.summary(p::CubedSphereVortexOperator) = string("CubedSphereVortexOperator(", isnothing(p.scheme) ? "centred" : summary(p.scheme), ")")
Base.show(io::IO, p::CubedSphereVortexOperator) = print(io, summary(p))

Utils.getregion(p::CubedSphereVortexOperator, r) =
    CubedSphereVortexOperator(getregion(p.u_weights, r), getregion(p.v_weights, r), getregion(p.qᵘ, r), getregion(p.qᵛ, r),
                       p.scheme, p.lower_schemes, p.stencil,
                              getregion(p.q_location, r))

Utils._getregion(p::CubedSphereVortexOperator, r) = getregion(p, r)

Adapt.adapt_structure(to, p::CubedSphereVortexOperator) =
    CubedSphereVortexOperator(adapt(to, p.u_weights), adapt(to, p.v_weights), adapt(to, p.qᵘ), adapt(to, p.qᵛ),
                       adapt(to, p.scheme), adapt(to, p.lower_schemes), adapt(to, p.stencil),
                              adapt(to, p.q_location))

#####
##### Transports and q
#####

# Volume transports per unit depth. Any function `Φ(i, j, k, grid, u, v, args...)` can replace them.
@inline x_transport(i, j, k, grid, u, v, args...) = Δy_qᶠᶜᶜ(i, j, k, grid, u)
@inline y_transport(i, j, k, grid, u, v, args...) = Δx_qᶜᶠᶜ(i, j, k, grid, v)

@inline relative_vorticity(i, j, k, grid, u, v, args...) = ζ₃ᶠᶠᶜ(i, j, k, grid, u, v)

#####
##### Reconstruction of q at faces, upwinded by the transverse transport
#####

@inline upwind_qᶠᶜᶜ(i, j, k, grid, scheme, stencil, ψ, b, args...) =
    biased_interpolate_yᶠᶜᶜ(i, j, k, grid, scheme, b, ψ, stencil, args...)
@inline upwind_qᶜᶠᶜ(i, j, k, grid, scheme, stencil, ψ, b, args...) =
    biased_interpolate_xᶜᶠᶜ(i, j, k, grid, scheme, b, ψ, stencil, args...)

# `ψ` is either a field or a function `ψ(i, j, k, grid, args...)`
@inline centred_qᶠᶜᶜ(i, j, k, grid, ψ, args...) = (getvalue(ψ, i, j, k, grid, args...) + getvalue(ψ, i, j+1, k, grid, args...)) / 2
@inline centred_qᶜᶠᶜ(i, j, k, grid, ψ, args...) = (getvalue(ψ, i, j, k, grid, args...) + getvalue(ψ, i+1, j, k, grid, args...)) / 2

@inline transverse_at_u(i, j, k, grid, Φᵛ, args...) = ℑxᶠᵃᵃ(i, j, k, grid, ℑyᵃᶜᵃ, Φᵛ, args...)
@inline transverse_at_v(i, j, k, grid, Φᵘ, args...) = ℑyᵃᶠᵃ(i, j, k, grid, ℑxᶜᵃᵃ, Φᵘ, args...)

@kernel function _reconstruct_face_q!(qᵘ, qᵛ, grid, scheme, stencil, ψ, Φᵘ, Φᵛ, args)
    i, j, k = @index(Global, NTuple)
    bᵘ = bias(transverse_at_u(i, j, k, grid, Φᵛ, args...))
    bᵛ = bias(transverse_at_v(i, j, k, grid, Φᵘ, args...))
    @inbounds qᵘ[i, j, k] = upwind_qᶠᶜᶜ(i, j, k, grid, scheme, stencil, ψ, bᵘ, args...)
    @inbounds qᵛ[i, j, k] = upwind_qᶜᶠᶜ(i, j, k, grid, scheme, stencil, ψ, bᵛ, args...)
end

@kernel function _centre_face_q!(qᵘ, qᵛ, grid, ψ, args)
    i, j, k = @index(Global, NTuple)
    @inbounds qᵘ[i, j, k] = centred_qᶠᶜᶜ(i, j, k, grid, ψ, args...)
    @inbounds qᵛ[i, j, k] = centred_qᶜᶠᶜ(i, j, k, grid, ψ, args...)
end

##### Cube edges. The line of vertices through an edge face runs along the cube edge and ends at cube vertices.
##### Only values on the line are used: with `u` upstream and `d` downstream vertices beyond the face, the order
##### is 2M - 1 with M = min(u + 1, d + 2), and centred when M = 1. (Selection without branches.)

@inline buffer(::WENO{N}) where N = N

@inline select_order_u(value, available, i, j, k, grid, ::Tuple{}, args...) = value
@inline function select_order_u(value, available, i, j, k, grid, schemes::Tuple, stencil, ψ, b, args...)
    scheme = first(schemes)
    candidate = upwind_qᶠᶜᶜ(i, j, k, grid, scheme, stencil, ψ, b, args...)
    value = ifelse(available ≥ buffer(scheme), candidate, value)
    return select_order_u(value, available, i, j, k, grid, Base.tail(schemes), stencil, ψ, b, args...)
end

@inline select_order_v(value, available, i, j, k, grid, ::Tuple{}, args...) = value
@inline function select_order_v(value, available, i, j, k, grid, schemes::Tuple, stencil, ψ, b, args...)
    scheme = first(schemes)
    candidate = upwind_qᶜᶠᶜ(i, j, k, grid, scheme, stencil, ψ, b, args...)
    value = ifelse(available ≥ buffer(scheme), candidate, value)
    return select_order_v(value, available, i, j, k, grid, Base.tail(schemes), stencil, ψ, b, args...)
end

@inline function available_buffer(n, N, transverse)
    below, above = n - 1, N - n
    upstream = ifelse(transverse > 0, below, above)
    downstream = ifelse(transverse > 0, above, below)
    return min(upstream + 1, downstream + 2)
end

@kernel function _reconstruct_west_edge_q!(qᵘ, grid, schemes, stencil, ψ, Φᵛ, args)
    j, k = @index(Global, NTuple)
    transverse = transverse_at_u(1, j, k, grid, Φᵛ, args...)
    available = available_buffer(j, size(grid, 2), transverse)
    value = centred_qᶠᶜᶜ(1, j, k, grid, ψ, args...)
    @inbounds qᵘ[1, j, k] = select_order_u(value, available, 1, j, k, grid, schemes, stencil, ψ, bias(transverse), args...)
end

@kernel function _reconstruct_south_edge_q!(qᵛ, grid, schemes, stencil, ψ, Φᵘ, args)
    i, k = @index(Global, NTuple)
    transverse = transverse_at_v(i, 1, k, grid, Φᵘ, args...)
    available = available_buffer(i, size(grid, 1), transverse)
    value = centred_qᶜᶠᶜ(i, 1, k, grid, ψ, args...)
    @inbounds qᵛ[i, 1, k] = select_order_v(value, available, i, 1, k, grid, schemes, stencil, ψ, bias(transverse), args...)
end

reconstruct_edges!(qᵘ, qᵛ, grid, ::Nothing, lower, stencil, ψ, Φᵘ, Φᵛ, args) = nothing

function reconstruct_edges!(qᵘ, qᵛ, grid, scheme, lower, stencil, ψ, Φᵘ, Φᵛ, args)
    arch = architecture(grid)
    schemes = (lower..., scheme)
    Nz = size(grid, 3)
    # every panel owns its west and south edges; together these are the twelve edges of the cube
    launch!(arch, grid, KernelParameters(1:size(grid, 2), 1:Nz), _reconstruct_west_edge_q!,
            qᵘ, grid, schemes, stencil, ψ, Φᵛ, args)
    launch!(arch, grid, KernelParameters(1:size(grid, 1), 1:Nz), _reconstruct_south_edge_q!,
            qᵛ, grid, schemes, stencil, ψ, Φᵘ, args)
    return nothing
end

"""
    compute_face_vorticity!(pairing, u, v, args...; q = nothing, Φᵘ = x_transport, Φᵛ = y_transport)

Reconstruct the vertex quantity at the faces into `pairing.qᵘ` and `pairing.qᵛ`, and exchange them.

`q` is a `(Face, Face, Center)` field with filled halos, for example `(ζ + f) / ρ`; with `q = nothing` the
relative vorticity of `u` and `v` is used. `Φᵘ(i, j, k, grid, u, v, args...)` and `Φᵛ` are the transports that
set the upwind direction. The halos of `u`, `v` and of whatever `Φᵘ`, `Φᵛ` read must be filled.
"""
function compute_face_vorticity!(pairing::CubedSphereVortexOperator, u, v, args...; q = nothing, Φᵘ = x_transport, Φᵛ = y_transport)
    pairing.q_location isa SharedVertexQ && return nothing # q is read in the tendency kernel
    grid = pairing.qᵘ.grid
    ψ = isnothing(q) ? relative_vorticity : q
    ψ_args = (u, v, args...)

    arch = architecture(grid)
    if isnothing(pairing.scheme)
        @apply_regionally launch!(arch, grid, :xyz, _centre_face_q!, pairing.qᵘ, pairing.qᵛ, grid, ψ, ψ_args)
    else
        @apply_regionally launch!(arch, grid, :xyz, _reconstruct_face_q!, pairing.qᵘ, pairing.qᵛ, grid,
                                  pairing.scheme, pairing.stencil, ψ, Φᵘ, Φᵛ, ψ_args)
    end
    @apply_regionally reconstruct_edges!(pairing.qᵘ, pairing.qᵛ, grid, pairing.scheme, pairing.lower_schemes,
                                         pairing.stencil, ψ, Φᵘ, Φᵛ, ψ_args)
    fill_halo_regions!((pairing.qᵘ, pairing.qᵛ); signed = false)

    return nothing
end

#####
##### Pointwise vortex force, for use in tendency kernels
#####

"""
    vortex_force_uᶠᶜᶜ(i, j, k, grid, pairing, Φᵘ, Φᵛ, args...)

`Σ W q̃ Φ′` at the u point, with `pairing` the pairing of this region and `Φᵘ(i, j, k, grid, args...)`,
`Φᵛ` the transports. It has the sign of `∂t u`; divide by `Δxᶠᶜᶜ` (and by `Δz` if `Φ` is per level).
"""
@inline vortex_force_uᶠᶜᶜ(i, j, k, grid, pairing, Φᵘ::F, Φᵛ::G, args...) where {F, G} =
    vortex_force_u(i, j, k, grid, pairing.q_location, pairing, Φᵘ, Φᵛ, args...)

@inline function vortex_force_u(i, j, k, grid, ::AveragedFaceQ, pairing, Φᵘ::F, Φᵛ::G, args...) where {F, G}
    W, qᵘ, qᵛ = pairing.u_weights, pairing.qᵘ, pairing.qᵛ
    @inbounds begin
        q₀ = qᵘ[i, j, k]
        return (W[i, j, 1] * (q₀ + qᵘ[i-1, j,   k]) * Φᵘ(i-1, j,   k, grid, args...) +
                W[i, j, 2] * (q₀ + qᵘ[i+1, j,   k]) * Φᵘ(i+1, j,   k, grid, args...) +
                W[i, j, 3] * (q₀ + qᵛ[i-1, j,   k]) * Φᵛ(i-1, j,   k, grid, args...) +
                W[i, j, 4] * (q₀ + qᵛ[i-1, j+1, k]) * Φᵛ(i-1, j+1, k, grid, args...) +
                W[i, j, 5] * (q₀ + qᵛ[i,   j,   k]) * Φᵛ(i,   j,   k, grid, args...) +
                W[i, j, 6] * (q₀ + qᵛ[i,   j+1, k]) * Φᵛ(i,   j+1, k, grid, args...)) / 2
    end
end

"""
    vortex_force_vᶜᶠᶜ(i, j, k, grid, pairing, Φᵘ, Φᵛ, args...)

As [`vortex_force_uᶠᶜᶜ`](@ref), at the v point, with the sign of `∂t v`; divide by `Δyᶜᶠᶜ`.
"""
@inline vortex_force_vᶜᶠᶜ(i, j, k, grid, pairing, Φᵘ::F, Φᵛ::G, args...) where {F, G} =
    vortex_force_v(i, j, k, grid, pairing.q_location, pairing, Φᵘ, Φᵛ, args...)

@inline function vortex_force_v(i, j, k, grid, ::AveragedFaceQ, pairing, Φᵘ::F, Φᵛ::G, args...) where {F, G}
    W, qᵘ, qᵛ = pairing.v_weights, pairing.qᵘ, pairing.qᵛ
    @inbounds begin
        q₀ = qᵛ[i, j, k]
        return (W[i, j, 1] * (q₀ + qᵛ[i,   j-1, k]) * Φᵛ(i,   j-1, k, grid, args...) +
                W[i, j, 2] * (q₀ + qᵛ[i,   j+1, k]) * Φᵛ(i,   j+1, k, grid, args...) +
                W[i, j, 3] * (q₀ + qᵘ[i,   j-1, k]) * Φᵘ(i,   j-1, k, grid, args...) +
                W[i, j, 4] * (q₀ + qᵘ[i+1, j-1, k]) * Φᵘ(i+1, j-1, k, grid, args...) +
                W[i, j, 5] * (q₀ + qᵘ[i,   j,   k]) * Φᵘ(i,   j,   k, grid, args...) +
                W[i, j, 6] * (q₀ + qᵘ[i+1, j,   k]) * Φᵘ(i+1, j,   k, grid, args...)) / 2
    end
end

# Shared-vertex q. The slots are those above: two opposite faces, then the four faces sharing a vertex with this one.
@inline function vortex_force_u(i, j, k, grid, l::SharedVertexQ, pairing, Φᵘ::F, Φᵛ::G, args...) where {F, G}
    W, q = pairing.u_weights, l.q
    q₋ = getvalue(q, i, j,   k, grid, args...)
    q₊ = getvalue(q, i, j+1, k, grid, args...)
    q_west = (getvalue(q, i-1, j, k, grid, args...) + getvalue(q, i-1, j+1, k, grid, args...)) / 2
    q_east = (getvalue(q, i+1, j, k, grid, args...) + getvalue(q, i+1, j+1, k, grid, args...)) / 2
    q₀ = (q₋ + q₊) / 2
    @inbounds return (W[i, j, 1] * (q₀ + q_west) / 2 * Φᵘ(i-1, j,   k, grid, args...) +
                      W[i, j, 2] * (q₀ + q_east) / 2 * Φᵘ(i+1, j,   k, grid, args...) +
                      W[i, j, 3] * q₋ * Φᵛ(i-1, j,   k, grid, args...) +
                      W[i, j, 4] * q₊ * Φᵛ(i-1, j+1, k, grid, args...) +
                      W[i, j, 5] * q₋ * Φᵛ(i,   j,   k, grid, args...) +
                      W[i, j, 6] * q₊ * Φᵛ(i,   j+1, k, grid, args...))
end

@inline function vortex_force_v(i, j, k, grid, l::SharedVertexQ, pairing, Φᵘ::F, Φᵛ::G, args...) where {F, G}
    W, q = pairing.v_weights, l.q
    q₋ = getvalue(q, i,   j, k, grid, args...)
    q₊ = getvalue(q, i+1, j, k, grid, args...)
    q_south = (getvalue(q, i, j-1, k, grid, args...) + getvalue(q, i+1, j-1, k, grid, args...)) / 2
    q_north = (getvalue(q, i, j+1, k, grid, args...) + getvalue(q, i+1, j+1, k, grid, args...)) / 2
    q₀ = (q₋ + q₊) / 2
    @inbounds return (W[i, j, 1] * (q₀ + q_south) / 2 * Φᵛ(i,   j-1, k, grid, args...) +
                      W[i, j, 2] * (q₀ + q_north) / 2 * Φᵛ(i,   j+1, k, grid, args...) +
                      W[i, j, 3] * q₋ * Φᵘ(i,   j-1, k, grid, args...) +
                      W[i, j, 4] * q₊ * Φᵘ(i+1, j-1, k, grid, args...) +
                      W[i, j, 5] * q₋ * Φᵘ(i,   j,   k, grid, args...) +
                      W[i, j, 6] * q₊ * Φᵘ(i+1, j,   k, grid, args...))
end
