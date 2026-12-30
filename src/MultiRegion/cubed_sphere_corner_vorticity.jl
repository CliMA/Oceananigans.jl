#####
##### Fitted vorticity near the corners of the conformal cubed sphere
#####
##### The loop vorticity z⁰ (circulation of the face-normal velocities over the dual area) has an error that grows with
##### resolution one edge from a cube vertex. Here ζ = S z⁰, with S a radius-2 stencil of static coefficients fitted so
##### that ζ is accurate for local quadratic velocity fields. ζ of a discrete gradient stays zero, since every z⁰ of one
##### is zero; and the area-weighted sum of ζ (the global circulation identity) is restored by subtracting the mean of
##### ζ - z⁰. The correction ζ - z⁰ is stored on the grid, where `Γᶠᶠᶜ` adds it, so every momentum advection scheme
##### that reads the vorticity (centered or WENO, ocean or atmosphere) sees the fitted one.
#####

using LinearAlgebra: svd, mul!
using SparseArrays: sparse, nonzeros, rowvals, nzrange
using Oceananigans.Architectures: CPU, architecture, on_architecture
using Oceananigans.Operators: Δxᶠᶜᶜ, Δyᶜᶠᶜ, Δyᶠᶜᶜ, Δxᶜᶠᶜ, Azᶠᶠᶜ

struct CubedSphereCornerVorticity{M, W, U, V, Z, B, A}
    correction :: M      # (nvertices × nfaces) sparse matrix: (S - I) C
    weights    :: W      # dual areas of the vertices, normalized to sum to one
    u_index    :: U      # per panel: linear indices (in the parent array) of the owned u faces
    v_index    :: V
    vertex_index :: Z    # per panel: (linear index in the correction array, global vertex)
    buffers    :: B      # (face velocities, vertex corrections)
    Az         :: A      # per panel: (global vertex order) area Azᶠᶠᶜ of each scattered point
end

@inline unit_vector(a) = a ./ sqrt(sum(abs2, a))
@inline tangent_part(a, r) = a .- sum(a .* r) .* r
@inline cartesian_point(λ, φ) = (cosd(φ) * cosd(λ), cosd(φ) * sind(λ), sind(φ))
dot₃(a, b) = sum(a .* b)
cross₃(a, b) = (a[2]*b[3] - a[3]*b[2], a[3]*b[1] - a[1]*b[3], a[1]*b[2] - a[2]*b[1])

function local_frame(x₀)
    e₁ = unit_vector(tangent_part(abs(x₀[3]) < 0.9 ? (0.0, 0.0, 1.0) : (1.0, 0.0, 0.0), x₀))
    return e₁, cross₃(x₀, e₁)
end

# Tangential parts of e_α × {1, X, Y, X², XY, Y²}, with (X, Y) local coordinates about x₀, and their curls at x₀
function quadratic_test_fields(x₀)
    e = local_frame(x₀)
    monomials = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
    fields = vec([(x -> (X = dot₃(e[1], x .- x₀); Y = dot₃(e[2], x .- x₀); tangent_part(a, x) .* (X^i * Y^j)))
                  for a in e, (i, j) in monomials])
    curls = zeros(2, 6)
    curls[1, 3] = -1
    curls[2, 2] = +1
    return fields, vec(curls)
end

"""
    CubedSphereCornerVorticity(grid; radius = 2, penalty_power = 6, conserve_circulation = true,
                               operator = identity, array = on_architecture(architecture(grid), x))

**Experimental, opt-in.** A 10-day ocean run with `penalty_power = 6` failed where the stock vorticity passed.

Fit the corner vorticity operator of a conformal cubed sphere `grid`. `penalty_power` sets the penalty `h^p |c|²` on
the fit coefficients (`h` the dual grid length on the unit sphere): larger is more accurate and amplifies
grid-scale vorticity more. `operator` converts the sparse matrix for the device (e.g. to a CUDA CSR matrix).
"""
function CubedSphereCornerVorticity(grid; radius = 2, penalty_power = 6, conserve_circulation = true, operator = identity,
                                    modify = (K, C, dual_area, cube_vertex) -> K)
    cpu_grid = on_architecture(CPU(), grid)
    R = Float64(getregion(cpu_grid, 1).radius)
    N = getregion(cpu_grid, 1).Nx

    key(r) = round.(Int, r .* 1e8)
    vertex_of = Dict{NTuple{3, Int}, Int}()
    face_of = Dict{NTuple{3, Int}, Int}()
    positions = NTuple{3, Float64}[]; areas = Float64[]
    face_position = NTuple{3, Float64}[]; face_normal = NTuple{3, Float64}[]; spacing = Float64[]
    ends = NTuple{2, Int}[]
    owned = Vector{NTuple{4, Int}}()

    for p in 1:6
        g = getregion(cpu_grid, p)
        vertex(i, j) = begin
            r = cartesian_point(Float64(g.λᶠᶠᵃ[i, j]), Float64(g.φᶠᶠᵃ[i, j]))
            get!(vertex_of, key(r)) do
                push!(positions, r); push!(areas, Float64(Azᶠᶠᶜ(i, j, 1, g)) / R^2)
                length(positions)
            end
        end

        # the owned faces (i, j ∈ 1:N) of the six panels are all the faces of the sphere, each once
        for d in 1:2, j in 1:N, i in 1:N
            λ, φ = d == 1 ? (g.λᶠᶜᵃ, g.φᶠᶜᵃ) : (g.λᶜᶠᵃ, g.φᶜᶠᵃ)
            r = cartesian_point(Float64(λ[i, j]), Float64(φ[i, j]))
            face_of[key(r)] = length(face_position) + 1
            a, b = vertex(i, j), d == 1 ? vertex(i, j+1) : vertex(i+1, j)
            t = unit_vector(tangent_part(positions[b] .- positions[a], r))
            push!(face_position, r)
            push!(face_normal, d == 1 ? cross₃(t, r) : cross₃(r, t))
            push!(spacing, (d == 1 ? Float64(Δxᶠᶜᶜ(i, j, 1, g)) : Float64(Δyᶜᶠᶜ(i, j, 1, g))) / R)
            push!(ends, (a, b)); push!(owned, (p, i, j, d))
        end
    end

    Nf, Nq = length(face_position), length(positions)
    Nf == 12N^2 && Nq == 6N^2 + 2 || error("could not identify the faces and vertices of the cubed sphere: $Nf, $Nq")

    faces_of = [Int[] for _ in 1:Nq]
    for f in 1:Nf, q in ends[f]
        push!(faces_of[q], f)
    end

    cube_vertex = length.(faces_of) .== 3
    dual_area = [cube_vertex[q] ? 3areas[q] / 4 : areas[q] for q in 1:Nq]

    I, J, V = Int[], Int[], Float64[]
    for q in 1:Nq, f in faces_of[q]
        s = sign(dot₃(positions[q], cross₃(face_position[f] .- positions[q], face_normal[f])))
        push!(I, q); push!(J, f); push!(V, s * spacing[f] / dual_area[q])
    end
    C = sparse(I, J, V, Nq, Nf)
    Cᵀ = sparse(C')

    function patch(q)
        seen = [q]; front = [q]
        for _ in 1:radius
            next = Int[]
            for p in front, f in faces_of[p], p′ in ends[f]
                p′ in seen || (push!(seen, p′); push!(next, p′))
            end
            front = next
        end
        return seen
    end

    I, J, V = Int[], Int[], Float64[]
    rows, values = rowvals(Cᵀ), nonzeros(Cᵀ)
    for q in 1:Nq
        h = sqrt(areas[q])
        fields, curls = quadratic_test_fields(positions[q])
        neighbors = patch(q)
        M = [h * sum(values[n] * dot₃(fields[k](face_position[rows[n]]), face_normal[rows[n]]) for n in nzrange(Cᵀ, p))
             for k in 1:12, p in neighbors]
        B = M[:, 2:end] .- M[:, 1]
        F = svd(B)
        c = F.Vt' * ((F.S ./ (F.S .^ 2 .+ h^penalty_power)) .* (F.U' * (h .* curls .- M[:, 1])))
        push!(I, q); push!(J, q); push!(V, -sum(c))      # S - I
        for (p, cₚ) in zip(neighbors[2:end], c)
            push!(I, q); push!(J, p); push!(V, cₚ)
        end
    end
    E = modify(sparse(I, J, V, Nq, Nq), C, dual_area, cube_vertex) * C   # sparse(...) is S - I
    correction = E ./ R        # per unit (m s⁻¹) face velocity on radius R
    weights = conserve_circulation ? dual_area ./ sum(dual_area) : zeros(Nq)

    # gather and scatter indices, and the stored area that turns the correction into a circulation
    arch = architecture(grid)
    to_device(x) = on_architecture(arch, x)
    u_index = []; v_index = []; vertex_index = []; Az = []
    for p in 1:6
        g = getregion(cpu_grid, p)
        Hx, Hy = g.Hx, g.Hy
        nx = N + 2Hx
        linear(i, j) = (j + Hy - 1) * nx + i + Hx
        for d in 1:2
            faces = findall(o -> o[1] == p && o[4] == d, owned)
            indices = [linear(owned[f][2], owned[f][3]) for f in faces]
            push!(d == 1 ? u_index : v_index, (to_device(indices), to_device(faces)))
        end
        points = Int[]; vertices = Int[]; area = Float64[]
        for j in 1-Hy:N+Hy, i in 1-Hx:N+Hx
            (i < 1 || i > N+1) && (j < 1 || j > N+1) && continue   # corner halo blocks hold no unique vertex
            r = cartesian_point(Float64(g.λᶠᶠᵃ[i, j]), Float64(g.φᶠᶠᵃ[i, j]))
            q = get(vertex_of, key(r), 0)
            q == 0 && continue
            push!(points, linear(i, j)); push!(vertices, q); push!(area, areas[q] * R^2)
        end
        push!(vertex_index, (to_device(points), to_device(vertices)))
        push!(Az, to_device(eltype(grid).(area)))
    end

    return CubedSphereCornerVorticity(operator(correction), to_device(weights), Tuple(u_index), Tuple(v_index),
                                      Tuple(vertex_index), Ref{Any}(nothing), Tuple(Az))
end

"""
    update_corner_vorticity!(fit, grid, u, v)

Store on the panels of `grid` the correction that turns the loop vorticity of `(u, v)` into the fitted one.
Call it whenever `u` and `v` change and before anything reads `ζ₃ᶠᶠᶜ`.
"""
function update_corner_vorticity!(fit::CubedSphereCornerVorticity, grid, u, v)
    Nz = size(getregion(grid, 1), 3)
    Nf = 12 * getregion(grid, 1).Nx^2

    if isnothing(fit.buffers[])
        u₁ = parent(getregion(u, 1))
        fit.buffers[] = (similar(u₁, Float64, Nf, Nz), similar(u₁, Float64, length(fit.weights), Nz))
    end
    U, δ = fit.buffers[]

    for p in 1:6, (field, index) in ((u, fit.u_index[p]), (v, fit.v_index[p]))
        data = getregion(field, p).data
        Hz = -first(axes(data, 3)) + 1
        flat = reshape(parent(data), :, size(parent(data), 3))
        U[index[2], :] .= view(flat, index[1], Hz+1:Hz+Nz)
    end

    mul!(δ, fit.correction, U)
    δ .-= transpose(fit.weights) * δ

    for p in 1:6
        stored = getregion(grid, p).conformal_mapping.corner_vorticity_correction
        flat = reshape(parent(stored), :, Nz)
        points, vertices = fit.vertex_index[p]
        flat[points, :] .= view(δ, vertices, :) .* fit.Az[p]
    end

    return nothing
end
