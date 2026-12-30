#####
##### Shallow water with covariant velocity components on the conformal cubed sphere
#####
##### `solution.u`, `solution.v` are the mean tangential velocities along the dual edges. Stock Oceananigans
##### stencils act on them, on the face-normal velocities ũ = H v, on the vorticity and on the kinetic energy;
##### the static sparse corrections of `cubed_sphere_covariant_operators.jl` are added on global numberings.
##### Prototype: CPU, one level, stationary parameters.
#####

using Oceananigans.Advection: AbstractUpwindBiasedAdvectionScheme, Centered, VectorInvariant,
                              biased_interpolate_xᶜᶠᶜ, biased_interpolate_yᶠᶜᶜ, bias,
                              symmetric_interpolate_xᶜᶠᶜ, symmetric_interpolate_yᶠᶜᶜ
using Oceananigans.Models.ShallowWaterModels: ShallowWaterModels, ShallowWaterModel, VectorInvariantFormulation, div_Uc
using Oceananigans.Operators: Operators, Γᶠᶠᶜ, Δxᶠᶜᶜ, Δyᶜᶠᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ, Δx_qᶜᶠᶜ, Δy_qᶠᶜᶜ,
                              ℑxᶜᵃᵃ, ℑxᶠᵃᵃ, ℑyᵃᶜᵃ, ℑyᵃᶠᵃ, δxᶠᵃᵃ, δyᵃᶠᵃ
using Oceananigans.Fields: CenterField
using Oceananigans.Grids: inactive_cell
using Oceananigans.TimeSteppers: _rk3_substep_field!
using Oceananigans.Utils: launch!

export CovariantFormulation, set_covariant_velocity!, set_depth!

struct CovariantOperators{M, D, H, P, A, K, W, I, F}
    mesh :: M
    dual :: D
    δH :: H                 # H - I, sparse (nfaces × nfaces)
    pairs :: P              # (target, source, vertex, coefficient) added to the stencils' vorticity flux
    upwind_pairs :: A       # the whole pairing, stock and extra, which carries the upwind deviations
    kinetic_fit :: K
    fitted_cells :: Vector{Int}
    wet_face :: W           # 1 on wet faces, 0 on faces next to a dry cell
    index :: I              # gather/scatter index lists
    fields :: F             # ũ, ṽ, ζ, K, Φu, Φv, δtᵘ, δtᵛ, f, dual area
end

struct CovariantFormulation{O}
    operators :: O
    upwind_speed :: Float64
end

underlying(grid) = grid
underlying(grid::ImmersedBoundaryGrid) = grid.underlying_grid

"""
    CovariantFormulation(grid; metric_correction = true, rings = typemax(Int),
                         coriolis_parameter = x -> 0, upwind_speed = 0.1)

**Experimental, parked prototype** (CPU, one level): vorticity at the cube corners has not been shown to converge
in model runs. Covariant-velocity formulation of `ShallowWaterModel` on a `ConformalCubedSphereGrid` (or an
`ImmersedBoundaryGrid` of one). With `metric_correction = false` the stock stencils are used
(H = I, stored vertex areas, stock pairing and kinetic energy), as a control. `rings` confines the
corrections to faces within that many edges of a cube vertex. `coriolis_parameter(x)` is evaluated at
unit position vectors.
"""
function CovariantFormulation(grid; metric_correction = true, rings = typemax(Int),
                              coriolis_parameter = x -> 0, upwind_speed = 0.1)
    ugrid = underlying(grid)
    architecture(ugrid) isa CPU || error("CovariantFormulation is CPU only")
    size(getregion(ugrid, 1), 3) == 1 || error("CovariantFormulation supports one level")

    m = CubedSphereMesh(ugrid)
    d = DualGeometry(m)
    N = m.N
    R = Float64(getregion(ugrid, 1).radius)
    Nf, Nq, Nc = number_of_faces(m), number_of_vertices(m), number_of_cells(m)

    distance = cube_vertex_distance(m)
    face_distance = [minimum(distance[q] for q in m.face_vertices[f]) for f in 1:Nf]
    cell_distance = [minimum(face_distance[f] for f in m.cell_faces[c]) for c in 1:Nc]

    # wet cells and faces
    wet_cell = trues(Nc)
    c = 0
    for p in 1:6, j in 1:N, i in 1:N
        c += 1
        wet_cell[c] = !inactive_cell(i, j, 1, getregion(grid, p))
    end
    wet_face = [Float64(wet_cell[m.face_cells[f][1]] & wet_cell[m.face_cells[f][2]]) for f in 1:Nf]

    stock = stock_pairs(m)
    if metric_correction
        δM, hodge_residual = hodge_correction(m, d)
        ΔA = m.dual_length .* m.face_length
        I, J, V = findnz(δM)
        keep = [face_distance[i] <= rings && face_distance[j] <= rings for (i, j) in zip(I, J)]
        M = Diagonal(ΔA) + sparse(I[keep], J[keep], V[keep], Nf, Nf)
        isposdef(Symmetric(M)) || error("the metric map H is not positive definite")
        δH = sparse(I[keep], J[keep], V[keep] ./ ΔA[I[keep]], Nf, Nf)

        extra, pairing_residual = pairing_correction(m, d, stock)
        entries = Tuple{Int, Int, Int, Float64}[]
        for (f, g, q, coefficient) in extra
            (face_distance[f] <= rings && face_distance[g] <= rings) || continue
            push!(entries, (f, g, q, +coefficient / ΔA[f]))
            push!(entries, (g, f, q, -coefficient / ΔA[g]))
        end

        fit = KineticFit(m, d)
        fitted_cells = [c for c in 1:Nc if cell_distance[c] <= rings && all(f -> wet_face[f] == 1, fit.faces[c])]
        @info "Covariant operators" hodge_residual pairing_residual
    else
        δH = sparse(Int[], Int[], Float64[], Nf, Nf)
        entries = Tuple{Int, Int, Int, Float64}[]
        fit = nothing
        fitted_cells = Int[]
    end

    # index lists: linear indices into the parent arrays
    H = getregion(ugrid, 1).Hx
    linear(i, j) = (j + H - 1) * (N + 2H) + i + H

    vertex_of = Dict(position_key(r) => q for (q, r) in enumerate(m.vertex_position))
    u_faces = [Tuple{Int, Int}[] for _ in 1:6]
    v_faces = [Tuple{Int, Int}[] for _ in 1:6]
    for (f, (p, i, j, dir)) in enumerate(m.face_owner)
        push!(dir == 1 ? u_faces[p] : v_faces[p], (linear(i, j), f))
    end
    cells = [[(linear(i, j), (p-1) * N^2 + (j-1) * N + i) for j in 1:N for i in 1:N] for p in 1:6]
    vertex_points = [Tuple{Int, Int}[] for _ in 1:6]          # every point of every panel
    vertex_source = fill((0, 0), Nq)                          # one (panel, point) with 1 ≤ i, j ≤ N+1
    for p in 1:6
        g = getregion(ugrid, p)
        for j in 1-H:N+H, i in 1-H:N+H
            (i < 1 || i > N+1) && (j < 1 || j > N+1) && continue  # corner halo blocks hold no vertex
            r = cartesian_point(Float64(g.λᶠᶠᵃ[i, j]), Float64(g.φᶠᶠᵃ[i, j]))
            q = get(vertex_of, position_key(r), 0)
            q == 0 && continue
            push!(vertex_points[p], (linear(i, j), q))
            (1 <= i <= N+1 && 1 <= j <= N+1) && vertex_source[q] == (0, 0) && (vertex_source[q] = (p, linear(i, j)))
        end
    end
    all(s -> s != (0, 0), vertex_source) || error("a vertex has no owner")
    index = (; u_faces, v_faces, cells, vertex_points, vertex_source)

    ũ, ṽ = XFaceField(ugrid), YFaceField(ugrid)
    vertex_field() = Field{Face, Face, Center}(ugrid)
    fields = (; ũ, ṽ, ζ = vertex_field(), K = CenterField(ugrid),
              Φu = XFaceField(ugrid), Φv = YFaceField(ugrid), δtu = XFaceField(ugrid), δtv = YFaceField(ugrid),
              f = vertex_field(), Ad = vertex_field())

    # Coriolis parameter and the area that divides the circulation
    f_vertex = Float64[coriolis_parameter(r) for r in m.vertex_position]
    scatter_vertices!(fields.f, f_vertex, index)
    for p in 1:6
        g = getregion(ugrid, p)
        Ad = getregion(fields.Ad, p)
        for j in 1-H:N+H, i in 1-H:N+H
            Ad[i, j, 1] = Operators.Azᶠᶠᶜ(i, j, 1, g)
        end
    end
    if metric_correction
        for p in 1:6
            flat = level(getregion(fields.Ad, p))
            for (point, q) in vertex_points[p]
                distance[q] <= rings || continue
                flat[point] = d.areas[q] * R^2 * (m.cube_vertex[q] ? 4/3 : 1)
            end
        end
    end

    all_pairs = directed_pairs(m, stock)
    append!(all_pairs, entries)

    # make the flux of the stencils, as they read the halos near the cube corners, equal the global pairing
    if metric_correction
        fix, fixed_faces = stencil_correction(ugrid, m, index, fields, directed_pairs(m, stock))
        append!(entries, fix)
        @info "Covariant stencils: corner correction to the stock pairing" faces = fixed_faces entries = length(fix)
    end

    operators = CovariantOperators(m, d, δH, entries, all_pairs, fit, fitted_cells, wet_face, index, fields)

    return CovariantFormulation(operators, Float64(upwind_speed))
end

##### The stock stencils against the global pairing

# each skew pair as two one-way entries: G[target] += coefficient * z[vertex] * ũ[source]
function directed_pairs(m, pairs)
    ΔA = m.dual_length .* m.face_length
    entries = Tuple{Int, Int, Int, Float64}[]
    for (f, g, q, c) in pairs
        push!(entries, (f, g, q, +c / ΔA[f]))
        push!(entries, (g, f, q, -c / ΔA[g]))
    end
    return entries
end

# Which face, with which sign and metric, does each owned stencil of the energy-conserving flux read? Fill the
# halos with the global face numbers to find out, and return the difference from the global pairs.
function stencil_correction(grid, m, index, fields, wanted)
    ũ, ṽ = fields.ũ, fields.ṽ
    scatter_faces!(ũ, ṽ, collect(1.0:number_of_faces(m)), index)
    fill_halo_regions!((ũ, ṽ))

    N = m.N
    vertex_at = [Dict{Int, Int}() for p in 1:6]
    H = getregion(grid, 1).Hx
    for p in 1:6, (point, q) in index.vertex_points[p]
        vertex_at[p][point] = q
    end
    linear(i, j) = (j + H - 1) * (N + 2H) + i + H

    difference = Dict{NTuple{3, Int}, Float64}()
    add!(f, g, q, c) = (difference[(f, g, q)] = get(difference, (f, g, q), 0.0) + c)
    for (f, g, q, c) in wanted
        add!(f, g, q, c)
    end

    for (f, (p, i, j, d)) in enumerate(m.face_owner)
        g = getregion(grid, p)
        read, factor = d == 1 ? (getregion(ṽ, p), +1) : (getregion(ũ, p), -1)
        for a in 0:1, b in 0:1
            ii, jj, zi, zj = d == 1 ? (i - 1 + a, j + b, i, j + b) : (i + b, j - 1 + a, i + b, j)
            value = read[ii, jj, 1]
            value == 0 && continue
            metric = d == 1 ? Δxᶜᶠᶜ(ii, jj, 1, g) / Δxᶠᶜᶜ(i, j, 1, g) : Δyᶠᶜᶜ(ii, jj, 1, g) / Δyᶜᶠᶜ(i, j, 1, g)
            add!(f, round(Int, abs(value)), vertex_at[p][linear(zi, zj)], -factor * sign(value) * metric / 4)
        end
    end

    fix = [(f, g, q, c) for ((f, g, q), c) in difference if abs(c) > 1e-10]
    sort!(fix)
    fill!.(parent.((getregion(ũ, p).data for p in 1:6)), 0)
    fill!.(parent.((getregion(ṽ, p).data for p in 1:6)), 0)

    return fix, length(unique(first.(fix)))
end

##### gather and scatter between panel fields and global vectors

# the single level of a field, as a view of its parent array indexed linearly in the horizontal
function level(field)
    data = parent(field.data)
    k = (size(data, 3) - 1) ÷ 2 + 1
    return view(data, :, :, k)
end

function gather_faces!(vector, u, v, index)
    for p in 1:6
        U, V = level(getregion(u, p)), level(getregion(v, p))
        for (point, f) in index.u_faces[p]; vector[f] = U[point]; end
        for (point, f) in index.v_faces[p]; vector[f] = V[point]; end
    end
    return vector
end

gather_faces(u, v, operators) = gather_faces!(zeros(number_of_faces(operators.mesh)), u, v, operators.index)

function scatter_faces!(u, v, vector, index)
    for p in 1:6
        U, V = level(getregion(u, p)), level(getregion(v, p))
        for (point, f) in index.u_faces[p]; U[point] = vector[f]; end
        for (point, f) in index.v_faces[p]; V[point] = vector[f]; end
    end
    return nothing
end

function add_faces!(u, v, vector, index)
    for p in 1:6
        U, V = level(getregion(u, p)), level(getregion(v, p))
        for (point, f) in index.u_faces[p]; U[point] += vector[f]; end
        for (point, f) in index.v_faces[p]; V[point] += vector[f]; end
    end
    return nothing
end

function gather_cells(c, operators)
    vector = zeros(number_of_cells(operators.mesh))
    for p in 1:6
        C = level(getregion(c, p))
        for (point, n) in operators.index.cells[p]; vector[n] = C[point]; end
    end
    return vector
end

function scatter_cells!(c, vector, index)
    for p in 1:6
        C = level(getregion(c, p))
        for (point, n) in index.cells[p]; C[point] = vector[n]; end
    end
    return nothing
end

function gather_vertices(z, index)
    levels = [level(getregion(z, p)) for p in 1:6]
    return [levels[p][point] for (p, point) in index.vertex_source]
end

function scatter_vertices!(z, vector, index)
    for p in 1:6
        Z = level(getregion(z, p))
        for (point, q) in index.vertex_points[p]; Z[point] = vector[q]; end
    end
    return nothing
end

##### Initial conditions

"""
    set_covariant_velocity!(model, U)

Set `u`, `v` to the mean tangential components along the dual edges of the velocity `U(x)`, a
Cartesian 3-vector function of the unit position vector `x`. In the stock control
(`metric_correction = false`) they are the face-normal components at the faces.
"""
function set_covariant_velocity!(model, U)
    o = model.formulation.operators
    m = o.mesh
    stock = isnothing(o.kinetic_fit)
    v = [o.wet_face[f] * (stock ? dot₃(U(m.face_position[f]), m.face_normal[f]) : dual_edge_mean(m, o.dual, f, U))
         for f in 1:number_of_faces(m)]
    scatter_faces!(model.solution.u, model.solution.v, v, o.index)
    Oceananigans.TimeSteppers.update_state!(model)
    return nothing
end

"Set the depth from a function of the unit position vector."
function set_depth!(model, h)
    o = model.formulation.operators
    scatter_cells!(model.solution.h, h.(o.mesh.cell_position), o.index)
    Oceananigans.TimeSteppers.update_state!(model)
    return nothing
end

##### Model interface

const CovariantShallowWaterModel = ShallowWaterModel{<:Any, <:AbstractArchitecture, <:Any, <:Any, <:Any, <:Any, <:Any,
                                                     <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                                     <:CovariantFormulation}

ShallowWaterModels.shallow_water_velocities(::CovariantFormulation, solution) = (u = solution.u, v = solution.v, w = nothing)

upwinded(momentum) = momentum isa VectorInvariant && momentum.vorticity_scheme isa AbstractUpwindBiasedAdvectionScheme

Oceananigans.TimeSteppers.update_state!(model::CovariantShallowWaterModel) = update_covariant_state!(model, [])
Oceananigans.TimeSteppers.update_state!(model::CovariantShallowWaterModel, callbacks) = update_covariant_state!(model, callbacks)

function update_covariant_state!(model, callbacks)
    o = model.formulation.operators
    grid = model.grid
    ugrid = underlying(grid)
    arch = architecture(grid)
    u, v, h = model.solution.u, model.solution.v, model.solution.h
    (; ũ, ṽ, ζ, K, Φu, Φv, δtu, δtv, Ad) = o.fields

    # prognostic velocity: zero on walls
    V = gather_faces(u, v, o)
    V .*= o.wet_face
    scatter_faces!(u, v, V, o.index)
    fill_halo_regions!((u, v))
    fill_halo_regions!(h)

    # face-normal velocity: the wet-face block of H
    Ũ = o.wet_face .* (V .+ o.δH * V)
    scatter_faces!(ũ, ṽ, Ũ, o.index)
    fill_halo_regions!((ũ, ṽ))

    N = o.mesh.N
    vertex_parameters = KernelParameters(1:N+1, 1:N+1, 1:1)
    @apply_regionally launch!(arch, ugrid, vertex_parameters, _covariant_vorticity!, ζ, ugrid, u, v, Ad)
    scatter_vertices!(ζ, gather_vertices(ζ, o.index), o.index)

    @apply_regionally launch!(arch, ugrid, :xyz, _covariant_kinetic_energy!, K, ugrid, u, v)
    if !isempty(o.fitted_cells)
        k = gather_cells(K, o)
        for c in o.fitted_cells
            k[c] = fitted_kinetic_energy(o.kinetic_fit, c, V)
        end
        scatter_cells!(K, k, o.index)
    end
    fill_halo_regions!(K)

    momentum = getregion(model.advection.momentum, 1)
    if upwinded(momentum)
        # the added pairs' share of the transverse velocity
        δt = zeros(length(V))
        for (f, g, q, c) in o.pairs
            δt[f] += c * Ũ[g]
        end
        scatter_faces!(δtu, δtv, δt, o.index)
        scheme = momentum.vorticity_scheme
        u₀ = model.formulation.upwind_speed
        @apply_regionally launch!(arch, grid, :xyz, _upwind_deviations!, Φu, Φv, grid, scheme, ζ, ũ, ṽ, δtu, δtv, u₀)
    end

    foreach(callbacks) do callback
        isa(callback.callsite, Oceananigans.UpdateStateCallsite) && callback(model)
    end

    return nothing
end

@kernel function _covariant_vorticity!(ζ, grid, u, v, Ad)
    i, j, k = @index(Global, NTuple)
    @inbounds ζ[i, j, k] = Γᶠᶠᶜ(i, j, k, grid, u, v) / Ad[i, j, k]
end

@kernel function _covariant_kinetic_energy!(K, grid, u, v)
    i, j, k = @index(Global, NTuple)
    @inbounds K[i, j, k] = (u[i, j, k]^2 + u[i+1, j, k]^2 + v[i, j, k]^2 + v[i, j+1, k]^2) / 4
end

@kernel function _upwind_deviations!(Φu, Φv, grid, scheme, ζ, ũ, ṽ, δtu, δtv, u₀)
    i, j, k = @index(Global, NTuple)
    FT = eltype(grid)
    sixth_order = Centered(FT; order = 6)

    @inbounds begin
        # u faces: the transverse velocity is along y
        t = ℑxᶠᵃᵃ(i, j, k, grid, ℑyᵃᶜᵃ, Δx_qᶜᶠᶜ, ṽ) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid) + δtu[i, j, k]
        D = biased_interpolate_yᶠᶜᶜ(i, j, k, grid, scheme, bias(t), ζ) -
            symmetric_interpolate_yᶠᶜᶜ(i, j, k, grid, sixth_order, ζ)
        Φu[i, j, k] = D * t^2 / (t^2 + ũ[i, j, k]^2 + eps(FT)) * t^2 / (t^2 + u₀^2)

        # v faces: along x, with the face's own orientation (-x) in the extra pairs
        t = ℑyᵃᶠᵃ(i, j, k, grid, ℑxᶜᵃᵃ, Δy_qᶠᶜᶜ, ũ) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid) - δtv[i, j, k]
        D = biased_interpolate_xᶜᶠᶜ(i, j, k, grid, scheme, bias(t), ζ) -
            symmetric_interpolate_xᶜᶠᶜ(i, j, k, grid, sixth_order, ζ)
        Φv[i, j, k] = D * t^2 / (t^2 + ṽ[i, j, k]^2 + eps(FT)) * t^2 / (t^2 + u₀^2)
    end
end

##### Tendencies

@inline ζf_ℑx_v(i, j, k, grid, ζ, f, v) = @inbounds (ζ[i, j, k] + f[i, j, k]) * ℑxᶠᵃᵃ(i, j, k, grid, Δx_qᶜᶠᶜ, v)
@inline ζf_ℑy_u(i, j, k, grid, ζ, f, u) = @inbounds (ζ[i, j, k] + f[i, j, k]) * ℑyᵃᶠᵃ(i, j, k, grid, Δy_qᶠᶜᶜ, u)
@inline bernoulli(i, j, k, grid, K, h, hB, g) = @inbounds K[i, j, k] + g * (h[i, j, k] + hB[i, j, k])

@kernel function _covariant_u_tendency!(Gu, grid, ζ, f, ṽ, K, h, hB, g)
    i, j, k = @index(Global, NTuple)

    vorticity_flux = ℑyᵃᶜᵃ(i, j, k, grid, ζf_ℑx_v, ζ, f, ṽ)
    gradient = δxᶠᵃᵃ(i, j, k, grid, bernoulli, K, h, hB, g)

    @inbounds Gu[i, j, k] = (vorticity_flux - gradient) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
end

@kernel function _covariant_v_tendency!(Gv, grid, ζ, f, ũ, K, h, hB, g)
    i, j, k = @index(Global, NTuple)

    vorticity_flux = ℑxᶜᵃᵃ(i, j, k, grid, ζf_ℑy_u, ζ, f, ũ)
    gradient = δyᵃᶠᵃ(i, j, k, grid, bernoulli, K, h, hB, g)

    @inbounds Gv[i, j, k] = (- vorticity_flux - gradient) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
end

@kernel function _covariant_h_tendency!(Gh, grid, advection, ũ, ṽ, h)
    i, j, k = @index(Global, NTuple)
    @inbounds Gh[i, j, k] = - div_Uc(i, j, k, grid, advection, (ũ, ṽ), h, VectorInvariantFormulation())
end

function Oceananigans.TimeSteppers.compute_tendencies!(model::CovariantShallowWaterModel, callbacks)
    o = model.formulation.operators
    grid = model.grid
    arch = architecture(grid)
    G = model.timestepper.Gⁿ
    Gu, Gv, Gh = G[1], G[2], G[3]
    h = model.solution.h
    hB = model.bathymetry
    g = model.gravitational_acceleration
    (; ũ, ṽ, ζ, K, Φu, Φv, f) = o.fields

    @apply_regionally launch!(arch, grid, :xyz, _covariant_u_tendency!, Gu, grid, ζ, f, ṽ, K, h, hB, g)
    @apply_regionally launch!(arch, grid, :xyz, _covariant_v_tendency!, Gv, grid, ζ, f, ũ, K, h, hB, g)
    mass_advection = model.advection.mass
    @apply_regionally launch!(arch, grid, :xyz, _covariant_h_tendency!, Gh, grid, mass_advection, ũ, ṽ, h)

    # the added skew pairs, and the upwind deviations on the whole pairing
    G_global = gather_faces(Gu, Gv, o)
    Ũ = gather_faces(ũ, ṽ, o)
    z = gather_vertices(ζ, o.index) .+ gather_vertices(f, o.index)
    for (a, b, q, c) in o.pairs
        G_global[a] += c * z[q] * Ũ[b]
    end
    if upwinded(getregion(model.advection.momentum, 1))
        Φ = gather_faces(Φu, Φv, o)
        for (a, b, q, c) in o.upwind_pairs
            G_global[a] += c * (Φ[a] + Φ[b]) * Ũ[b]
        end
    end
    G_global .*= o.wet_face
    scatter_faces!(Gu, Gv, G_global, o.index)

    foreach(callbacks) do callback
        isa(callback.callsite, Oceananigans.TendencyCallsite) && callback(model)
    end

    return nothing
end

function Oceananigans.TimeSteppers.rk3_substep!(model::CovariantShallowWaterModel, Δt, γⁿ, ζⁿ, callbacks)
    Oceananigans.TimeSteppers.compute_tendencies!(model, callbacks)
    grid = model.grid
    arch = architecture(grid)
    for n in 1:3
        U, Gⁿ, G⁻ = model.solution[n], model.timestepper.Gⁿ[n], model.timestepper.G⁻[n]
        if isnothing(ζⁿ)
            @apply_regionally launch!(arch, grid, :xyz, _rk3_substep_field!, U, Δt, γⁿ, nothing, Gⁿ, G⁻)
        else
            @apply_regionally launch!(arch, grid, :xyz, _rk3_substep_field!, U, Δt, γⁿ, ζⁿ, Gⁿ, G⁻)
        end
    end
    return nothing
end

function Oceananigans.TimeSteppers.cache_previous_tendencies!(model::CovariantShallowWaterModel)
    for (G⁻, Gⁿ) in zip(model.timestepper.G⁻, model.timestepper.Gⁿ)
        for p in 1:6
            parent(getregion(G⁻, p).data) .= parent(getregion(Gⁿ, p).data)
        end
    end
    return nothing
end
