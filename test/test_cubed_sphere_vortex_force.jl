using Test
using Oceananigans.MultiRegion: LinearExactKineticEnergy, ControlVolumeAverage, DualArcMean, compute_kinetic_energy!,
                                CubedSpherePairing, compute_face_vorticity!, vortex_force_uᶠᶜᶜ, vortex_force_vᶜᶠᶜ,
                                CubedSphereVectorInvariant, CubedSphereKineticMesh,
                                CellPairing, FluxPointPairing, KitePairing, FaceMeanSquare, LinearExactFit,
                                CubedSphereVortexOperator, CubedSphereKineticEnergy
using Random
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: CubedSphereKineticMesh, velocity_functional, cell_pairing, face_slot_weights,
                                u_face_u_slots, u_face_v_slots, v_face_u_slots, v_face_v_slots
using Oceananigans.Operators: Δxᶠᶜᶜ, Δyᶜᶠᶜ, Δyᶠᶜᶜ, Δxᶜᶠᶜ, ℑxᶠᵃᵃ, ℑyᵃᶠᵃ
using Oceananigans.Utils: getregion

include("cubed_sphere_kinetic_energy_flow.jl")
const vorticity_of_flow(r) = 2dot3(Ω⃗, r) - 2.4 * (dot3(d⃗, r)^2 - 1/3)

test_grid(FT, N; arch = CPU(), H = 6) =
    ConformalCubedSphereGrid(arch, FT; panel_size = (N, N, 1), z = (-1, 0), radius = 1, horizontal_direction_halo = H)

function set_faces!(u, v, data, N)
    for p in 1:6
        offset = (p - 1) * 2N^2
        arch = Oceananigans.Architectures.architecture(u.grid)
        U = reshape(data[offset+1:offset+N^2], N, N)
        V = reshape(data[offset+N^2+1:offset+2N^2], N, N)
        interior(getregion(u, p), :, :, 1) .= Oceananigans.Architectures.on_architecture(arch, eltype(u).(U))
        interior(getregion(v, p), :, :, 1) .= Oceananigans.Architectures.on_architecture(arch, eltype(v).(V))
    end
    fill_halo_regions!((u, v))
    return nothing
end

host(a) = Array(parent(a))

# Vortex force at owned faces, in the global face order (CPU)
function vortex_force_values(grid, pairing, Φᵘ, Φᵛ, args...)
    N = size(getregion(grid, 1), 1)
    F = zeros(12N^2)
    Φ = zeros(12N^2)
    ℓ = zeros(12N^2)
    for p in 1:6
        g = getregion(grid, p)
        P = getregion(pairing, p)
        a = map(x -> getregion(x, p), args)
        offset = (p - 1) * 2N^2
        for j in 1:N, i in 1:N
            f = offset + (j - 1) * N + i
            F[f] = vortex_force_uᶠᶜᶜ(i, j, 1, g, P, Φᵘ, Φᵛ, a...)
            Φ[f] = Φᵘ(i, j, 1, g, a...)
            ℓ[f] = Δxᶠᶜᶜ(i, j, 1, g)
            F[f+N^2] = vortex_force_vᶜᶠᶜ(i, j, 1, g, P, Φᵘ, Φᵛ, a...)
            Φ[f+N^2] = Φᵛ(i, j, 1, g, a...)
            ℓ[f+N^2] = Δyᶜᶠᶜ(i, j, 1, g)
        end
    end
    return F, Φ, ℓ
end

Φᵘ(i, j, k, grid, u, v) = @inbounds Δyᶠᶜᶜ(i, j, k, grid) * u[i, j, k]
Φᵛ(i, j, k, grid, u, v) = @inbounds Δxᶜᶠᶜ(i, j, k, grid) * v[i, j, k]
# mass transports, as a compressible model would pass them
Mᵘ(i, j, k, grid, u, v, ρ) = ℑxᶠᵃᵃ(i, j, k, grid, ρ) * Δyᶠᶜᶜ(i, j, k, grid) * @inbounds u[i, j, k]
Mᵛ(i, j, k, grid, u, v, ρ) = ℑyᵃᶠᵃ(i, j, k, grid, ρ) * Δxᶜᶠᶜ(i, j, k, grid) * @inbounds v[i, j, k]

relative_work(F, Φ) = abs(sum(Φ .* F)) / sum(abs, Φ .* F)

@testset "Antisymmetric vortex force on the conformal cubed sphere" begin
    N = 12
    grid = test_grid(Float64, N)
    mesh = CubedSphereKineticMesh(grid)
    rng = MersenneTwister(3)

    u, v = XFaceField(grid), YFaceField(grid)
    set_faces!(u, v, randn(rng, 12N^2), N)

    ρ = CenterField(grid)
    q = Field{Face, Face, Center}(grid)
    for p in 1:6
        interior(getregion(ρ, p)) .= 1 .+ 0.3 .* rand(rng, N, N, 1)
        r = getregion(q, p)
        interior(r) .= randn(rng, size(interior(r))...)
    end
    fill_halo_regions!(ρ)
    fill_halo_regions!(q)

    schemes = (nothing, WENO(order = 5), WENO(order = 9))

    @testset "No work: $(isnothing(scheme) ? "centred" : summary(scheme))" for scheme in schemes
        pairing = CubedSpherePairing(grid; scheme, mesh)
        compute_face_vorticity!(pairing, u, v)
        F, Φ, _ = vortex_force_values(grid, pairing, Φᵘ, Φᵛ, u, v)
        work = relative_work(F, Φ)
        @info "relative work, vorticity" scheme work
        @test work < 1e-12

        compute_face_vorticity!(pairing, u, v, ρ; q, Φᵘ = Mᵘ, Φᵛ = Mᵛ)
        F, Φ, _ = vortex_force_values(grid, pairing, Mᵘ, Mᵛ, u, v, ρ)
        work = relative_work(F, Φ)
        @info "relative work, given q and mass transports" scheme work
        @test work < 1e-12
    end

    @testset "Panel seams: the two panels of a face give the same force" for scheme in schemes
        pairing = CubedSpherePairing(grid; scheme, mesh)
        compute_face_vorticity!(pairing, u, v)
        F, _, _ = vortex_force_values(grid, pairing, Φᵘ, Φᵛ, u, v)
        largest = 0.0
        for p in 1:6
            g, P, uᵖ, vᵖ = getregion(grid, p), getregion(pairing, p), getregion(u, p), getregion(v, p)
            # the east and north seam faces are halo faces here and owned faces of the neighbour
            for n in 1:N, (d, i, j) in ((1, N+1, n), (2, n, N+1))
                W = face_slot_weights(mesh, p, d, i, j)
                qᵈ, qᵒ = d == 1 ? (P.qᵘ, P.qᵛ) : (P.qᵛ, P.qᵘ)
                own, other = d == 1 ? (u_face_u_slots, u_face_v_slots) : (v_face_v_slots, v_face_u_slots)
                Φown, Φother = d == 1 ? (Φᵘ, Φᵛ) : (Φᵛ, Φᵘ)
                value = 0.0
                for (s, (Δi, Δj)) in enumerate(own)
                    value += W[s] * (qᵈ[i, j, 1] + qᵈ[i+Δi, j+Δj, 1]) / 2 * Φown(i+Δi, j+Δj, 1, g, uᵖ, vᵖ)
                end
                for (s, (Δi, Δj)) in enumerate(other)
                    value += W[s+2] * (qᵈ[i, j, 1] + qᵒ[i+Δi, j+Δj, 1]) / 2 * Φother(i+Δi, j+Δj, 1, g, uᵖ, vᵖ)
                end
                Hx, Hy = mesh.halo
                id = (d == 1 ? mesh.u_ids : mesh.v_ids)[p][i+Hx, j+Hy]
                largest = max(largest, abs(value - sign(id) * F[abs(id)]))
            end
        end
        relative = largest / maximum(abs, F)
        @info "seam faces, both panels" scheme relative
        @test relative < 1e-12
    end

    @testset "Signed relabeling" begin
        signs = rand(rng, (-1, 1), 12N^2)
        cells = [signs[f] > 0 ? mesh.face_cells[f] : reverse(mesh.face_cells[f]) for f in 1:12N^2]
        flipped = CubedSphereKineticMesh(mesh.N, mesh.vertices, mesh.centers, mesh.cell_panel, mesh.cell_faces,
                                         mesh.face_points, [signs[f] .* mesh.face_normals[f] for f in 1:12N^2], mesh.face_ends, cells,
                                         mesh.face_areas, mesh.vertex_faces, mesh.u_ids, mesh.v_ids, mesh.c_ids, mesh.halo)
        largest = 0.0
        for c in 1:6N^2
            W, W′ = cell_pairing(mesh, c), cell_pairing(flipped, c)
            for f in mesh.cell_faces[c], g in mesh.cell_faces[c]
                largest = max(largest, abs(W′(f, g) - signs[f] * signs[g] * W(f, g)), abs(W(f, g) + W(g, f)))
            end
        end
        @test largest < 1e-13
    end

    # On the conformal grid the stored circulation path and the face normal differ near the cube vertices, so with
    # dual-arc means the vorticity does not converge there. Convergence is asserted away from them.
    @testset "Against the exact vortex force, dual-arc means: $(isnothing(scheme) ? "centred" : summary(scheme))" for scheme in schemes
        errors = map((12, 24, 48)) do M
            g = test_grid(Float64, M)
            m = CubedSphereKineticMesh(g)
            U, V = XFaceField(g), YFaceField(g)
            set_faces!(U, V, [velocity_functional(DualArcMean(), m, f, manufactured_velocity)[1] for f in 1:12M^2], M)
            pairing = CubedSpherePairing(g; scheme, mesh = m)
            compute_face_vorticity!(pairing, U, V)
            F, _, ℓ = vortex_force_values(g, pairing, Φᵘ, Φᵛ, U, V)
            force(x) = .- vorticity_of_flow(x) .* cross3(x, manufactured_velocity(x))
            exact = [velocity_functional(DualArcMean(), m, f, force)[1] for f in 1:12M^2]
            error = F ./ ℓ .- exact
            cube_vertices = m.vertices[length.(m.vertex_faces) .== 3]
            far = [all(c -> acos(clamp(dot3(x, c), -1, 1)) > 0.4, cube_vertices) for x in m.face_points]
            (all = maximum(abs, error), far = maximum(abs, error[far]), rms = sqrt(sum(abs2, error) / length(error)))
        end
        @info "vortex force error, C12 C24 C48" scheme errors
        @test errors[3].far < 0.05                # the sign and scale are right
        @test errors[3].far < errors[2].far < errors[1].far
    end

    # The weights are data: each provider goes through the same kernels
    @testset "Provider $(nameof(typeof(weights)))" for weights in (CellPairing(), FluxPointPairing(), KitePairing())
        largest = 0.0
        for c in 1:6N^2
            W = cell_pairing(weights, mesh, c)
            for f in mesh.cell_faces[c], g in mesh.cell_faces[c]
                f == g || (largest = max(largest, abs(W(f, g) + W(g, f))))
            end
        end
        @test largest < 1e-13

        operator = CubedSphereVortexOperator(grid; mesh, weights, scheme = WENO(order = 9))
        compute_face_vorticity!(operator, u, v)
        F, Φ, _ = vortex_force_values(grid, operator, Φᵘ, Φᵛ, u, v)
        work = relative_work(F, Φ)
        @test work < 1e-12

        errors = map((12, 24, 48)) do M
            g = test_grid(Float64, M)
            m = CubedSphereKineticMesh(g)
            U, V = XFaceField(g), YFaceField(g)
            set_faces!(U, V, [velocity_functional(DualArcMean(), m, f, manufactured_velocity)[1] for f in 1:12M^2], M)
            operator = CubedSphereVortexOperator(g; weights, mesh = m)
            compute_face_vorticity!(operator, U, V)
            F, _, ℓ = vortex_force_values(g, operator, Φᵘ, Φᵛ, U, V)
            force(x) = .- vorticity_of_flow(x) .* cross3(x, manufactured_velocity(x))
            error = F ./ ℓ .- [velocity_functional(DualArcMean(), m, f, force)[1] for f in 1:12M^2]
            (all = maximum(abs, error), rms = sqrt(sum(abs2, error) / length(error)))
        end
        @info "provider error, centred, C12 C24 C48" weights work errors
    end
end
