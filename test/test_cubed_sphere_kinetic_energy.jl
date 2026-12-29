using Test
using Oceananigans.MultiRegion: LinearExactKineticEnergy, ControlVolumeAverage, DualArcMean, compute_kinetic_energy!,
                                CubedSpherePairing, compute_face_vorticity!, vortex_force_uᶠᶜᶜ, vortex_force_vᶜᶠᶜ,
                                CubedSphereVectorInvariant, CubedSphereKineticMesh
using Random
using LinearAlgebra: norm
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Grids: halo_size
using Oceananigans.MultiRegion: CubedSphereKineticMesh, velocity_functional, cell_velocity_fit,
                                cell_slot_weights, reconstructed_velocity_component, control_volume_corners,
                                quadrilateral_integral, is_seam_face, tangent_frame, dot3, cross3, norm3, tangent
using Oceananigans.Utils: getregion

include("cubed_sphere_kinetic_energy_flow.jl")

cs_grid(FT, N; H=4) = ConformalCubedSphereGrid(CPU(), FT; panel_size = (N, N, 1), z = (-1, 0), radius = 1,
                                              horizontal_direction_halo = H)

face_data(mesh, meaning, U=manufactured_velocity) =
    [velocity_functional(meaning, mesh, f, U)[1] for f in eachindex(mesh.face_points)]

function set_velocities!(u, v, mesh, data)
    N = mesh.N
    for p in 1:6, j in 1:N, i in 1:N
        f = (p - 1) * 2N^2 + (j - 1) * N + i
        getregion(u, p)[i, j, 1] = data[f]
        getregion(v, p)[i, j, 1] = data[f + N^2]
    end
    fill_halo_regions!((u, v))
    return nothing
end

kinetic_energy_from_mesh(mesh, c, data, meaning) =
    (x = cell_velocity_fit(mesh, c, meaning); sum(abs2, x[2] * data[x[1]]) / 2)

function computed_kinetic_energy(grid, meaning, mesh)
    scheme = LinearExactKineticEnergy(grid; velocity_meaning = meaning)
    u, v, K = XFaceField(grid), YFaceField(grid), CenterField(grid)
    set_velocities!(u, v, mesh, face_data(mesh, meaning))
    compute_kinetic_energy!(K, scheme, u, v)
    return scheme, u, v, K
end

max_error(K, mesh) = maximum(abs(getregion(K, p)[i, j, 1] - exact_kinetic_energy(mesh.centers[(p-1)*mesh.N^2 + (j-1)*mesh.N + i]))
                             for p in 1:6, i in 1:mesh.N, j in 1:mesh.N)

@testset "Linear-exact kinetic energy on the conformal cubed sphere" begin
    N = 12
    grid = cs_grid(Float64, N)
    mesh = CubedSphereKineticMesh(grid)

    @testset "Momentum control volumes are two halves on panel seams" begin
        split_error = maximum(abs(velocity_functional(ControlVolumeAverage(), mesh, f, x -> (0.0, 0.0, 0.0))[2] / mesh.face_areas[f] - 1)
                              for f in eachindex(mesh.face_points))
        seams = filter(f -> is_seam_face(mesh, f), eachindex(mesh.face_points))
        unsplit_error = maximum(abs(quadrilateral_integral((x, n) -> 0.0, mesh.face_normals[f],
                                                           control_volume_corners(mesh, f)...)[2] / mesh.face_areas[f] - 1)
                                for f in seams)
        @info "control-volume area / stored area - 1" split_error unsplit_error length(seams)
        @test length(seams) == 12N
        @test split_error < 1e-8
        @test unsplit_error > 1e-2
    end

    for meaning in (ControlVolumeAverage(), DualArcMean())
        @testset "$meaning" begin
            scheme, u, v, K = computed_kinetic_energy(grid, meaning, mesh)
            data = face_data(mesh, meaning)

            @testset "Linear reproduction and stencil size" begin
                @test scheme.residual < 1e-10
                sizes = [length(cell_velocity_fit(mesh, c, meaning)[1]) for c in 1:6N^2]
                @test count(==(11), sizes) == 24
                @test count(==(12), sizes) == 6N^2 - 24
            end

            @testset "Kernel through the signed exchange equals the fit on global data" begin
                error = maximum(abs(getregion(K, p)[i, j, 1] - kinetic_energy_from_mesh(mesh, (p-1)*N^2 + (j-1)*N + i, data, meaning))
                                for p in 1:6, i in 1:N, j in 1:N)
                @info "kernel - global-mesh reference" meaning error
                @test error < 1e-12
            end

            @testset "Signed relabeling" begin
                signs = rand(MersenneTwister(7), (-1, 1), length(mesh.face_normals))
                normals = [signs[f] .* mesh.face_normals[f] for f in eachindex(signs)]
                cells = [signs[f] > 0 ? mesh.face_cells[f] : reverse(mesh.face_cells[f]) for f in eachindex(signs)]
                flipped = CubedSphereKineticMesh(mesh.N, mesh.vertices, mesh.centers, mesh.cell_panel, mesh.cell_faces,
                                                 mesh.face_points, normals, mesh.face_ends, cells, mesh.face_areas,
                                                 mesh.vertex_faces, mesh.u_ids, mesh.v_ids, mesh.c_ids, mesh.halo)
                flipped_data = face_data(flipped, meaning)
                @test flipped_data ≈ signs .* data
                transformed = maximum(abs(kinetic_energy_from_mesh(flipped, c, flipped_data, meaning) -
                                          kinetic_energy_from_mesh(mesh, c, data, meaning)) for c in 1:6N^2)
                unchanged_weights = maximum(abs(kinetic_energy_from_mesh(mesh, c, flipped_data, meaning) -
                                                kinetic_energy_from_mesh(mesh, c, data, meaning)) for c in 1:6N^2)
                @info "signed relabeling" meaning transformed unchanged_weights
                @test transformed < 1e-12
                @test unchanged_weights > 1e-2   # negative control: weights must follow the labels
            end

            @testset "Panel seams: receiver-ordered weights on exchanged velocities give the owner's K" begin
                largest, checked, skipped = 0.0, 0, 0
                for p in 1:6
                    uᵖ, vᵖ, Kᵖ = getregion(u, p), getregion(v, p), getregion(K, p)
                    halo_cells = vcat([(0, j) for j in 1:N], [(N+1, j) for j in 1:N],
                                      [(i, 0) for i in 1:N], [(i, N+1) for i in 1:N])
                    for (i, j) in halo_cells
                        weights = cell_slot_weights(mesh, p, i, j, meaning)
                        if isnothing(weights)
                            skipped += 1
                            continue
                        end
                        Wu, Wv, _ = weights
                        U = map(1:2) do d
                            sum(Wu[s, d] * uᵖ[i + Δ[1], j + Δ[2], 1] for (s, Δ) in enumerate(Oceananigans.MultiRegion.u_slot_offsets)) +
                            sum(Wv[s, d] * vᵖ[i + Δ[1], j + Δ[2], 1] for (s, Δ) in enumerate(Oceananigans.MultiRegion.v_slot_offsets))
                        end
                        largest = max(largest, abs(sum(abs2, U) / 2 - Kᵖ[i, j, 1]))
                        checked += 1
                    end
                end
                @info "seam equality" meaning largest checked skipped
                @test largest < 1e-12
                @test checked ≥ 24 * (N - 2)
            end

            @testset "Convergence" begin
                errors = map((12, 24, 48)) do M
                    g = cs_grid(Float64, M)
                    m = CubedSphereKineticMesh(g)
                    max_error(computed_kinetic_energy(g, meaning, m)[4], m)
                end
                orders = (log2(errors[1] / errors[2]), log2(errors[2] / errors[3]))
                @info "max |K - exact|, C12 C24 C48" meaning errors orders
                @test all(o -> o > 1.6, orders)
            end

            @testset "Float32" begin
                g = cs_grid(Float32, N)
                m = CubedSphereKineticMesh(g)
                _, _, _, K32 = computed_kinetic_energy(g, meaning, m)
                @test eltype(K32) == Float32
                difference = maximum(abs(getregion(K32, p)[i, j, 1] - getregion(K, p)[i, j, 1]) for p in 1:6, i in 1:N, j in 1:N)
                @info "Float32 - Float64" meaning difference
                @test difference < 1e-3
            end
        end
    end
end
