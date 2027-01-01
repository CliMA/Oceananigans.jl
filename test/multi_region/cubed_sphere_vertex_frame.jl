using Test, Random, LinearAlgebra
using KernelAbstractions: @kernel, @index
using Oceananigans
using Oceananigans.Advection: KineticEnergyUpwinding, materialize_advection, update_momentum_advection!, U_dot_∇u, U_dot_∇v
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: RungeKutta3Scheme, advance_barotropic_state!, initialize_free_surface_state!,
                                                                                  iterate_split_explicit!
using Oceananigans.MultiRegion: CubedSphereVertexFrames, StarVolumeFluxes, StarVolumeFlux, LinearFlowCorrection, VertexFrames, set_line_mean_velocity!,
                                 compute_face_normal_velocities!, volume_flux_operator
using Oceananigans.MultiRegion.BarotropicSolvers: center_location, vector_locations
using Oceananigans.MultiRegion.PanelExchanges: exchange!, panel_exchange
using Oceananigans.MultiRegion.StarVolumeFluxes: apply_star!, cartesian
using Oceananigans.Operators: ℑxyᶠᶜᵃ, ℑxyᶜᶠᵃ, Δx_qᶜᶠᶜ, Δy_qᶠᶜᶜ, Δxᶠᶜᶜ, Δyᶜᶠᶜ, Δxᶜᶠᶜ, Δyᶠᶜᶜ, Azᶜᶜᶜ, ζ₃ᶠᶠᶜ, δxᶠᶜᶜ, δyᶜᶠᶜ
using Oceananigans.Utils: @apply_regionally, getregion, launch!

const Ω = (0.37, -0.81, 0.45) ./ norm((0.37, -0.81, 0.45))
rotation(r) = (Ω[2] * r[3] - Ω[3] * r[2], Ω[3] * r[1] - Ω[1] * r[3], Ω[1] * r[2] - Ω[2] * r[1])

@kernel function _momentum_advection!(Gu, Gv, grid, scheme, U)
    i, j, k = @index(Global, NTuple)
    @inbounds Gu[i, j, k] = - U_dot_∇u(i, j, k, grid, scheme, U)
    @inbounds Gv[i, j, k] = - U_dot_∇v(i, j, k, grid, scheme, U)
end

frames(FT = Float64; kw...) = WENOVectorInvariant(FT; vorticity_order = 5, upwinding = KineticEnergyUpwinding(), reconstruction_geometry = VertexFrames(; kw...))

# Compute the fields that the tendencies read
function update!(scheme, velocities)
    ũ, ṽ = XFaceField(velocities.u.grid), YFaceField(velocities.u.grid)
    compute_face_normal_velocities!(ũ, ṽ, velocities.u, velocities.v)
    update_momentum_advection!(scheme, velocities, (u = ũ, v = ṽ))
    return nothing
end

function tendencies(grid, scheme, velocities)
    update!(scheme, velocities)
    Gu, Gv = XFaceField(grid), YFaceField(grid)
    for r in 1:6
        launch!(CPU(), getregion(grid, r), :xyz, _momentum_advection!, getregion(Gu, r), getregion(Gv, r),
                getregion(grid, r), getregion(scheme, r), map(c -> getregion(c, r), velocities))
    end
    return Gu, Gv
end

test_grid(N; Nz = 1, H = 5, flux_radius = Inf, correction = nothing) = ConformalCubedSphereGrid(CPU(), Float64; panel_size = (N, N, Nz), z = (-1, 0), radius = 1,
                                                       horizontal_direction_halo = H, volume_flux_operator = StarVolumeFlux(; radius = flux_radius, correction))

# A wide region, because the test grids are small
const wide_correction = LinearFlowCorrection(inner = 1/12, outer = 5/12)

velocity_fields(grid) = (u = XFaceField(grid), v = YFaceField(grid), w = ZFaceField(grid))
largest(field) = maximum(maximum(abs, interior(getregion(field, r))) for r in 1:6)

# The number of edges between each face, or cell, and the nearest corner of its panel
steps(i, last) = min(i - 1, last - i)
u_distance(i, j, N) = steps(i, N + 1) + min(steps(j, N + 1), steps(j + 1, N + 1))
v_distance(i, j, N) = u_distance(j, i, N)
cell_distance(i, j, N) = min(steps(i, N + 1), steps(i + 1, N + 1)) + min(steps(j, N + 1), steps(j + 1, N + 1))

# The transport across the center line of a u (d = 1) or v (d = 2) face, from the normal velocities
const transport_points = (CubedSphereVertexFrames.u_transport_points, CubedSphereVertexFrames.v_transport_points)
transport_at(scheme, (ũ, ṽ), r, i, j, d) = sum(scheme.reconstruction_geometry.transport_weights[r][d][n, i, j] * (getregion(ũ, r), getregion(ṽ, r))[c][i + a, j + b, 1]
                                               for (n, (a, b, c)) in enumerate(transport_points[d]))

@testset "StarVolumeFlux and VertexFrames" begin
    @testset "Construction" begin
        @test_throws ArgumentError VertexFrames(radius = 3)
        @test_throws ArgumentError LinearFlowCorrection(outer = 1/2)
        @test_throws ArgumentError StarVolumeFlux(radius = 5, correction = LinearFlowCorrection())
        @test_throws ArgumentError test_grid(12; correction = wide_correction)
        without_star = ConformalCubedSphereGrid(CPU(), Float64; panel_size = (16, 16, 1), z = (-1, 0), horizontal_direction_halo = 5)
        @test isnothing(volume_flux_operator(without_star))
        @test_throws ArgumentError materialize_advection(frames(), without_star)
        geometry = VertexFrames()

        # The default radius grows with the panels, and a number is kept
        @test (LinearFlowCorrection().inner, LinearFlowCorrection().outer) == (1/30, 1/6)
        grids = Dict(N => test_grid(N) for N in (24, 264))
        for (N, options, radius, fade_radius) in ((24, (;), 20, 20), (264, (;), 22, 22), (264, (; fade_radius = 30), 22, 30), (24, (; radius = 6), 6, 6))
            materialized = materialize_advection(frames(; options...), grids[N]).reconstruction_geometry
            @test (materialized.radius, materialized.fade_radius) == (radius, fade_radius)
        end
        @test_throws ArgumentError materialize_advection(frames(fade_radius = 12), grids[24])
        @test_throws ArgumentError VertexFrames(radius = 8, fade_radius = 7)
        @test_throws ArgumentError materialize_advection(WENOVectorInvariant(vorticity_order = 5, reconstruction_geometry = geometry), test_grid(16))
        @test_throws ArgumentError materialize_advection(WENOVectorInvariant(upwinding = KineticEnergyUpwinding(), reconstruction_geometry = geometry), test_grid(16))
        wider_halo = Oceananigans.Grids.with_halo((6, 6, 3), test_grid(16))
        @test volume_flux_operator(wider_halo) isa StarVolumeFlux
        @test occursin("StarVolumeFlux", sprint(show, wider_halo))
        @test occursin("VertexFrames", sprint(show, frames()))
        @test_throws ArgumentError materialize_advection(frames(), RectilinearGrid(size = (4, 4, 4), extent = (1, 1, 1)))
        @test_throws ArgumentError materialize_advection(frames(), test_grid(16; H = 3))
        immersed = ImmersedBoundaryGrid(test_grid(16), GridFittedBottom((λ, φ) -> -0.5))
        @test materialize_advection(frames(), immersed).reconstruction_geometry isa VertexFrames
    end

    N, radius = 32, 6
    grid = test_grid(N)
    scheme = materialize_advection(frames(; radius), grid)
    patch = scheme.reconstruction_geometry.patch

    @testset "Rigid rotation is exact near the vertices" begin
        U = velocity_fields(grid)
        set_line_mean_velocity!(U, rotation)
        Gu, Gv = tendencies(grid, scheme, U)

        # fluxes through closed cells cancel
        ũ, ṽ = XFaceField(grid), YFaceField(grid)
        compute_face_normal_velocities!(ũ, ṽ, U.u, U.v)
        uncorrected, corrected = 0.0, 0.0
        for r in 1:6, j in 1:N, i in 1:N
            cell_distance(i, j, N) < radius || continue
            g = getregion(grid, r)
            divergence(u, v) = abs(Δyᶠᶜᶜ(i+1, j, 1, g) * u[i+1, j, 1] - Δyᶠᶜᶜ(i, j, 1, g) * u[i, j, 1] +
                                   Δxᶜᶠᶜ(i, j+1, 1, g) * v[i, j+1, 1] - Δxᶜᶠᶜ(i, j, 1, g) * v[i, j, 1]) / Azᶜᶜᶜ(i, j, 1, g)
            corrected = max(corrected, divergence(getregion(ũ, r), getregion(ṽ, r)))
            uncorrected = max(uncorrected, divergence(getregion(U.u, r), getregion(U.v, r)))
        end
        @info "Divergence of a rotation near the vertices, over its angular velocity" corrected uncorrected
        @test corrected < uncorrected / 10

        # (transport) × (fitted vorticity) balances the gradient of |Ω × r|² - |Ω|² / 2, here ½ |U|² plus p = ½ |U|²
        linear_vorticity = [sum(patch.vorticity_correction.weights[l, e] * patch.vorticity[patch.vorticity_correction.columns[l, e], 1]
                                for l in axes(patch.vorticity_correction.weights, 1)) +
                            sum(patch.vorticity_samples.weights[l, 6 * (e - 1) + n] * patch.vorticity[patch.vorticity_samples.columns[l, 6 * (e - 1) + n], 1]
                                for l in axes(patch.vorticity_samples.weights, 1), n in 3:4) / 2 for e in axes(patch.face_targets, 2)]
        error = 0.0
        for r in 1:6, (targets, d) in ((patch.u_targets[r], 1), (patch.v_targets[r], 2)), n in axes(targets, 2)
            i, j, e = targets[:, n]
            g = getregion(grid, r)
            B(i, j) = (x = cartesian(g.λᶜᶜᵃ[i, j], g.φᶜᶜᵃ[i, j]); sum(abs2, rotation(x)))
            exact = d == 1 ? (B(i, j) - B(i-1, j)) / Δxᶠᶜᶜ(i, j, 1, g) : (B(i, j) - B(i, j-1)) / Δyᶜᶠᶜ(i, j, 1, g)
            error = max(error, abs(transport_at(scheme, (ũ, ṽ), r, i, j, d) * linear_vorticity[e] - exact))
        end
        @info "Vorticity flux of a rotation with the linear face vorticity" error
        @test error < 1e-12
    end

    @testset "Fits reproduce quadratic data" begin
        # the vorticity samples of a constant are that constant, and so is the correction's sum zero
        @test maximum(abs, sum(patch.vorticity_samples.weights; dims = 1) .- 1) < 1e-10
        @test maximum(abs, sum(patch.vorticity_correction.weights; dims = 1)) < 5e-2
        @test maximum(sum(abs, patch.velocity_samples.weights; dims = 1)) < 2
        @test maximum(sum(abs, patch.vorticity_samples.weights; dims = 1)) < 2
    end

    @testset "Native values outside the radius" begin
        Random.seed!(3)
        U = velocity_fields(grid)
        @test_throws ArgumentError update_momentum_advection!(scheme, U)      # needs the normal velocities
        for r in 1:6, f in (U.u, U.v)
            interior(getregion(f, r)) .= randn.()
        end
        fill_halo_regions!((U.u, U.v))

        wider = materialize_advection(frames(; radius = 9), grid)
        update!(scheme, U)
        update!(wider, U)

        native_difference, fitted_difference = 0.0, 0.0
        for r in 1:6
            a, b = getregion(scheme, r).reconstruction_geometry, getregion(wider, r).reconstruction_geometry
            for (f, g, distance) in ((a.kinetic_energy, b.kinetic_energy, cell_distance),
                                     (a.vorticity_flux.u, b.vorticity_flux.u, u_distance),
                                     (a.vorticity_flux.v, b.vorticity_flux.v, v_distance)), j in 1:N, i in 1:N
                difference = abs(f[i, j, 1] - g[i, j, 1])
                if radius < distance(i, j, N) <= 9
                    fitted_difference = max(fitted_difference, difference)
                else
                    native_difference = max(native_difference, difference)
                end
            end
        end
        @test native_difference < 1e-10  # the volume fluxes near the vertices have separate roundoff
        @test fitted_difference > 0

        # K is the sum of two one-dimensional reconstructions
        i, j, g = N ÷ 2, N ÷ 2, getregion(U.u, 1)
        q = CubedSphereVertexFrames.upwind_reconstruction(g[i, j, 1] + g[i+1, j, 1] >= 0, (g[i+n, j, 1]^2 for n in -2:3)...)
        h = getregion(U.v, 1)
        p = CubedSphereVertexFrames.upwind_reconstruction(h[i, j, 1] + h[i, j+1, 1] >= 0, (h[i, j+n, 1]^2 for n in -2:3)...)
        @test getregion(scheme, 1).reconstruction_geometry.kinetic_energy[i, j, 1] ≈ (p + q) / 2
    end

    @testset "One value of K per cell creates no vorticity" begin
        U = velocity_fields(grid)
        set_line_mean_velocity!(U, r -> (sin(3r[2]), r[1] * r[3], cos(2r[1])))
        update!(scheme, U)
        G = (u = XFaceField(grid), v = YFaceField(grid))
        for r in 1:6, j in 1:N, i in 1:N
            g, K = getregion(grid, r), getregion(scheme, r).reconstruction_geometry.kinetic_energy
            getregion(G.u, r)[i, j, 1] = δxᶠᶜᶜ(i, j, 1, g, K) / Δxᶠᶜᶜ(i, j, 1, g)
            getregion(G.v, r)[i, j, 1] = δyᶜᶠᶜ(i, j, 1, g, K) / Δyᶜᶠᶜ(i, j, 1, g)
        end
        fill_halo_regions!((G.u, G.v))
        spacing = Δxᶠᶜᶜ(1, 1, 1, getregion(grid, 1))
        curl = maximum(abs(ζ₃ᶠᶠᶜ(i, j, 1, getregion(grid, r), getregion(G.u, r), getregion(G.v, r))) for r in 1:6, j in 1:N, i in 1:N)
        @test curl * spacing^2 < 1e-12
    end

    @testset "A cutoff of the flux operator creates divergence" begin
        U = velocity_fields(grid)
        set_line_mean_velocity!(U, rotation)
        ũ, ṽ = XFaceField(grid), YFaceField(grid)
        cutoff = test_grid(N; flux_radius = 6)
        Uᶜ = velocity_fields(cutoff)
        set_line_mean_velocity!(Uᶜ, rotation)
        aᶜ, bᶜ = XFaceField(cutoff), YFaceField(cutoff)
        compute_face_normal_velocities!(ũ, ṽ, U.u, U.v)

        # the divergence of a rotation, over its angular velocity, on every cell
        divergence(u, v) = maximum(abs(Δyᶠᶜᶜ(i+1, j, 1, g) * u[r][i+1, j, 1] - Δyᶠᶜᶜ(i, j, 1, g) * u[r][i, j, 1] +
                                       Δxᶜᶠᶜ(i, j+1, 1, g) * v[r][i, j+1, 1] - Δxᶜᶠᶜ(i, j, 1, g) * v[r][i, j, 1]) / Azᶜᶜᶜ(i, j, 1, g)
                                   for r in 1:6 for g in (getregion(grid, r),) for j in 1:N, i in 1:N)
        everywhere = divergence(ũ, ṽ)
        compute_face_normal_velocities!(aᶜ, bᶜ, Uᶜ.u, Uᶜ.v)
        @info "Divergence of a rotation on all cells" everywhere cutoff_at_6_edges = divergence(aᶜ, bᶜ) line_means = divergence(U.u, U.v)
        @test everywhere < 0.1
        @test divergence(aᶜ, bᶜ) > 2everywhere
    end

    @testset "Transport across center lines" begin
        U = velocity_fields(grid)
        set_line_mean_velocity!(U, rotation)
        ũ, ṽ = XFaceField(grid), YFaceField(grid)
        compute_face_normal_velocities!(ũ, ṽ, U.u, U.v)
        four_faces = materialize_advection(frames(; radius, transport_radius = 6), grid)
        # the transport of a rotation is a difference of its stream function, dot(Ω, r)
        function transport_error(s, keep)
            error = 0.0
            for r in 1:6, d in 1:2, j in 1:N, i in 1:N
                keep((u_distance, v_distance)[d](i, j, N)) || continue
                g, F = getregion(grid, r), transport_at(s, (ũ, ṽ), r, i, j, d)
                ψ(i, j) = dot(Ω, cartesian(g.λᶜᶜᵃ[i, j], g.φᶜᶜᵃ[i, j]))
                exact = d == 1 ? (ψ(i-1, j) - ψ(i, j)) / Δxᶠᶜᶜ(i, j, 1, g) : (ψ(i, j-1) - ψ(i, j)) / Δyᶜᶠᶜ(i, j, 1, g)
                error = max(error, abs(F - exact))
            end
            return error
        end
        everywhere, near, far = transport_error(scheme, d -> true), transport_error(four_faces, <=(6)), transport_error(four_faces, >(6))
        @info "Transport of a rotation" everywhere near far
        @test everywhere < 1e-12
        @test near < 1e-12
        @test far > 1e-5

        # On the mesh with the panels joined, for random velocities: the faces that the panels read in their halos are the right ones
        for corrected in (false, true)
            local grid = test_grid(16; correction = corrected ? wide_correction : nothing)
            local s = materialize_advection(frames(radius = 4), grid)
            m = StarVolumeFluxes.PatchMesh(grid, 17)
            g = StarVolumeFluxes.PatchGeometry(m)
            pieces = [StarVolumeFluxes.patch_flux_piece(g, q, true) for q in eachindex(m.vertices)]
            flux_rows = [StarVolumeFluxes.flux_row(g, pieces, f) for f in eachindex(m.face_points)]
            StarVolumeFluxes.correct_flux_rows!(flux_rows, m, volume_flux_operator(grid).correction)
            @test length(flux_rows) == 12 * 16^2
            Random.seed!(11)
            a, b = XFaceField(grid), YFaceField(grid)
            for r in 1:6, f in (a, b)
                interior(getregion(f, r)) .= randn.()
            end
            fill_halo_regions!((a, b))
            width((r, i, j, d)) = (q = getregion(grid, r); d == 1 ? Δyᶠᶜᶜ(i, j, 1, q) : Δxᶜᶠᶜ(i, j, 1, q))
            spacing((r, i, j, d)) = (q = getregion(grid, r); d == 1 ? Δxᶠᶜᶜ(i, j, 1, q) : Δyᶜᶠᶜ(i, j, 1, q))
            flux(f) = ((r, i, j, d) = m.face_owners[f]; getregion((a, b)[d], r)[i, j, 1] * width(m.face_owners[f]))
            largest_difference, reads, linear = 0.0, 0, 0.0
            for e in eachindex(m.face_points)
                row = CubedSphereVertexFrames.transport_row(g, flux_rows, e, true)
                r, i, j, d = m.face_owners[e]
                expected = sum(w * flux(f) for (f, w) in row) / spacing(m.face_owners[e])
                largest_difference = max(largest_difference, abs(transport_at(s, (a, b), r, i, j, d) - expected))
                reads = max(reads, length(row))
                flows = StarVolumeFluxes.LinearFlows(g, e, 1)
                through(f) = StarVolumeFluxes.combine(flux_rows[f], h -> StarVolumeFluxes.circulations(flows, g, h))
                linear = max(linear, maximum(abs, StarVolumeFluxes.combine(row, through) .- CubedSphereVertexFrames.transports(flows, g, e)) / flows.h)
            end
            @info "Transports on the panels and on the joined mesh" corrected largest_difference linear_flows = linear
            @test reads == 9
            @test largest_difference < 1e-11
            @test linear < 1e-12
        end
    end

    @testset "Transport of a divergent flow around the cube vertices" begin
        # Without relative vorticity and with f = 1, the curl of the vorticity flux is minus the divergence. The flow is the gradient of z + x y
        U = velocity_fields(grid)
        set_line_mean_velocity!(U, r -> (∇ = (r[2], r[1], 1.0); ∇ .- dot(∇, r) .* r))
        unit_f = materialize_advection(frames(; radius, planetary_vorticity = FPlane(f = 1)), grid)
        update!(unit_f, U)
        Q = unit_f.reconstruction_geometry.vorticity_flux
        fill_halo_regions!((Q.u, Q.v))
        error = 0.0
        for r in 1:6, i in (1, N + 1), j in (1, N + 1)
            g = getregion(grid, r)
            x, y, z = cartesian(g.λᶠᶠᵃ[i, j], g.φᶠᶠᵃ[i, j])
            error = max(error, abs(ζ₃ᶠᶠᶜ(i, j, 1, g, getregion(Q.u, r), getregion(Q.v, r)) - (2z + 6x * y)))
        end
        @info "Divergence of a smooth flow at the cube vertices, from the transports of the vorticity flux" error
        @test error < 0.05
    end

    @testset "Work of the vorticity flux with constant vorticity" begin
        # The kinetic energy is half the sum of (circulation along a center line) × (volume flux through its face), and the vorticity flux
        # changes it at the rate (volume flux) × (transport across the center line), summed over all faces. An antisymmetric operator does no work
        ũ, ṽ = XFaceField(grid), YFaceField(grid)

        function work(scheme, U)        # over the kinetic energy; `nothing` for the velocities and the four-point mean without a `StarVolumeFlux`
            fill_halo_regions!((U.u, U.v))
            compute_face_normal_velocities!(ũ, ṽ, U.u, U.v)
            isnothing(scheme) || update!(scheme, U)
            rate, energy = 0.0, 0.0
            for r in 1:6
                g, u, v = getregion(grid, r), getregion(U.u, r), getregion(U.v, r)
                fluxes = isnothing(scheme) ? (u, v) : (getregion(ũ, r), getregion(ṽ, r))
                F = zeros(N, N, 2)
                for j in 1:N, i in 1:N
                    if isnothing(scheme)
                        F[i, j, 1] = ℑxyᶠᶜᵃ(i, j, 1, g, Δx_qᶜᶠᶜ, v) / Δxᶠᶜᶜ(i, j, 1, g)
                        F[i, j, 2] = -ℑxyᶜᶠᵃ(i, j, 1, g, Δy_qᶠᶜᶜ, u) / Δyᶜᶠᶜ(i, j, 1, g)
                    else
                        for d in 1:2
                            F[i, j, d] = transport_at(scheme, (ũ, ṽ), r, i, j, d)
                        end
                    end
                end
                for j in 1:N, i in 1:N
                    a, b = Δxᶠᶜᶜ(i, j, 1, g) * Δyᶠᶜᶜ(i, j, 1, g), Δxᶜᶠᶜ(i, j, 1, g) * Δyᶜᶠᶜ(i, j, 1, g)
                    rate += a * fluxes[1][i, j, 1] * F[i, j, 1] + b * fluxes[2][i, j, 1] * F[i, j, 2]
                    energy += (a * fluxes[1][i, j, 1] * u[i, j, 1] + b * fluxes[2][i, j, 1] * v[i, j, 1]) / 2
                end
            end
            return rate / energy
        end

        # random velocities on all faces, or only within a few edges of the cube vertices, and a smooth flow
        function random_velocities(seed, width)
            Random.seed!(seed)
            U = velocity_fields(grid)
            for r in 1:6, j in 1:N, i in 1:N
                u_distance(i, j, N) <= width && (getregion(U.u, r)[i, j, 1] = randn())
                v_distance(i, j, N) <= width && (getregion(U.v, r)[i, j, 1] = randn())
            end
            return U
        end
        smooth = velocity_fields(grid)
        set_line_mean_velocity!(smooth, r -> (∇ = (r[2], r[1], 1.0); rotation(r) .* r[3] .+ ∇ .- dot(∇, r) .* r))

        four_faces = materialize_advection(frames(; radius, transport_radius = -1), grid)
        everywhere, near = [random_velocities(s, N) for s in 1:20], [random_velocities(s, 3) for s in 1:20]
        rates = map((no_star = nothing, four_faces, fitted = scheme)) do s
            (everywhere = maximum(abs(work(s, U)) for U in everywhere), near_vertices = maximum(abs(work(s, U)) for U in near), smooth = work(s, smooth))
        end
        @info "Largest work of the vorticity flux, over the kinetic energy and the vorticity" rates.no_star rates.four_faces rates.fitted
        @test maximum(abs, values(rates.four_faces)) < 1e-13
    end

    @testset "Planetary vorticity" begin
        U = velocity_fields(grid)
        set_line_mean_velocity!(U, r -> (-r[2], r[1], 0.0))
        rotating = materialize_advection(frames(; radius, planetary_vorticity = HydrostaticSphericalCoriolis(rotation_rate = 1)), grid)
        update!(scheme, U)
        update!(rotating, U)
        # with f = 2 sin(φ), the added flux is the gradient of cos²(φ)
        error = 0.0
        for r in 1:6, j in 1:N, i in 1:N
            g = getregion(grid, r)
            Q = getregion(rotating, r).reconstruction_geometry.vorticity_flux.u[i, j, 1] - getregion(scheme, r).reconstruction_geometry.vorticity_flux.u[i, j, 1]
            error = max(error, abs(Q - (cosd(g.φᶜᶜᵃ[i, j])^2 - cosd(g.φᶜᶜᵃ[i-1, j])^2) / Δxᶠᶜᶜ(i, j, 1, g)))
        end
        @info "Coriolis force on a rotation" error
        @test error < 1e-2
    end

    @testset "Single precision" begin
        single = ConformalCubedSphereGrid(CPU(), Float32; panel_size = (N, N, 1), z = (-1, 0), radius = 1, horizontal_direction_halo = 5, volume_flux_operator = StarVolumeFlux())
        U, U₃₂ = velocity_fields(grid), velocity_fields(single)
        set_line_mean_velocity!(U, rotation)
        set_line_mean_velocity!(U₃₂, rotation)
        scheme₃₂ = materialize_advection(frames(Float32; radius), single)
        update!(scheme, U)
        update!(scheme₃₂, U₃₂)
        difference = maximum(maximum(abs, interior(getregion(a, r)) .- interior(getregion(b, r))) for r in 1:6 for (a, b) in
                             ((scheme.reconstruction_geometry.kinetic_energy, scheme₃₂.reconstruction_geometry.kinetic_energy), (scheme.reconstruction_geometry.vorticity_flux.u, scheme₃₂.reconstruction_geometry.vorticity_flux.u)))
        @info "Single and double precision" difference
        @test difference < 1e-3
    end

    @testset "Steady rotation" begin
        # One layer of depth H with a linear free surface, and volume fluxes from the scheme's face-normal velocities
        U₀, gravity, H = 38.6 / 6.371e6, 9.81 / 6.371e6, 1000.0 / 6.371e6
        background(r) = U₀ .* rotation(r)
        U = velocity_fields(grid)
        set_line_mean_velocity!(U, background)
        c = sqrt(gravity * H)
        Δ = minimum(min(Δxᶠᶜᶜ(i, j, 1, getregion(grid, r)), Δyᶜᶠᶜ(i, j, 1, getregion(grid, r))) for r in 1:6, i in 1:N, j in 1:N)
        Δt = Δ / 2 / (c + U₀)
        η, Gη = CenterField(grid), CenterField(grid)
        for r in 1:6, j in 1:N, i in 1:N
            g = getregion(grid, r)
            x = cartesian(g.λᶜᶜᵃ[i, j], g.φᶜᶜᵃ[i, j])
            getregion(η, r)[i, j, 1] = - U₀^2 / 2 * dot(x, Ω)^2 / gravity
        end
        fill_halo_regions!(η)
        state = (U.u, U.v, η)
        initial = map(f -> [copy(interior(getregion(f, r))) for r in 1:6], state)
        ũ, ṽ = XFaceField(grid), YFaceField(grid)
        steps = ceil(Int, 86400 / Δt)

        for _ in 1:steps
            previous = map(f -> [copy(interior(getregion(f, r))) for r in 1:6], state)
            for α in (1/3, 1/2, 1)
                Gu, Gv = tendencies(grid, scheme, U)
                compute_face_normal_velocities!(ũ, ṽ, U.u, U.v)
                for r in 1:6
                    g, gη, a, b, p = getregion(grid, r), getregion(Gη, r), getregion(ũ, r), getregion(ṽ, r), getregion(η, r)
                    for j in 1:N, i in 1:N
                        gη[i, j, 1] = - H * (Δyᶠᶜᶜ(i+1, j, 1, g) * a[i+1, j, 1] - Δyᶠᶜᶜ(i, j, 1, g) * a[i, j, 1] +
                                             Δxᶜᶠᶜ(i, j+1, 1, g) * b[i, j+1, 1] - Δxᶜᶠᶜ(i, j, 1, g) * b[i, j, 1]) / Azᶜᶜᶜ(i, j, 1, g)
                        getregion(Gu, r)[i, j, 1] -= gravity * (p[i, j, 1] - p[i-1, j, 1]) / Δxᶠᶜᶜ(i, j, 1, g)
                        getregion(Gv, r)[i, j, 1] -= gravity * (p[i, j, 1] - p[i, j-1, 1]) / Δyᶜᶠᶜ(i, j, 1, g)
                    end
                end
                for (f, G, old) in zip(state, (Gu, Gv, Gη), previous), r in 1:6
                    interior(getregion(f, r)) .= old[r] .+ α * Δt .* interior(getregion(G, r))
                end
                fill_halo_regions!((U.u, U.v))
                fill_halo_regions!(η)
            end
        end

        change = map((f, old) -> maximum(maximum(abs, interior(getregion(f, r)) .- old[r]) for r in 1:6), state, initial)
        velocity_change, height_change = max(change[1], change[2]) / U₀, change[3] * 6.371e6
        @info "Rotation at 38.6 m/s after one day" steps velocity_change height_change
        @test velocity_change < 0.01
    end

    @testset "Fade from fitted to native values" begin
        @test_throws ArgumentError frames(radius = 6, fade_radius = 5)
        U = velocity_fields(grid)
        set_line_mean_velocity!(U, r -> (sin(3r[2]), r[1] * r[3], cos(2r[1])))
        wide, faded = [materialize_advection(frames(; radius = a, fade_radius = b), grid) for (a, b) in ((9, 9), (5, 9))]
        abrupt = materialize_advection(frames(; radius = 5, fade_radius = 6), grid)
        narrow = materialize_advection(frames(; radius = 5), grid)
        foreach(s -> update!(s, U), (wide, faded, abrupt, narrow))
        fields(s, r) = (q = getregion(s, r).reconstruction_geometry; (q.kinetic_energy, q.vorticity_flux.u, q.vorticity_flux.v))
        inside, outside, one_ring = 0.0, 0.0, 0.0
        for r in 1:6, (w, f, a, n, distance) in zip(map(s -> fields(s, r), (wide, faded, abrupt, narrow))..., (cell_distance, u_distance, v_distance)), j in 1:N, i in 1:N
            distance(i, j, N) <= 5 && (inside = max(inside, abs(w[i, j, 1] - f[i, j, 1])))
            distance(i, j, N) >= 9 && (outside = max(outside, abs(n[i, j, 1] - f[i, j, 1])))
            one_ring = max(one_ring, abs(a[i, j, 1] - n[i, j, 1]))
        end
        @test inside < 1e-12
        @test outside < 1e-12
        @test one_ring < 1e-12      # nothing lies between two successive rings
        @test maximum(abs, sum(faded.reconstruction_geometry.patch.vorticity_samples.weights; dims = 1) .- 1) < 1e-10

        # The samples along the grid lines of the joined mesh are the native values
        native = materialize_advection(frames(; radius = 4), grid)
        @test CubedSphereVertexFrames.fitted_fraction(7, 5, 9) == 0.5
        g = CubedSphereVertexFrames.PatchGeometry(CubedSphereVertexFrames.PatchMesh(grid, 16))
        update!(native, U)
        K = native.reconstruction_geometry.kinetic_energy
        mesh_error = 0.0
        face_velocity(f) = ((r, i, j, d) = g.mesh.face_owners[f]; getregion(d == 1 ? U.u : U.v, r)[i, j, 1])
        for (c, (r, i, j)) in enumerate(g.mesh.cell_owners)
            4 < cell_distance(i, j, N) <= 9 || continue
            s = [sum(w * face_velocity(f) for (f, w) in row) for row in CubedSphereVertexFrames.native_velocity_sample_rows(g, c)]
            Kᵖ = sum(CubedSphereVertexFrames.upwind_reconstruction(q[3] + q[4] >= 0, (q .^ 2)...) for q in (s[1:6], s[7:12])) / 2
            mesh_error = max(mesh_error, abs(Kᵖ - getregion(K, r)[i, j, 1]))
        end
        @test mesh_error < 1e-12
    end

    @testset "Volume fluxes in HydrostaticFreeSurfaceModel: $name, correction = $correction" for (name, free_surface) in
            (("explicit", ExplicitFreeSurface(gravitational_acceleration = 1)),
             ("split-explicit", SplitExplicitFreeSurface(substeps = 12, extend_halos = false, gravitational_acceleration = 1))),
        correction in (nothing, wide_correction)

        local N, grid, scheme, U
        N = 16
        grid = ConformalCubedSphereGrid(CPU(), Float64; panel_size = (N, N, 3), z = [-1, -0.5, -0.2, 0], radius = 1, horizontal_direction_halo = 5,
                                        volume_flux_operator = StarVolumeFlux(; correction))
        flow(r) = 0.1 .* (sin(3r[2]) + r[3], r[1] * r[3] - r[1], cos(2r[1]))
        area = [Azᶜᶜᶜ(i, j, 1, getregion(grid, r)) for i in 1:N, j in 1:N, r in 1:6]
        height(model) = cat((interior(getregion(model.free_surface.displacement, r), :, :, 1) for r in 1:6)...; dims = 3)
        top(w) = cat((interior(getregion(w, r), :, :, 4) for r in 1:6)...; dims = 3)

        for timestepper in (:SplitRungeKutta3, :QuasiAdamsBashforth2)
            scheme = frames(radius = 4, fade_radius = 6)
            model = HydrostaticFreeSurfaceModel(grid; momentum_advection = scheme, tracer_advection = WENO(), tracers = (:c, :d),
                                                buoyancy = nothing, free_surface, timestepper)
            set_line_mean_velocity!(model.velocities, flow)
            set!(model, c = 1, d = (λ, φ, z) -> sind(φ), η = (λ, φ, z) -> 0.01 * sind(φ)^2 * cosd(λ))
            volume = sum(area .* height(model))
            d₀ = copy(interior(getregion(model.tracers.d, 1)))
            Δt = 5e-3
            mismatch = 0.0
            for n in 1:20
                before = height(model)
                time_step!(model, Δt)
                rate = (height(model) .- before) ./ Δt
                timestepper == :QuasiAdamsBashforth2 && name == "explicit" && continue     # η combines two time levels
                mismatch = max(mismatch, maximum(abs, rate .- top(model.transport_velocities.w)) / maximum(abs, rate))
            end
            tracer_error = maximum(maximum(abs, interior(getregion(model.tracers.c, r)) .- 1) for r in 1:6)
            volume_error = abs(sum(area .* height(model)) - volume) / sum(area .* abs.(height(model)))
            @info "Volume" name timestepper tracer_error volume_error mismatch change = maximum(abs, height(model))
            @test all(isfinite, height(model))
            @test tracer_error < 1e-12
            @test maximum(abs, interior(getregion(model.tracers.d, 1)) .- d₀) > 1e-4      # the flow advects tracers
            @test volume_error < 1e-12
            @test mismatch < 1e-10

            # w of the momentum equation is the depth integral of the divergence of the normal velocity
            ũ, ṽ = XFaceField(grid), YFaceField(grid)
            compute_face_normal_velocities!(ũ, ṽ, model.velocities.u, model.velocities.v)
            Δz = (0.5, 0.3, 0.2)
            integral = [-sum(Δz[k] * (Δyᶠᶜᶜ(i+1, j, k, g) * a[i+1, j, k] - Δyᶠᶜᶜ(i, j, k, g) * a[i, j, k] +
                                      Δxᶜᶠᶜ(i, j+1, k, g) * b[i, j+1, k] - Δxᶜᶠᶜ(i, j, k, g) * b[i, j, k]) for k in 1:3) / Azᶜᶜᶜ(i, j, 1, g)
                        for i in 1:N, j in 1:N, (g, a, b) in [(getregion(grid, r), getregion(ũ, r), getregion(ṽ, r)) for r in 1:6]]
            @test maximum(abs, integral .- top(model.velocities.w)) < 1e-12
        end
    end

    @testset "The flux operator on the faces of neighboring panels" begin
        # Without an exchange, both panels at a seam compute the same flux
        U = velocity_fields(grid)
        Random.seed!(5)
        for r in 1:6, f in (U.u, U.v)
            interior(getregion(f, r)) .= randn.()
        end
        fill_halo_regions!((U.u, U.v))
        a, b = XFaceField(grid), YFaceField(grid)
        apply_star!(a, b, volume_flux_operator(grid), U.u, U.v, 1)
        local_u = [getregion(a, r)[N+1, j, 1] for j in 1:N, r in 1:6]
        local_v = [getregion(b, r)[i, N+1, 1] for i in 1:N, r in 1:6]
        fill_halo_regions!((a, b))
        @test maximum(abs, local_u .- [getregion(a, r)[N+1, j, 1] for j in 1:N, r in 1:6]) < 1e-12
        @test maximum(abs, local_v .- [getregion(b, r)[i, N+1, 1] for i in 1:N, r in 1:6]) < 1e-12

        # Near the vertices the operator is the one that the transports use, on the mesh with the panels joined
        g = CubedSphereVertexFrames.PatchGeometry(CubedSphereVertexFrames.PatchMesh(grid, 6))
        m = g.mesh
        pieces = Dict(q => CubedSphereVertexFrames.patch_flux_piece(g, q, true) for q in eachindex(m.vertices) if CubedSphereVertexFrames.interior_vertex(m, q))
        spacing(f) = ((r, i, j, d) = m.face_owners[f]; q = getregion(grid, r); d == 1 ? (Δxᶠᶜᶜ(i, j, 1, q), Δyᶠᶜᶜ(i, j, 1, q)) : (Δyᶜᶠᶜ(i, j, 1, q), Δxᶜᶠᶜ(i, j, 1, q)))
        stored(x, y, f) = ((r, i, j, d) = m.face_owners[f]; getregion(d == 1 ? x : y, r)[i, j, 1])
        error, faces = 0.0, 0
        for f in eachindex(m.face_ends)
            all(q -> haskey(pieces, q), m.face_ends[f]) || continue
            flux = sum(w * spacing(h)[1] * stored(U.u, U.v, h) for (h, w) in CubedSphereVertexFrames.flux_row(g, pieces, f))
            error = max(error, abs(flux / spacing(f)[2] - stored(a, b, f)))
            faces += 1
        end
        @info "Flux operator, panels against joined mesh" faces error
        @test error < 1e-10
    end

    @testset "Correction of the volume fluxes for linear flows" begin
        local N, grid, U
        N = 24
        star, grid = test_grid(N), test_grid(N; correction = wide_correction)
        H = volume_flux_operator(grid)
        @test occursin("LinearFlowCorrection", summary(H))

        # Each stored face of both grids has a number; the operators as matrices from circulations to volume fluxes
        number(i, j, r, d) = i + N * (j - 1 + N * (d - 1 + 2 * (r - 1)))
        halo = Dict(point => (number(source...), sign) for (point, source, sign) in StarVolumeFluxes.halo_sources(grid, vector_locations; rings = 2))
        source(i, j, r, d) = 1 <= i <= N && 1 <= j <= N ? (number(i, j, r, d), 1) : halo[(i, j, r, d)]
        spacing(i, j, r, d) = (local g = getregion(grid, r); d == 1 ? Δxᶠᶜᶜ(i, j, 1, g) : Δyᶜᶠᶜ(i, j, 1, g))
        width(i, j, r, d) = (local g = getregion(grid, r); d == 1 ? Δyᶠᶜᶜ(i, j, 1, g) : Δxᶜᶠᶜ(i, j, 1, g))
        spacings = [spacing(i, j, r, d) for i in 1:N, j in 1:N, d in 1:2, r in 1:6]

        # rows of the faces that panels store, or of the copies of those that a neighbor stores
        function operator_matrix(H; copies = false)
            local A = zeros(12N^2, 12N^2)
            for r in 1:6, d in 1:2, j in 1:N+1, i in 1:N+1
                (d == 1 ? j : i) <= N && (i > N || j > N) == copies || continue
                e, σ = source(i, j, r, d)
                points = d == 1 ? (StarVolumeFluxes.u_star_points, StarVolumeFluxes.u_extra_points) : (StarVolumeFluxes.v_star_points, StarVolumeFluxes.v_extra_points)
                extra = isnothing(H.correction) ? () : ((H.correction.weights[r].wu, H.correction.weights[r].wv)[d],)
                for (w, p) in zip((H.weights[r][d], extra...), points), (l, (m, n, c)) in enumerate(p)
                    w[l, i, j] == 0 && continue
                    f, s = source(i + m, j + n, r, c)
                    A[e, f] += w[l, i, j] * σ * s * width(i, j, r, d) / spacings[f]
                end
            end
            return A
        end

        A₀, A = operator_matrix(volume_flux_operator(star)), operator_matrix(H)
        asymmetry = norm(A - A') / norm(A)
        scale = Diagonal(1 ./ sqrt.(diag(A₀)))
        λ = eigvals(Symmetric(scale * (A + A') / 2 * scale))
        C = operator_matrix(H; copies = true)
        rows = findall(e -> any(!=(0), view(C, e, :)), 1:12N^2)
        @info "Corrected star" asymmetry smallest = first(λ) largest = last(λ) per_row = maximum(count(!=(0), A; dims = 2))
        @test asymmetry < 1e-14
        @test 0.8 < first(λ) && last(λ) < 1.2
        @test length(rows) == 12N
        @test count(e -> any(!=(0), view(A, e, :)), 1:12N^2) == 12N^2     # A holds the rows of all stored faces
        @test maximum(abs, C[rows, :] .- A[rows, :]) < 1e-14
        @test A * vec(spacings) ≉ A₀ * vec(spacings)

        # The six flows that are linear in the tangent plane of a face
        m = StarVolumeFluxes.PatchMesh(grid, 8)
        g = StarVolumeFluxes.PatchGeometry(m)
        pieces = Dict(q => StarVolumeFluxes.patch_flux_piece(g, q, true) for q in eachindex(m.vertices) if StarVolumeFluxes.interior_vertex(m, q))
        flux_rows = Dict(f => StarVolumeFluxes.flux_row(g, pieces, f) for f in eachindex(m.face_points) if all(q -> haskey(pieces, q), m.face_ends[f]))
        flux_rows = [get(flux_rows, f, StarVolumeFluxes.Row()) for f in eachindex(m.face_points)]
        corrected_rows = StarVolumeFluxes.correct_flux_rows!(copy(flux_rows), m, H.correction)
        distance = StarVolumeFluxes.edges_to_cube_vertex(m)
        function linear_flow_error(rows, f)
            flows = StarVolumeFluxes.LinearFlows(g, f, 1)
            return abs.(StarVolumeFluxes.combine(rows[f], h -> StarVolumeFluxes.circulations(flows, g, h)) .- StarVolumeFluxes.volume_fluxes(flows, g, f)) ./ flows.h
        end
        near = [f for f in eachindex(corrected_rows) if !isempty(corrected_rows[f]) && minimum(distance[q] for q in m.face_ends[f]) <= 2]
        largest_error(rows) = maximum(maximum(linear_flow_error(rows, f)) for f in near)
        @info "Volume fluxes of linear flows" before = largest_error(flux_rows) after = largest_error(corrected_rows)
        @test length(near) >= 8 * 3 * 7
        @test largest_error(corrected_rows) < largest_error(flux_rows) / 10

        # The equations for the correction are solved to roundoff, also in a large region, and a solution that is not accurate is an error
        large = StarVolumeFluxes.PatchMesh(test_grid(96), 48)
        geometry = StarVolumeFluxes.PatchGeometry(large)
        vertex = first(StarVolumeFluxes.cube_vertices(large))
        vertex_distance = StarVolumeFluxes.edges_to(large, [vertex])
        pieces = Dict(q => StarVolumeFluxes.patch_flux_piece(geometry, q, true) for q in eachindex(large.vertices) if vertex_distance[q] <= 48 && StarVolumeFluxes.interior_vertex(large, q))
        large_rows = Dict(f => StarVolumeFluxes.flux_row(geometry, pieces, f) for f in eachindex(large.face_points) if all(q -> haskey(pieces, q), large.face_ends[f]))
        for outer in (10, 40)
            correction = StarVolumeFluxes.symmetric_correction(geometry, large_rows, [vertex], outer / 5, outer; tolerance = 1e-10)
            @test 0.01 < maximum(abs(w) for (_, _, w) in correction) < 0.1
        end
        @test_throws "relative residual" StarVolumeFluxes.symmetric_correction(geometry, large_rows, [vertex], 2, 10; tolerance = 0)

        # Where the grid is symmetric around the vertex, one face of each set of images is solved for, and the weights are those of the full
        # region. That is also so if the symmetry holds only for the rotations, or not at all
        position, corners = first(StarVolumeFluxes.cube_vertex_corners(test_grid(96)))
        vertex = argmin(sum(abs2, r .- position) for r in large.vertices)
        numbers = StarVolumeFluxes.FaceNumbers(96, 48, corners)
        number = [StarVolumeFluxes.face_number(numbers, owner) for owner in large.face_owners]
        images = StarVolumeFluxes.face_images(numbers, number)
        vertex_distance = StarVolumeFluxes.edges_to(large, [vertex])
        pieces = Dict(q => StarVolumeFluxes.patch_flux_piece(geometry, q, true) for q in eachindex(large.vertices) if vertex_distance[q] <= 48 && StarVolumeFluxes.interior_vertex(large, q))
        symmetric_rows = Dict(f => StarVolumeFluxes.flux_row(geometry, pieces, f) for f in eachindex(large.face_points) if all(q -> haskey(pieces, q), large.face_ends[f]))
        # A face off the mirror lines, and the flux rows with a change at it and at its images
        face = first(f for f in eachindex(number) if haskey(symmetric_rows, f) && length(unique(image.faces[f] for image in images)) == 6 && minimum(vertex_distance[q] for q in large.face_ends[f]) == 1)
        function changed_rows(faces)
            rows = copy(symmetric_rows)
            for f in faces
                rows[f] = StarVolumeFluxes.Row([h => w * (1 + 1e-4) for (h, w) in rows[f]])
            end
            return rows
        end
        rotated = [image.faces[face] for image in images if !image.mirror]
        for (rows, symmetries) in ((symmetric_rows, 6), (changed_rows(rotated), 3), (changed_rows([face]), 0))
            solve(images) = StarVolumeFluxes.symmetric_correction(geometry, rows, [vertex], 4, 16; images)
            full = solve(())
            reduced = @test_logs (:debug, Regex("with $symmetries symmetries")) min_level = Base.CoreLogging.Debug match_mode = :any solve(images)
            @test [(a, b) for (a, b, _) in reduced] == [(a, b) for (a, b, _) in full]
            @test maximum(abs(x - y) for ((_, _, x), (_, _, y)) in zip(reduced, full)) < 1e-11
        end

        # A flow without divergence, zonal with shear
        function false_divergence(grid)
            local U = velocity_fields(grid)
            set_line_mean_velocity!(U, r -> 4r[3]^2 * sqrt(max(0, 1 - r[3]^2)) .* (-r[2], r[1], 0))
            ũ, ṽ = XFaceField(grid), YFaceField(grid)
            compute_face_normal_velocities!(ũ, ṽ, U.u, U.v)
            return maximum(1:6) do r
                g, a, b = getregion(grid, r), getregion(ũ, r), getregion(ṽ, r)
                maximum(abs(Δy_qᶠᶜᶜ(i+1, j, 1, g, a) - Δy_qᶠᶜᶜ(i, j, 1, g, a) + Δx_qᶜᶠᶜ(i, j+1, 1, g, b) - Δx_qᶜᶠᶜ(i, j, 1, g, b)) / Azᶜᶜᶜ(i, j, 1, g) for i in 1:N, j in 1:N)
            end
        end
        before, after = false_divergence(star), false_divergence(grid)
        @info "Divergence of a sheared zonal flow" before after
        @test after < before / 5

        # The fields that the model computes are those of the matrix, and both panels at a seam have the same bits after the exchange
        U = velocity_fields(grid)
        Random.seed!(7)
        for r in 1:6, f in (U.u, U.v)
            interior(getregion(f, r)) .= randn.()
        end
        fill_halo_regions!((U.u, U.v))
        a, b = XFaceField(grid), YFaceField(grid)
        compute_face_normal_velocities!(a, b, U.u, U.v)
        stored(x, y) = [getregion((x, y)[d], r)[i, j, 1] for i in 1:N, j in 1:N, d in 1:2, r in 1:6]
        widths = [width(i, j, r, d) for i in 1:N, j in 1:N, d in 1:2, r in 1:6]
        @test vec(stored(a, b) .* widths) ≈ A * vec(stored(U.u, U.v) .* spacings) rtol = 1e-13
        same = true
        for r in 1:6, d in 1:2, n in 1:N
            i, j = d == 1 ? (N + 1, n) : (n, N + 1)
            f, s = source(i, j, r, d)
            same &= getregion((a, b)[d], r)[i, j, 1] == s * stored(a, b)[f]
        end
        @test same

    end

    @testset "Exchange of halos in one launch" begin
        grid = test_grid(16; Nz = 3, H = 6)
        for (fields, locations) in (((XFaceField(grid), YFaceField(grid)), vector_locations),
                                    ((CenterField(grid),), center_location),
                                    ((Field{Face, Center, Nothing}(grid), Field{Center, Face, Nothing}(grid)), vector_locations))
            Random.seed!(1)
            for field in fields, r in 1:6
                rand!(interior(getregion(field, r)))
            end
            one_launch = map(deepcopy, fields)
            fill_halo_regions!(length(fields) == 1 ? first(fields) : fields)
            exchange!(panel_exchange(grid, locations), one_launch)
            for (a, b) in zip(fields, one_launch), r in 1:6
                a, b = getregion(a, r), getregion(b, r)
                @test all(a[i, j, k] == b[i, j, k] for k in 1:size(a, 3), j in -5:22, i in -5:22)
            end
        end
    end

    @testset "Free surface on all panels at once, timestepper = $timestepper, correction = $correction" for
            timestepper in (:SplitRungeKutta3, :QuasiAdamsBashforth2), correction in (nothing, wide_correction)
        grid = test_grid(16; Nz = 3, H = 6, correction)
        model = HydrostaticFreeSurfaceModel(grid; timestepper, momentum_advection = nothing, buoyancy = nothing,
                                            free_surface = SplitExplicitFreeSurface(substeps = 10, extend_halos = false, gravitational_acceleration = 1))
        set_line_mean_velocity!(model.velocities, r -> 0.1 .* (sin(3r[2]) + r[3], r[1] * r[3] - r[1], cos(2r[1])))
        time_step!(model, 5e-3)
        time_step!(model, 5e-3)

        (; free_surface, volume_fluxes, clock) = model
        (; barotropic_velocities, filtered_state, substepping) = free_surface
        Δt, Δτ = 5e-3, substepping.fractional_step_size * 5e-3
        averages = (filtered_state.η̅, filtered_state.U̅, filtered_state.V̅, filtered_state.Ũ, filtered_state.Ṽ)
        initial_state = (free_surface.displacement, barotropic_velocities...)
        start = map(field -> [copy(parent(getregion(field, r))) for r in 1:6], initial_state)
        values() = map(field -> cat((Array(interior(getregion(field, r), :, :, 1)) for r in 1:6)...; dims = 3), averages)

        # after the first substeps, and the averages over all of them
        N = length(substepping.averaging_weights)
        last_of(M) = ntuple(m -> m == M ? 1.0 : 0.0, M)
        for (M, weights, transport_weights) in ((1, last_of(1), last_of(1)), (2, last_of(2), last_of(2)), (5, last_of(5), last_of(5)),
                                                (N, substepping.averaging_weights, substepping.transport_weights))
            @test advance_barotropic_state!(volume_fluxes, free_surface, model, model.timestepper, Δτ, Δt, weights, transport_weights)
            on_all_panels = values()

            for (field, data) in zip(initial_state, start), r in 1:6
                copyto!(parent(getregion(field, r)), data[r])
            end
            @apply_regionally initialize_free_surface_state!(free_surface, model.timestepper, free_surface.timestepper)
            iterate_split_explicit!(free_surface, grid, model.timestepper.Gⁿ.U, model.timestepper.Gⁿ.V, Δτ, Δt, model.forcing.η, clock,
                                    weights, transport_weights, model.timestepper, M, clock.time, volume_fluxes)

            for (a, b) in zip(on_all_panels, values())
                @test maximum(abs, b) > 0
                @test maximum(abs, a .- b) < 1e-13 * maximum(abs, b)
            end

            for (field, data) in zip(initial_state, start), r in 1:6
                copyto!(parent(getregion(field, r)), data[r])
            end
        end
    end

    @testset "HydrostaticFreeSurfaceModel" begin
        grid = test_grid(16; Nz = 3)
        hydrostatic_model(; grid = grid, kw...) = HydrostaticFreeSurfaceModel(grid; momentum_advection = frames(radius = 4), buoyancy = nothing, kw...)
        @test_throws ArgumentError hydrostatic_model(free_surface = SplitExplicitFreeSurface(substeps = 5))
        @test_throws ArgumentError hydrostatic_model(free_surface = SplitExplicitFreeSurface(substeps = 5, extend_halos = false, timestepper = RungeKutta3Scheme()))
        moving = ConformalCubedSphereGrid(CPU(), Float64; panel_size = (16, 16, 3), z = MutableVerticalDiscretization((-1, 0)), radius = 1, horizontal_direction_halo = 5, volume_flux_operator = StarVolumeFlux())
        @test_throws ArgumentError hydrostatic_model(grid = moving, free_surface = ExplicitFreeSurface())
        immersed = ImmersedBoundaryGrid(grid, PartialCellBottom((λ, φ) -> -0.5))
        @test_throws ArgumentError hydrostatic_model(grid = immersed, free_surface = ExplicitFreeSurface())

        model = HydrostaticFreeSurfaceModel(grid; momentum_advection = frames(radius = 4),
                                            free_surface = SplitExplicitFreeSurface(grid; substeps = 10, extend_halos = false), tracers = :c,
                                            buoyancy = nothing)
        @test model.advection.momentum.reconstruction_geometry isa VertexFrames
        set_line_mean_velocity!(model.velocities, r -> 1e-3 .* rotation(r))
        for _ in 1:5
            time_step!(model, 1e-2)
        end
        @test all(isfinite, interior(getregion(model.velocities.u, 1)))
        @test largest(model.velocities.u) < 2e-3

        # with no shear in the vertical, vertical advection vanishes
        U = (; model.velocities.u, model.velocities.v, model.velocities.w)
        Gu, Gv = tendencies(grid, model.advection.momentum, U)
        for r in 1:6, k in 1:3
            @test interior(getregion(Gu, r), :, :, k) ≈ interior(getregion(Gu, r), :, :, 1) rtol = 1e-3
        end

        # The volume fluxes do not depend on the momentum advection scheme
        grid = test_grid(16; Nz = 3, H = 6)
        area = [Azᶜᶜᶜ(i, j, 1, getregion(grid, r)) for i in 1:16, j in 1:16, r in 1:6]
        height(model) = cat((interior(getregion(model.free_surface.displacement, r), :, :, 1) for r in 1:6)...; dims = 3)
        for momentum_advection in (nothing, WENOVectorInvariant(), VectorInvariant(), WENOVectorInvariant(upwinding = KineticEnergyUpwinding())),
            free_surface in (ExplicitFreeSurface(gravitational_acceleration = 1),
                             SplitExplicitFreeSurface(substeps = 10, extend_halos = false, gravitational_acceleration = 1))

            model = HydrostaticFreeSurfaceModel(grid; momentum_advection, free_surface, tracer_advection = WENO(), tracers = :c, buoyancy = nothing)
            set_line_mean_velocity!(model.velocities, r -> 0.1 .* (sin(3r[2]) + r[3], r[1] * r[3] - r[1], cos(2r[1])))
            set!(model, c = 1)
            for _ in 1:10
                time_step!(model, 5e-3)
            end
            @test model.volume_fluxes isa StarVolumeFluxes.StarVolumeFluxFields
            @test maximum(abs, height(model)) > 1e-6
            @test abs(sum(area .* height(model))) < 1e-12 * sum(area .* abs.(height(model)))
            @test maximum(maximum(abs, interior(getregion(model.tracers.c, r)) .- 1) for r in 1:6) < 1e-12
        end

        without_star = ConformalCubedSphereGrid(CPU(), Float64; panel_size = (16, 16, 3), z = (-1, 0), radius = 1, horizontal_direction_halo = 6)
        @test isnothing(HydrostaticFreeSurfaceModel(without_star; momentum_advection = WENOVectorInvariant(), free_surface = ExplicitFreeSurface()).volume_fluxes)
    end
end

@testset "VertexFrames on a z★ grid" begin
    N, Nz, H = 16, 2, 4000
    planetary = HydrostaticSphericalCoriolis()

    function frames_model(z; kw...)
        grid = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, Nz), z, horizontal_direction_halo = 6, z_halo = 4,
                                        volume_flux_operator = StarVolumeFlux())
        momentum_advection = frames(; radius = 6, planetary_vorticity = planetary)
        free_surface = SplitExplicitFreeSurface(grid; substeps = 30, extend_halos = false)
        model = HydrostaticFreeSurfaceModel(grid; momentum_advection, free_surface, coriolis = nothing, buoyancy = nothing, kw...)
        set_line_mean_velocity!(model.velocities, r -> 10 .* rotation(r))
        return model
    end

    vorticity_flux(model) = model.advection.momentum.reconstruction_geometry.vorticity_flux
    faces = collect(range(-H, 0, Nz + 1))

    # With one column stretching everywhere, `(ζ / σ) (σ F)` is `ζ F`
    static = frames_model(faces)
    moving = frames_model(MutableVerticalDiscretization(faces); vertical_coordinate = ZStarCoordinate())
    set!(moving, η = 100)
    Oceananigans.TimeSteppers.update_state!(static)
    Oceananigans.TimeSteppers.update_state!(moving)

    for n in (:u, :v)
        difference = maximum(maximum(abs, interior(getregion(vorticity_flux(moving)[n], r)) .-
                                          interior(getregion(vorticity_flux(static)[n], r))) for r in 1:6)
        @test difference < 1e-10 * largest(vorticity_flux(static)[n])
    end

    @test all(getregion(moving.grid, r).z.σᶜᶜⁿ[1, 1, 1] > 1.01 for r in 1:6)

    # the three panels that meet at a cube vertex read one stretching there, also where the surface is not level
    set!(moving, η = (λ, φ, z) -> 100 * sind(2λ + 20) * cosd(φ)^2 + 70 * sind(φ) + 30 * cosd(λ - 20) * cosd(φ))
    Oceananigans.TimeSteppers.update_state!(moving)
    corners = Dict{NTuple{3, Int}, Vector{Float64}}()
    for r in 1:6, i in (1, N+1), j in (1, N+1)
        g = getregion(moving.grid, r)
        λ, φ = g.λᶠᶠᵃ[i, j], g.φᶠᶠᵃ[i, j]
        vertex = round.(Int, 1000 .* (cosd(φ) * cosd(λ), cosd(φ) * sind(λ), sind(φ)))
        push!(get!(corners, vertex, Float64[]), Oceananigans.MultiRegion.CubedSphereVertexFrames.vertex_stretching(i, j, 1, g))
    end
    @test length(corners) == 8 && all(length(values) == 3 for values in values(corners))
    @test maximum(maximum(v) - minimum(v) for v in values(corners)) < 1e-14
    @test maximum(abs(v[1] - 1) for v in values(corners)) > 0.01
end
