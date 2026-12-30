include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: bernoulli_head_U, bernoulli_head_V, vertical_advection_U, vertical_advection_V, materialize_advection
using Oceananigans.Utils: getregion

cartesian(λ, φ) = (cosd(φ) * cosd(λ), cosd(φ) * sind(λ), sind(φ))

# Discretely nondivergent solid-body rotation with unit speed about the unit vector `n`
function solid_body_velocities(grid, n)
    u, v = XFaceField(grid), YFaceField(grid)
    Nx, Ny, _ = size(grid)
    for region in 1:6
        panel = getregion(grid, region)
        ud = getregion(u, region)
        vd = getregion(v, region)
        ψ(i, j) = -panel.radius * sum(n .* cartesian(panel.λᶠᶠᵃ[i, j], panel.φᶠᶠᵃ[i, j]))
        for j in 1:Ny, i in 1:Nx
            ud[i, j, 1] = -(ψ(i, j+1) - ψ(i, j)) / panel.Δyᶠᶜᵃ[i, j]
            vd[i, j, 1] =  (ψ(i+1, j) - ψ(i, j)) / panel.Δxᶜᶠᵃ[i, j]
        end
    end
    fill_halo_regions!((u, v))
    return u, v
end

# Largest errors, in units of U²/2a, of the kinetic energy gradient and of the vertical advection term, which
# for w = 0 is the divergence flux and must vanish with the divergence
function corner_errors(grid, scheme, n)
    u, v = solid_body_velocities(grid, n)
    w = ZFaceField(grid)
    Nx, Ny, _ = size(grid)
    gradient, divergence = 0.0, 0.0
    for region in 1:6
        panel = getregion(grid, region)
        U = (u = getregion(u, region).data, v = getregion(v, region).data, w = getregion(w, region).data)
        advection = scheme isa VectorInvariant ? materialize_advection(scheme, panel) : scheme
        K(i, j) = (1 - sum(n .* cartesian(panel.λᶜᶜᵃ[i, j], panel.φᶜᶜᵃ[i, j]))^2) / 2
        scale = 1 / 2panel.radius
        for j in 1:Ny, i in 1:Nx
            ∂xK = (K(i, j) - K(i-1, j)) / panel.Δxᶠᶜᵃ[i, j]
            ∂yK = (K(i, j) - K(i, j-1)) / panel.Δyᶜᶠᵃ[i, j]
            gradient = max(gradient,
                           abs(bernoulli_head_U(i, j, 1, panel, advection, U.u, U.v) - ∂xK) / scale,
                           abs(bernoulli_head_V(i, j, 1, panel, advection, U.u, U.v) - ∂yK) / scale)
            divergence = max(divergence,
                             abs(vertical_advection_U(i, j, 1, panel, advection, U)) / scale,
                             abs(vertical_advection_V(i, j, 1, panel, advection, U)) / scale)
        end
    end
    return gradient, divergence
end

@testset "Kinetic energy gradient and divergence flux next to the cube corners" begin
    n = (-sind(45), 0.0, cosd(45))
    for non_uniform_conformal_mapping in (false, true), scheme in (VectorInvariant(), WENOVectorInvariant())
        for N in (24, 48)
            grid = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, 1), z = (-1, 0), horizontal_direction_halo = 6,
                                            non_uniform_conformal_mapping)
            gradient, divergence = corner_errors(grid, scheme, n)
            @info "  Corner errors" non_uniform_conformal_mapping summary(scheme) N gradient divergence
            @test gradient < 0.3 # bounded, though it does not converge; the sum of squares gives 5 at N = 24
            @test divergence < 1e-10
        end
    end
end
