include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: EnergyConserving, horizontal_advection_U, horizontal_advection_V
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Operators: ζ₃ᶠᶠᶜ
using Oceananigans.Utils: getregion

# A smooth flow on the unit sphere with a rotational part, from the streamfunction ψ at the vertices, and a
# divergent part, from the potential χ at the cell centers
ψ(λ, φ) = sind(φ) + cosd(φ) * cosd(λ - 40) / 2 + cosd(φ)^2 * sind(2λ) / 3 + sind(2φ) * sind(λ) / 4
χ(λ, φ) = (cosd(φ) * sind(λ + 20) + sind(2φ) * cosd(λ)) / 3

function set_velocities!(u, v, grid, divergent)
    Nx, Ny, _ = size(grid)
    for region in 1:6
        G = getregion(grid, region)
        U, V = getregion(u, region), getregion(v, region)
        Ψ(i, j) = ψ(G.λᶠᶠᵃ[i, j], G.φᶠᶠᵃ[i, j])
        X(i, j) = divergent * χ(G.λᶜᶜᵃ[i, j], G.φᶜᶜᵃ[i, j])
        for j in 1:Ny, i in 1:Nx
            U[i, j, 1] = -(Ψ(i, j+1) - Ψ(i, j)) / G.Δyᶠᶜᵃ[i, j] + (X(i, j) - X(i-1, j)) / G.Δxᶠᶜᵃ[i, j]
            V[i, j, 1] =  (Ψ(i+1, j) - Ψ(i, j)) / G.Δxᶜᶠᵃ[i, j] + (X(i, j) - X(i, j-1)) / G.Δyᶜᶠᵃ[i, j]
        end
    end
    fill_halo_regions!((u, v))
    return nothing
end

# Compare the vorticity flux of `scheme` with a direct assembly from the vertices, and return the largest difference
# relative to the largest flux, together with the work done by the flux relative to the sum of the magnitudes
# of its terms
function energy_conserving_flux_errors(grid, scheme, u, v)
    Nx, Ny, _ = size(grid)
    difference = 0.0
    magnitude = 0.0
    work = 0.0
    work_magnitude = 0.0

    for region in 1:6
        G = getregion(grid, region)
        U, V = getregion(u, region), getregion(v, region)

        ζ(i, j) = ζ₃ᶠᶠᶜ(i, j, 1, G, U, V)
        𝒱(i, j) = (G.Δxᶜᶠᵃ[i, j] * V[i, j, 1] + G.Δxᶜᶠᵃ[i-1, j] * V[i-1, j, 1]) / 2 # at vertex (i, j)
        𝒰(i, j) = (G.Δyᶠᶜᵃ[i, j] * U[i, j, 1] + G.Δyᶠᶜᵃ[i, j-1] * U[i, j-1, 1]) / 2 # at vertex (i, j)

        for j in 1:Ny, i in 1:Nx
            Fu = horizontal_advection_U(i, j, 1, G, scheme, U, V)
            Fv = horizontal_advection_V(i, j, 1, G, scheme, U, V)
            Du = - (ζ(i, j) * 𝒱(i, j) + ζ(i, j+1) * 𝒱(i, j+1)) / 2 / G.Δxᶠᶜᵃ[i, j]
            Dv = + (ζ(i, j) * 𝒰(i, j) + ζ(i+1, j) * 𝒰(i+1, j)) / 2 / G.Δyᶜᶠᵃ[i, j]

            difference = max(difference, abs(Fu - Du), abs(Fv - Dv))
            magnitude = max(magnitude, abs(Du), abs(Dv))

            Wu = G.Δxᶠᶜᵃ[i, j] * G.Δyᶠᶜᵃ[i, j] * U[i, j, 1] * Fu
            Wv = G.Δxᶜᶠᵃ[i, j] * G.Δyᶜᶠᵃ[i, j] * V[i, j, 1] * Fv
            work += Wu + Wv
            work_magnitude += abs(Wu) + abs(Wv)
        end
    end

    return difference / magnitude, abs(work) / work_magnitude
end

@testset "Energy-conserving vorticity flux on the conformal cubed sphere" begin
    scheme = VectorInvariant(vorticity_scheme = EnergyConserving())

    for non_uniform_conformal_mapping in (false, true), N in (8, 16), divergent in (0, 1)
        grid = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, 1), z = (-1, 0), radius = 1,
                                        horizontal_direction_halo = 3, non_uniform_conformal_mapping)
        u, v = XFaceField(grid), YFaceField(grid)
        set_velocities!(u, v, grid, divergent)

        difference, work = energy_conserving_flux_errors(grid, scheme, u, v)
        @info "N = $N, non_uniform = $non_uniform_conformal_mapping, divergent = $divergent: " *
              "flux difference $difference, relative work $work"

        @test difference < 1e-12
        @test work < 1e-12
    end
end
