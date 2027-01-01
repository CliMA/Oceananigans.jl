include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

using Oceananigans.Advection: EnergyConserving, horizontal_advection_U, horizontal_advection_V
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Coriolis: ActiveWeightedEnergyConserving, ActiveWeightedEnstrophyConserving, EnstrophyConserving, x_f_cross_U, y_f_cross_U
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

# The transports 𝒱 = Δx v and 𝒰 = Δy u interpolated to vertex `(i, j)` from the two faces that meet there
𝒱ᶠᶠ(i, j, G, V) = (G.Δxᶜᶠᵃ[i, j] * V[i, j, 1] + G.Δxᶜᶠᵃ[i-1, j] * V[i-1, j, 1]) / 2
𝒰ᶠᶠ(i, j, G, U) = (G.Δyᶠᶜᵃ[i, j] * U[i, j, 1] + G.Δyᶠᶜᵃ[i, j-1] * U[i, j-1, 1]) / 2

# The fluxes of a quantity ω(i, j, G, U, V) at the vertices, assembled from the vertices
function energy_conserving_flux(i, j, G, U, V, ω)
    x = (ω(i, j, G, U, V) * 𝒱ᶠᶠ(i, j, G, V) + ω(i, j+1, G, U, V) * 𝒱ᶠᶠ(i, j+1, G, V)) / 2 / G.Δxᶠᶜᵃ[i, j]
    y = (ω(i, j, G, U, V) * 𝒰ᶠᶠ(i, j, G, U) + ω(i+1, j, G, U, V) * 𝒰ᶠᶠ(i+1, j, G, U)) / 2 / G.Δyᶜᶠᵃ[i, j]
    return x, y
end

function enstrophy_conserving_flux(i, j, G, U, V, ω)
    x = (ω(i, j, G, U, V) + ω(i, j+1, G, U, V)) / 2 * (𝒱ᶠᶠ(i, j, G, V) + 𝒱ᶠᶠ(i, j+1, G, V)) / 2 / G.Δxᶠᶜᵃ[i, j]
    y = (ω(i, j, G, U, V) + ω(i+1, j, G, U, V)) / 2 * (𝒰ᶠᶠ(i, j, G, U) + 𝒰ᶠᶠ(i+1, j, G, U)) / 2 / G.Δyᶜᶠᵃ[i, j]
    return x, y
end

# The largest difference between `terms(i, j, G, U, V)`, minus the tendencies of u and v, and the reference `flux` of ω,
# relative to the largest flux, and the work of the terms, relative to the sum of the magnitudes of its parts
function flux_errors(terms, flux, ω, grid, u, v)
    Nx, Ny, _ = size(grid)
    difference, magnitude, work, work_magnitude = 0.0, 0.0, 0.0, 0.0

    for region in 1:6
        G = getregion(grid, region)
        U, V = getregion(u, region), getregion(v, region)
        for j in 1:Ny, i in 1:Nx
            Fu, Fv = terms(i, j, G, U, V)
            x, y = flux(i, j, G, U, V, ω)
            difference = max(difference, abs(Fu + x), abs(Fv - y))
            magnitude = max(magnitude, abs(x), abs(y))

            Wu = G.Δxᶠᶜᵃ[i, j] * G.Δyᶠᶜᵃ[i, j] * U[i, j, 1] * Fu
            Wv = G.Δxᶜᶠᵃ[i, j] * G.Δyᶜᶠᵃ[i, j] * V[i, j, 1] * Fv
            work += Wu + Wv
            work_magnitude += abs(Wu) + abs(Wv)
        end
    end

    return difference / magnitude, abs(work) / work_magnitude
end

vorticity(i, j, G, U, V) = ζ₃ᶠᶠᶜ(i, j, 1, G, U, V)
planetary_vorticity(i, j, G, U, V) = 2 * sind(G.φᶠᶠᵃ[i, j])

# On a mutable grid the energy-conserving fluxes are those of ω / h, which is the same at rest
vertical_coordinates = ((-1, 0), MutableVerticalDiscretization((-1, 0)))

@testset "Vorticity and Coriolis fluxes at the panel edges of the conformal cubed sphere" begin
    for non_uniform_conformal_mapping in (false, true), N in (8, 16), divergent in (0, 1), z in vertical_coordinates
        grid = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, 1), z, radius = 1,
                                        horizontal_direction_halo = 3, non_uniform_conformal_mapping)
        u, v = XFaceField(grid), YFaceField(grid)
        set_velocities!(u, v, grid, divergent)

        advection = VectorInvariant(vorticity_scheme = EnergyConserving())
        difference, work = flux_errors(energy_conserving_flux, vorticity, grid, u, v) do i, j, G, U, V
            horizontal_advection_U(i, j, 1, G, advection, U, V), horizontal_advection_V(i, j, 1, G, advection, U, V)
        end
        @test difference < 1e-12
        @test work < 1e-12

        for (scheme, flux) in ((EnergyConserving(), energy_conserving_flux),
                               (ActiveWeightedEnergyConserving(), energy_conserving_flux),
                               (EnstrophyConserving(), enstrophy_conserving_flux),
                               (ActiveWeightedEnstrophyConserving(), enstrophy_conserving_flux))
            coriolis = HydrostaticSphericalCoriolis(; rotation_rate = 1, scheme)
            difference, work = flux_errors(flux, planetary_vorticity, grid, u, v) do i, j, G, U, V
                x_f_cross_U(i, j, 1, G, coriolis, (U, V)), y_f_cross_U(i, j, 1, G, coriolis, (U, V))
            end
            @test difference < 1e-12
            flux === energy_conserving_flux && @test work < 1e-12
        end
    end
end
