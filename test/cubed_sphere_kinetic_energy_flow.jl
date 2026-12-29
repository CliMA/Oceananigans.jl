using Oceananigans.MultiRegion: dot3, cross3

# Smooth flow with shear and divergence, as a Cartesian vector on the unit sphere
const Ω⃗ = (0.3, -0.5, 0.8); const d⃗ = (0.6, 0.64, -0.48); const e⃗ = (-0.36, 0.48, 0.8)
manufactured_velocity(r) = cross3(Ω⃗, r) .+ 0.8 * dot3(d⃗, r) .* cross3(r, d⃗) .+ 0.2 .* (e⃗ .- dot3(e⃗, r) .* r)
exact_kinetic_energy(r) = (U = manufactured_velocity(r); dot3(U, U) / 2)

