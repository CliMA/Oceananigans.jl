#####
##### The stencil of a `StarVolumeFlux` with a correction: seven velocities at every face, and 14 more around the cube vertices
#####

module StarStencils

using Adapt: Adapt

using Oceananigans.Architectures: Architectures, on_architecture

# Weights of 14 more velocities in the normal velocities, in the order of `u_extra_points` and `v_extra_points`, used
# up to `reach` edges from the panel corners
struct RegionalCorrection{A}
    reach :: Int
    wu :: A     # 14 × (N+1) × (N+1)
    wv :: A
end

Adapt.adapt_structure(to, c::RegionalCorrection) = RegionalCorrection(c.reach, Adapt.adapt(to, c.wu), Adapt.adapt(to, c.wv))

Architectures.on_architecture(arch, c::RegionalCorrection) = RegionalCorrection(c.reach, on_architecture(arch, c.wu), on_architecture(arch, c.wv))

#####
##### Kernel functions. `u(m, n)` and `v(m, n)` are the velocities m and n points from the face
#####

@inline corner_distance(i, j, N) = min(i - 1, N + 1 - i) + min(j - 1, N + 1 - j)

@inline u_correction(i, j, N, ::Nothing, u, v) = 0
@inline v_correction(i, j, N, ::Nothing, u, v) = 0

@inline function u_correction(i, j, N, c::RegionalCorrection, u, v)
    w = c.wu
    corner_distance(i, j, N) <= c.reach || return zero(eltype(w))
    return @inbounds w[1, i, j] * u(-1, -1) + w[2, i, j] * u(-1, 0) + w[3, i, j] * u(-1, 1) +
                     w[4, i, j] * u(1, -1) + w[5, i, j] * u(1, 0) + w[6, i, j] * u(1, 1) +
                     w[7, i, j] * v(-1, -1) + w[8, i, j] * v(0, -1) + w[9, i, j] * v(-2, 0) + w[10, i, j] * v(1, 0) +
                     w[11, i, j] * v(-2, 1) + w[12, i, j] * v(1, 1) + w[13, i, j] * v(-1, 2) + w[14, i, j] * v(0, 2)
end

@inline function v_correction(i, j, N, c::RegionalCorrection, u, v)
    w = c.wv
    corner_distance(i, j, N) <= c.reach || return zero(eltype(w))
    return @inbounds w[1, i, j] * v(-1, -1) + w[2, i, j] * v(0, -1) + w[3, i, j] * v(1, -1) +
                     w[4, i, j] * v(-1, 1) + w[5, i, j] * v(0, 1) + w[6, i, j] * v(1, 1) +
                     w[7, i, j] * u(-1, -1) + w[8, i, j] * u(-1, 0) + w[9, i, j] * u(0, -2) + w[10, i, j] * u(0, 1) +
                     w[11, i, j] * u(1, -2) + w[12, i, j] * u(1, 1) + w[13, i, j] * u(2, -1) + w[14, i, j] * u(2, 0)
end

# (m, n, 1 for u or 2 for v): first the seven points of `panel_flux_weights`, then those above
const u_star_points = ((0, 0, 1), (0, -1, 1), (0, 1, 1), (-1, 0, 2), (0, 0, 2), (-1, 1, 2), (0, 1, 2))
const v_star_points = map(((m, n, d),) -> (n, m, 3 - d), u_star_points)
const u_extra_points = ((-1, -1, 1), (-1, 0, 1), (-1, 1, 1), (1, -1, 1), (1, 0, 1), (1, 1, 1),
                        (-1, -1, 2), (0, -1, 2), (-2, 0, 2), (1, 0, 2), (-2, 1, 2), (1, 1, 2), (-1, 2, 2), (0, 2, 2))
const v_extra_points = map(((m, n, d),) -> (n, m, 3 - d), u_extra_points)

end # module
