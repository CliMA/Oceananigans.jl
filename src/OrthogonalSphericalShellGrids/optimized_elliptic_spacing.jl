using LinearAlgebra: Symmetric, cholesky, dot
using SparseArrays: spdiagm

"""
    OptimizedEllipticSpacing()

Optimize a two-dimensional pre-map for the shortest horizontal cell width on a
conformal cubed sphere. Pass `spacing = OptimizedEllipticSpacing()` to
`ConformalCubedSphereGrid` or `ConformalCubedSpherePanelGrid`. Requires whole
square panels with an even number of cells per side (at least eight).

The CPU setup solves an elliptic equation and its discrete adjoint at this
resolution. A bounded conductivity controls the aspect ratio. The pre-map
preserves orthogonality in the continuum but allows unequal scale factors.
"""
struct OptimizedEllipticSpacing end

function elliptic_basis(n)
    m = min(18, n)
    # Smooth initial log conductivity, regularized over 1.1 cells at each vertex.
    β, h, b, c, t = 0.52, 1.1, -0.15, 0.6, 6
    function logk(u, v)
        s = u * u + v * v
        s >= 1 && return 0.0
        return β * (u * u - v * v) / (s + (2h / n)^2) * (1 - s^t)^2 * exp(b * s + c * 4u * u * v * v / (s + (2h / n)^2)^2)
    end
    K = [logk((i - 0.5) / n, j / n) for i in 1:n, j in 0:n]
    # Antisymmetric cosine pairs preserve k(u,v) k(v,u) = 1.
    basis(x, l) = cospi(x * l / n) / sqrt(1 + (l / 6)^4)
    U = [basis(i - 0.5, l) for i in 1:n, l in 0:(m - 1)]
    V = [basis(j, l) for j in 0:n, l in 0:(m - 1)]
    return (; n, K, U, V)
end

# Solve ∂u(k ∂u X) + ∂v(∂v X / k) = 0 on a quadrant, from vertex to panel center.
# X = 0 and 1 on the u boundaries. The v boundaries have zero normal flux
# and half-width control volumes. Symmetry gives the other coordinate Y = Xᵀ.
function solve_elliptic_map(g, z)
    (; n, K, U, V) = g
    cap = log(1.74)

    bounded_log_k = tanh.(atanh.(K ./ cap) .+ (U * (z - z') * V') ./ cap)
    W = exp.(cap .* bounded_log_k)
    W[:, [1, end]] .*= 0.5
    # Each horizontal conductance is also the transposed vertical conductance.
    r = n - 1
    D = Vector{Float64}(undef, r * (n + 1))
    H = zeros(length(D) - 1)
    B = zeros(length(D) - r)
    for j in 1:(n + 1), i in 2:n
        l = i - 1 + r * (j - 1)
        D[l] = W[i - 1, j] + W[i, j] + (j > 1 ? W[j - 1, i] : 0.0) + (j <= n ? W[j, i] : 0.0)
        i < n && (H[l] = -W[i, j])
        j <= n && (B[l] = -W[j, i])
    end
    A = spdiagm(0 => D, 1 => H, r => B)
    F = cholesky(Symmetric(A, :U))
    rhs = zeros(length(D))
    rhs[r:r:end] .= W[end, :]
    X = zeros(n + 1, n + 1)
    X[end, :] .= 1
    X[2:n, :] .= reshape(F \ rhs, r, n + 1)
    return X, F, W, bounded_log_k
end

elliptic_point(x, y) = conformal_cubed_sphere_mapping(1 - x, 1 - y)
elliptic_norm(v) = sqrt(sum(abs2, v))

# Sample one direction by symmetry. Normalize lengths by the square root of
# mean cell area on a unit sphere before taking the log-sum-exp soft minimum.
function elliptic_objective(g, z, T; compute_gradient = true)
    X, F, W, bounded_log_k = solve_elliptic_map(g, z)
    n = g.n
    P = [elliptic_point(X[i, j], X[j, i]) for i in 1:(n + 1), j in 1:(n + 1)]
    scale = sqrt(2pi / 3) / n
    d = [2asin(elliptic_norm(P[i, j] .- P[i + 2, j]) / 2) / scale for i in 1:2:n, j in 1:(n + 1)]
    width = minimum(@view d[:, 2:2:end])
    edge = minimum(@view d[:, 1:2:end])
    # Include edges with a small margin, so they may be slightly shorter than widths.
    d[:, 1:2:end] .+= 0.047
    smallest = minimum(d)
    a = exp.((smallest .- d) ./ T)
    s = sum(a)
    a ./= s
    value = smallest - T * log(s / length(d))
    result = (; value, width = width * scale, edge = edge * scale, X)
    compute_gradient || return result
    G = zeros(size(X))
    for j in 1:(n + 1), i in 1:2:n
        weight = a[(i + 1) ÷ 2, j]
        weight < 1.0e-22 && continue
        v = P[i + 2, j] .- P[i, j]
        l = elliptic_norm(v)
        v = v .* (weight / (scale * l * sqrt(1 - l * l / 4)))
        for (k, sgn) in ((i, -1), (i + 2, 1))
            x, y = X[k, j], X[j, k]
            # Only the pointwise sphere map uses numerical derivatives.
            h = 1.0e-7
            if 1 < k < n + 1
                G[k, j] += sgn * dot(v, elliptic_point(x + h, y) .- elliptic_point(x - h, y)) / (2h)
            end
            if 1 < j < n + 1
                G[j, k] += sgn * dot(v, elliptic_point(x, y + h) .- elliptic_point(x, y - h)) / (2h)
            end
        end
    end
    # Reuse the factorization for the adjoint with homogeneous Dirichlet data.
    L = zeros(size(X))
    L[2:n, :] .= reshape(F \ vec(G[2:n, :]), n - 1, n + 1)
    # Differentiate the edge energy, including edges touching the fixed boundaries.
    Q = -W .* (diff(X, dims = 1) .* diff(L, dims = 1) + (diff(X, dims = 2) .* diff(L, dims = 2))')
    M = g.U' * (Q .* (1 .- bounded_log_k .^ 2)) * g.V
    return (; result..., gradient = M - M')
end

function optimized_quadrant(n)
    g = elliptic_basis(n)
    m = size(g.U, 2)
    z = zeros(m, m)
    best = elliptic_objective(g, z, 0.014; compute_gradient = false)
    minimum_edge = best.edge
    step = 0.05
    # Sharpen the smooth minimum and retain the best true minimum width.
    for temperature in (0.014, 0.004, 0.001)
        current = elliptic_objective(g, z, temperature)
        for iteration in 1:12
            v = current.gradient
            magnitude = maximum(abs, g.U * (v - v') * g.V')
            iszero(magnitude) && break
            candidate = z + step * (v / magnitude)
            trial = elliptic_objective(g, candidate, temperature; compute_gradient = false)
            if trial.value > current.value
                z = candidate
                if trial.width > best.width && trial.edge >= minimum_edge
                    best = trial
                end
                current = elliptic_objective(g, z, temperature)
                step = min(0.06, 1.25step)
            else
                step *= 0.45
            end
        end
    end
    return best.X
end

function non_uniform_conformal_mapping_coordinates(FT, N, M, ::OptimizedEllipticSpacing)
    N == M && iseven(N) && N >= 8 || throw(ArgumentError("OptimizedEllipticSpacing requires an even square panel with at least 8 cells per side."))
    X = optimized_quadrant(N)
    # Odd indices denote faces, even indices centers. Keep both transverse staggerings.
    ξ = [FT(sign(i) * (1 - X[N + 1 - abs(i), N + 1 - abs(j)])) for i in -N:N, j in -N:N]
    faces = ξ[1:2:end, :]
    centers = ξ[2:2:end, :]
    return faces, permutedims(faces), centers, permutedims(centers)
end
