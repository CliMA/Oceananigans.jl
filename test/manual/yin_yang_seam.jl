# What does the exchange between the panels of a sharded `YinYangGrid` send, and is it right?
#
# Both panels are global arrays, halos included, sharded over the same `px × py` virtual CPU devices. The halos of
# each panel are interpolated from the other one with the tables of the grid, for a scalar at cell centers. The script
# lists the collectives of the partitioned program and compares the values with `fill_halo_regions!`. The sizes are
# those of the results of the collectives on one device, not the volume that crosses the network.
#
#     julia --project test/manual/yin_yang_seam.jl <variant> <px> <py> [Nφ ...]
#
# - runtime:  gathers with the interpolation tables passed as replicated arrays
# - constant: the same gathers with the tables as compile-time constants
# - tiled:    each device interpolates from the donors it holds, then a sum over the devices completes the values
#
# Not part of the automated test suite.
variant, px, py = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3])
sizes = length(ARGS) > 3 ? parse.(Int, ARGS[4:end]) : [32, 64, 128]
ENV["XLA_FLAGS"] = "--xla_force_host_platform_device_count=$(px * py)"
using Reactant, Oceananigans, Printf
using Reactant: Ops, Sharding, TracedRArray
using Oceananigans.MultiRegion: YinYangGrid, yin_yang_interpolation
using Oceananigans.Utils: getregion
using Oceananigans.BoundaryConditions: fill_halo_regions!
Reactant.set_default_backend("cpu")
const mesh = Sharding.Mesh(reshape(collect(0:px*py-1), px, py), (:x, :y))
sharded(a) = Reactant.to_rarray(a; sharding = Sharding.NamedSharding(mesh, (:x, :y, nothing)))
replicated(a) = Reactant.to_rarray(a; sharding = Sharding.Replicated(mesh))
traced(a::TracedRArray) = a
traced(a) = Ops.constant(a)

# (n, Nz) seam values from the donor array: Σ over the stencil points of weight × donor
function seam_values(d, idx, w)          # idx (m, 2), w (n, s²), m = n s²
    g = Ops.gather(d, traced(idx); offset_dims = [2], collapsed_slice_dims = [1, 2], operand_batching_dims = Int[],
                   start_indices_batching_dims = Int[], start_index_map = [1, 2], index_vector_dim = 2,
                   slice_sizes = [1, 1, size(d, 3)])
    g = reshape(g, size(w, 1), size(w, 2), size(d, 3))
    return dropdims(sum(g .* reshape(traced(w), size(w)..., 1); dims = 2); dims = 2)
end

# the same, with one lookup per device tile: tile (p, q) reads only the donors it holds, the others have weight zero
function tiled_seam_values(d, idx, w)    # idx (m, px, py, 2), w (n, s², px, py)
    nx, ny, Nz = size(d, 1) ÷ px, size(d, 2) ÷ py, size(d, 3)
    t = Ops.reshape(d, [nx, px, ny, py, Nz])
    g = Ops.gather(t, traced(idx); offset_dims = [4], collapsed_slice_dims = [1, 3], operand_batching_dims = [2, 4],
                   start_indices_batching_dims = [2, 3], start_index_map = [1, 3], index_vector_dim = 4,
                   slice_sizes = [1, 1, 1, 1, Nz])
    n, s² = size(w, 1), size(w, 2)
    g = reshape(g, n, s², px, py, Nz)
    ω = reshape(traced(w), n, s², px, py, 1)
    g = ifelse.(ω .!= 0, g, zero(eltype(g)))    # before multiplying: 0 × NaN is NaN
    return dropdims(sum(g .* ω; dims = (2, 3, 4)); dims = (2, 3, 4))
end

# `reshape` and `dropdims` return wrappers, and the operations of `Ops` need plain traced arrays
plain(a) = Reactant.TracedUtils.materialize_traced_array(a)
write_halo(c, vals, r) = plain(Ops.scatter_setindex(c, traced(r), plain(vec(vals))))
values(d, idx, w) = variant == "tiled" ? tiled_seam_values(d, idx, w) : seam_values(d, idx, w)
exchange(yin, yang, idx, w, r) = (write_halo(yin, values(yang, idx, w), r), write_halo(yang, values(yin, idx, w), r))

const type_bytes = Dict("f64" => 8, "f32" => 4, "s64" => 8, "s32" => 4, "u32" => 4, "pred" => 1)
function report(hlo, field_bytes)
    total = 0
    for line in split(hlo, '\n')
        m = match(r"= (.*?) (all-gather|all-reduce|collective-permute|all-to-all|reduce-scatter|collective-broadcast)(-start)?\(", line)
        isnothing(m) && continue
        b = sum(type_bytes[t[1]] * prod(parse.(Int, split(t[2], ',', keepempty = false)); init = 1)
                for t in eachmatch(r"(f64|f32|s64|s32|u32|pred)\[([\d,]*)\]", m[1]); init = 0)
        total += b
        @printf("  COLLECTIVE %-20s %-60s %.3f MB\n", m[2], first(m[1], 60), b / 1e6)
    end
    @printf("  TOTAL %.3f MB per device ; one panel's field is %.3f MB ; ratio %.4f\n", total / 1e6, field_bytes / 1e6, total / field_bytes)
end

for Nφ in sizes
    grid = YinYangGrid(CPU(); size = (3Nφ, Nφ, 10), z = (-1000, 0), halo = (5, 5, 4), overlap = 3, stencil_width = 2)
    c = CenterField(grid); set!(c, (λ, φ, z) -> cosd(φ) * sind(2λ) + z / 1000)
    data(r) = parent(getregion(c.data, r))
    d₀ = [copy(data(r)) for r in 1:2]
    fill_halo_regions!(c); reference = [copy(data(r)) for r in 1:2]
    table = yin_yang_interpolation(grid).center_center
    s, n, Nz = size(table.weights.x, 2), length(table), size(d₀[1], 3)
    I = [table.donors.i[m] + a - 1 + 5 for m in 1:n, a in 1:s, b in 1:s]
    J = [table.donors.j[m] + b - 1 + 5 for m in 1:n, a in 1:s, b in 1:s]
    W = reshape([table.weights.x[m, a] * table.weights.y[m, b] for m in 1:n, a in 1:s, b in 1:s], n, s^2)
    nx, ny = size(d₀[1], 1) ÷ px, size(d₀[1], 2) ÷ py
    @assert nx * px == size(d₀[1], 1) && ny * py == size(d₀[1], 2)
    if variant == "tiled"
        idx = Int64[clamp((ℓ == 1 ? vec(I)[m] - (p - 1) * nx : vec(J)[m] - (q - 1) * ny), 1, ℓ == 1 ? nx : ny)
                    for m in 1:length(I), p in 1:px, q in 1:py, ℓ in 1:2]
        w = [(cld(reshape(I, n, :)[m, a], nx) == p && cld(reshape(J, n, :)[m, a], ny) == q) * W[m, a]
             for m in 1:n, a in 1:s^2, p in 1:px, q in 1:py]
    else
        idx, w = Int64[vec(I) vec(J)], W
    end
    r = Int64[ℓ == 1 ? table.receivers.i[m] + 5 : ℓ == 2 ? table.receivers.j[m] + 5 : k
              for (m, k) in vec([(m, k) for m in 1:n, k in 1:Nz]), ℓ in 1:3]
    yin, yang = sharded.(d₀)
    if variant == "runtime"
        f = exchange; args = (yin, yang, replicated(idx), replicated(w), replicated(r))
    else
        f = (a, b) -> exchange(a, b, idx, w, r); args = (yin, yang)
    end
    @printf("CASE %s mesh %dx%d Nφ %d array %s receivers %d stencil %d\n", variant, px, py, Nφ, size(d₀[1]), n, s)
    hlo = string(@code_xla f(args...))
    report(hlo, sizeof(d₀[1]))
    compiled = @compile f(args...)
    out = compiled(args...)
    H = 5; keep = (:, :, 5:Nz-4)     # interior levels; the native fill also sets the vertical halos first
    err = maximum(maximum(abs, Array(out[q])[keep...] .- reference[q][keep...]) for q in 1:2)
    changed = maximum(maximum(abs, d₀[q][keep...] .- reference[q][keep...]) for q in 1:2)
    @printf("  ERROR against the native fill %.2e (the fill changed values by up to %.2e) %s\n", err, changed, err < 1e-12 ? "PASS" : "FAIL")
    flush(stdout)
end
