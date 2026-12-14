# Single-precision baselines

Float32 versus Float64 baselines for `HydrostaticFreeSurfaceModel` with z-star coordinates, TEOS-10
and a split-explicit free surface, measured on Oceananigans v0.120.0 (`bfd9a43`) with
SeawaterPolynomials v0.3.11. Nothing in `src/` is changed.

```
julia --project=validation/single_precision -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=validation/single_precision validation/single_precision/cancellation_errors.jl
julia --project=validation/single_precision validation/single_precision/column_diffusion.jl
julia --project=validation/single_precision validation/single_precision/slow_trend.jl
julia --project=validation/single_precision validation/single_precision/twin_experiment.jl
```

Each script writes `baselines/<name>.toml`. Twin members write their full diagnostics to
`output/twin_experiment/` (not committed).

## Float precision of model parameters

`RectilinearGrid(Float32; ...)` alone does not make a Float32 model. Closures, `SeawaterBuoyancy`
(and its equation of state) and Coriolis store their parameters in `Oceananigans.defaults.FloatType`,
Float64 by default, so for example a Float64 `κ` makes the vertically implicit solve form its
coefficients and run the elimination in Float64, with only the stored result rounded to Float32.
The column test records both cases. The twin experiment builds every member with
`Oceananigans.defaults.FloatType` set to the member's float type.

## Cancellation (`cancellation_errors.jl`)

Float32 and Float64 receive identical Float32-representable inputs.

| Quantity | Setup | Float32 error |
|---|---|---|
| TEOS-10 `ρ′`, absolute | 10⁵ samples, T ∈ [0, 4] °C, Sᴬ ∈ [34.6, 35] g/kg, Z ∈ [-5000, -1000] m | rms 2.0e-4, mean -1.5e-4, max 6.0e-4 kg/m³ |
| TEOS-10 `ρ′`, 0.01 K contrast | same samples | 4.4% rms relative (median 3.1%) |
| TEOS-10 `ρ′`, 0.01 K contrast | T ∈ [-2, 30], Sᴬ ∈ [30, 38], Z ∈ [-5500, 0] | 2.3% rms relative |
| `σ - 1`, `σ = (h + η)/h` | h = 4000 m, η uniform in [-1, 1] m | 2.3e-4 rms relative (σᶜᶜ; faces alike) |
| `σ - 1` | h = 4000 m, η uniform in [-0.1, 0.1] m | 2.2e-3 rms relative |
| `∂x_z…`, `∂y_z…` (14 functions) | Δx = 10 km, h = 4000 m, η slope 1e-6, r = -3000 m (faces) or -3100 m (centers) | 4.3% to 5.3% rms relative |

## Column diffusion (`column_diffusion.jl`)

20 levels of 200 m, κ = 1e-5 m²/s, Δt = 3600 s, 200 000 steps, T = 1.5 + 0.05 cos(6π(k - ½)/20).
The rms true change (Float64) is 4.9e-3 K; Float64 matches the discrete exact solution to 4e-11 K.

| Closure parameters of the Float32 run | Float32 rms error / true change | Float32 column-mean drift |
|---|---|---|
| Float32 (`VerticalScalarDiffusivity(..., Float32; κ)`) | 6.19 | -2.97e-2 K |
| Float64 (default when only the grid is Float32) | 1.30 | -2.07e-3 K |

`QuasiAdamsBashforth2` and `SplitRungeKutta3` give bit-identical results (no explicit tendency).

## Slow trend (`slow_trend.jl`)

Uniform tracer, constant forcing, Δt = 1 hour, one century (876 600 steps). Float64 recovers every
trend to 1e-6.

| Trend | T₀ | Float32 result |
|---|---|---|
| 0.04 K/century | 1.5 °C | 0 |
| 0.1 K/century | 1.5 °C | 0.1045 K/century |
| 0.04 K/century | 3.5 °C | 0 |
| 0.1 K/century | 3.5 °C | 0 |

Identical for `QuasiAdamsBashforth2`, `SplitRungeKutta3`, and with Float32 vertically implicit diffusion.

## Twin experiment (`twin_experiment.jl`)

Baroclinic adjustment of a surface-intensified thermohaline front (adapted from
`examples/baroclinic_adjustment.jl`): 48 × 48 × 20, 1000 km × 1000 km × 4000 m, Periodic × Bounded,
β-plane at 45°S, `MutableVerticalDiscretization` (z-star), `SeawaterBuoyancy` + TEOS-10,
`SplitExplicitFreeSurface(substeps=40)`, WENO momentum and tracer advection, vertically implicit
`VerticalScalarDiffusivity(ν=1e-4, κ=1e-5)`, `QuasiAdamsBashforth2`, Δt = 20 min, 730 days, no
surface fluxes. The Float64 ensemble perturbs T and S by a uniform relative factor of at most
eps(Float32)/2, the size of rounding the initial state to Float32. Diagnostics are compared as
changes since t = 0.

Values at day 730:

| Diagnostic | Float32 drift | Float64 drift | Ensemble std |
|---|---|---|---|
| Heat content | -3.8e20 J (-0.47%) | -2.9e11 J | 4.6e7 J |
| Salt content | -6.0e14 kg (-0.42%) | -5.1e5 kg | 1.0e2 kg |
| Mean sea level | -8.3e-8 m | -2.6e-16 m | 1.5e-16 m |
| Kinetic energy | +8.1e15 J | +2.4e15 J | 7.8e11 J |
| Mean T, level 5 / 10 / 20 (bottom = 1) | -2.1e-2 / -2.1e-2 / -9.2e-2 K | -1.5e-3 / -9.5e-4 / -2.5e-2 K | 4.7e-7 / 1.5e-6 / 1.8e-5 K |
| Mean S, level 5 / 10 / 20 | -0.176 / -0.176 / +7.2e-3 g/kg | -3.0e-4 / -3.7e-4 / +6.9e-3 g/kg | 8.2e-8 / 1.9e-7 / 3.4e-6 g/kg |

Float32 lies outside the Float64 ensemble envelope for every diagnostic at every output time.
Its heat and salt losses grow linearly, about one ulp per step. Over 30 days the relative salt
drift is -1.8e-4 with the configuration above, and +2.3e-5 with no closure, with an explicit closure,
or with the implicit closure given Float64 parameters.

| Member | Wall time | Per step | Model size | Peak RSS |
|---|---|---|---|---|
| Float32 | 267 s | 5.1 ms | 6.2 MiB | 1261 MiB |
| Float64 (control and 5 members) | 411 to 420 s | 7.8 to 8.0 ms | 12.4 MiB | 1094 to 1268 MiB |

Peak RSS is dominated by the Julia runtime and compilation. Timings are single-threaded on an
Apple-silicon CPU.
