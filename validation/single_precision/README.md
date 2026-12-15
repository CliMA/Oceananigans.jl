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
The column test records both cases.

The target is Float32-only hardware, so every on-device computation must be Float32. The relevant
baseline is therefore the twin's Float32 member, which `twin_model` builds with
`Oceananigans.defaults.FloatType = Float32` (via `with_default_float_type`) together with a
Float32 grid, so closure, buoyancy, equation of state and Coriolis parameters are all Float32.
Every twin member is built the same way with its own float type.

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

The `σ` and slope rows are the values before the z-star metrics were reformulated, kept in
`baselines/before_stage_2/`. See [Z-star metrics](#z-star-metrics) for the current values.

## Column diffusion (`column_diffusion.jl`)

20 levels of 200 m, κ = 1e-5 m²/s, Δt = 3600 s, 200 000 steps, T = 1.5 + 0.05 cos(6π(k - ½)/20).
The rms true change (Float64) is 4.9e-3 K; Float64 matches the discrete exact solution to 4e-11 K.

| Closure parameters of the Float32 run | Float32 rms error / true change | Float32 column-mean drift |
|---|---|---|
| Float32 (`VerticalScalarDiffusivity(..., Float32; κ)`) | 6.19 | -2.97e-2 K |
| Float64 (default when only the grid is Float32) | 1.30 | -2.07e-3 K |

`QuasiAdamsBashforth2` and `SplitRungeKutta3` give bit-identical results (no explicit tendency).
These are the values without a round-off treatment, kept in `baselines/before_stage_3/`.
See [Round-off treatments](#round-off-treatments) for the values with one.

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
These are the values without a round-off treatment, kept in `baselines/before_stage_3/`.

## Twin experiment (`twin_experiment.jl`)

Baroclinic adjustment of a surface-intensified thermohaline front (adapted from
`examples/baroclinic_adjustment.jl`): 48 × 48 × 20, 1000 km × 1000 km × 4000 m, Periodic × Bounded,
β-plane at 45°S, `MutableVerticalDiscretization` (z-star), `SeawaterBuoyancy` + TEOS-10,
`SplitExplicitFreeSurface(substeps=40)`, WENO momentum and tracer advection, vertically implicit
`VerticalScalarDiffusivity(ν=1e-4, κ=1e-5)`, `QuasiAdamsBashforth2`, Δt = 20 min, 730 days, no
surface fluxes. Each Float64 ensemble member adds independent noise to the control's initial T,
of the same size as the seed noise: 0.04 K × randn × e^{z/1000 m}, with the member index as seed.
S is not perturbed. Diagnostics are compared as changes since t = 0.

Values at day 730. "Inside" is the fraction of output times (t > 0) at which Float32 lies inside
the envelope of the Float64 control and ensemble.

| Diagnostic | Float32 drift | Float64 drift | Ensemble std | Inside |
|---|---|---|---|---|
| Heat content | -3.8e20 J (-0.47%) | -2.9e11 J | 7.0e7 J | 0 |
| Salt content | -6.0e14 kg (-0.42%) | -5.1e5 kg | 8.2e1 kg | 0 |
| Mean sea level | -8.3e-8 m | -2.6e-16 m | 1.5e-16 m | 0 |
| Kinetic energy | +8.1e15 J | +2.4e15 J | 2.0e14 J | 0 |
| Mean T, levels 1 / 5 / 10 / 15 / 20 (bottom = 1) | -2.5e-3 / -2.1e-2 / -2.1e-2 / -3.3e-2 / -9.2e-2 K | -8.2e-4 / -1.5e-3 / -9.5e-4 / +1.0e-3 / -2.5e-2 K | 7.3e-5 / 1.4e-4 / 4.3e-4 / 8.1e-4 / 3.2e-3 K | 0 |
| Mean S, levels 1 / 5 / 10 / 15 / 20 | -3.4e-2 / -0.176 / -0.176 / -0.180 / +7.2e-3 g/kg | -1.6e-4 / -3.0e-4 / -3.7e-4 / -5.9e-4 / +6.9e-3 g/kg | 1.1e-5 / 2.1e-5 / 8.1e-5 / 1.6e-4 / 5.4e-4 g/kg | 0 |

Each member's heat and salt change by the same relative amount (-3.6e-12), so the envelope for
conserved totals stays at round-off even though the members start with different heat content.
Float32 lies outside the envelope for every diagnostic at every output time. Its heat and salt
losses grow linearly, about one ulp per step. Over 30 days the relative salt drift is -1.8e-4 with
the configuration above, and +2.3e-5 with no closure, with an explicit closure, or with the implicit
closure given Float64 parameters.

| Member | Wall time | Per step | Model size | Peak RSS |
|---|---|---|---|---|
| Float32 | 267 s | 5.1 ms | 6.2 MiB | 1261 MiB |
| Float64 control | 411 s | 7.8 ms | 12.4 MiB | 1250 MiB |
| Float64 members 1, 3, 4, 5 | 420 to 472 s | 8.0 to 9.0 ms | 12.4 MiB | 1131 to 1355 MiB |
| Float64 member 2 | 2734 s | 52 ms | 12.4 MiB | 1197 MiB |

Member 2 ran while the machine was loaded by other work; its wall time is not representative.
Peak RSS is dominated by the Julia runtime and compilation. Timings are single-threaded on an
Apple-silicon CPU.

## Z-star metrics

The grid stores the stretching perturbation `ε = η / h` at the four horizontal staggerings, with `σ = 1 + ε`.
The grid slopes are `δz|ᵣ = r δε + δη`, and tracers are stepped as
`cⁿ⁺¹ = cⁿ + (Δt G - (εⁿ⁺¹ - εⁿ) cⁿ) / σⁿ⁺¹`. Baselines from before this change are in
`baselines/before_stage_2/`.

```
julia --project=validation/single_precision validation/single_precision/cancellation_errors.jl
julia --project=validation/single_precision validation/single_precision/reference_pressure_gradient.jl
julia --project=validation/single_precision validation/single_precision/uniform_tracer.jl
```

Float32 errors, with the setups of the cancellation table above:

| Quantity | Before | After |
|---|---|---|
| Stretching perturbation, η in [-1, 1] m | 2.3e-4 (`σ - 1`) | 2.3e-8 (`εᶜᶜ`) to 4.7e-8 (`εᶠᶠ`) |
| Stretching perturbation, η in [-0.1, 0.1] m | 2.2e-3 (`σ - 1`) | 2.5e-8 (`εᶜᶜ`) to 4.6e-8 (`εᶠᶠ`) |
| `∂x_z…`, `∂y_z…` (14 functions) at r = -3000 m or -3100 m | 4.3% to 5.3% | 9.3e-7 to 1.9e-6 |

`σ - 1` recovered from the stored Float32 `σ` is still wrong by 1.9e-4, because `σ` is rounded to
eps(1) / 2; nothing in the code computes it. The slope error is the rounding of `ε` (one part in 2²⁴ of
`ε`) relative to the difference `δε`, here 6e-8 × η / δη with η / δη up to 32.

Horizontal pressure gradient with the re-centered TEOS-10 equation of state
(`reference_pressure_gradient.jl`, Float32 rms error relative to the rms Float64 gradient, x-direction;
y is alike):

| Sample | Before | After | Grid slope alone, before | after |
|---|---|---|---|---|
| Eddying (4000 m, 2 K, η 0.5 m) | 2.0e-5 | 5.5e-7 | 4.2e-3 | 2.2e-7 |
| Quiescent (4000 m, 0.02 K, η 0.05 m) | 2.1e-3 | 5.8e-7 | 4.2e-2 | 2.2e-7 |
| Quiescent deep (5500 m, 0.02 K, η 0.5 m) | 5.2e-3 | 9.6e-7 | 7.0e-3 | 2.2e-7 |

The reference pressure term alone went from 2.6e-3, 2.6e-2 and 4.3e-3 to 7e-8.

### Uniform tracers (`uniform_tracer.jl`)

32 × 32 × 10, 640 km × 640 km × 4000 m, Periodic × Bounded, split-explicit free surface with 30 substeps,
WENO tracer advection, Δt = 2 min, 2000 steps. A 1 m Gaussian bump of the free surface sloshes over a
3000 m ridge; the stretching perturbation at the bump ranges from -8e-5 to 2.2e-4. Largest departure of uniform
tracers T = 1.5 and S = 35 from uniform over the run, in units in the last place of each float type,
on the flat, grid-fitted and partial-cell grids:

| Time stepper | Float32 before (T; S) | Float32 after (T; S) | Float64 before (T; S) | Float64 after (T; S) |
|---|---|---|---|---|
| `SplitRungeKutta3` | 345 to 706; 85 to 111 | 0; 0 | 524 to 542; 91 to 96 | 0; 0 |
| `SSPRungeKutta3` | 1420 to 1460; 567 to 607 | 917 to 932; 322 to 338 | 1730 to 1750; 600 to 610 | 657 to 669; 302 to 310 |
| `QuasiAdamsBashforth2` | 464 to 1290; 352 to 939 | 456 to 1290; 336 to 940 | 2.5e11 to 6.9e11; 1.8e11 to 5.1e11 | unchanged |

`QuasiAdamsBashforth2` does not keep a uniform tracer uniform in either precision (5e-5 relative here),
because its free surface and tracer steps are not consistent; this is unrelated to round-off. The
`SSPRungeKutta3` stage blend `a cⁿ + b ĉ` is rounded to nearest at every stage and is not an increment
of the tracer, so a uniform tracer still random-walks in both precisions.

## Round-off treatments

The time steppers `QuasiAdamsBashforth2TimeStepper` and `SplitRungeKuttaTimeStepper` take a `rounding`
treatment from `Oceananigans.RoundingTreatments` for the tracer updates of `HydrostaticFreeSurfaceModel`:

```julia
using Oceananigans.RoundingTreatments
using Oceananigans.TimeSteppers: SplitRungeKuttaTimeStepper

timestepper = SplitRungeKuttaTimeStepper(rounding = Compensated())   # or StochasticRounding(seed = 0)
model = HydrostaticFreeSurfaceModel(grid; timestepper, ...)
```

With a treatment, the explicit increment `Δ` and the increment `δ` of the vertically implicit solve,
`A δ = (I - A) c★`, are added to the tracer as `c ⊕ Δ` and `c★ ⊕ δ`. `Compensated()` carries the rounding
error of each sum in one residual field per tracer; `StochasticRounding()` rounds each sum up or down so
that it is exact in expectation. `RoundToNearest()` adds the same increments with plain sums. The default,
`rounding = nothing`, is bit-identical to the time steppers before this change. The free surface and the
velocities are not treated.

```
julia --project=validation/single_precision validation/single_precision/column_diffusion.jl
julia --project=validation/single_precision validation/single_precision/slow_trend.jl
```

Both scripts run every treatment in Float32 against a Float64 reference with `rounding = nothing`.
Stochastic rounding is run with both of its summations: `TwoSum`, which computes in Float32 only (the
default on GPUs), and `WidenedSum`, which computes the sum in Float64 (the default on CPUs).

Column diffusion, with Float32 closure parameters (rms true change 4.9e-3 K):

| `rounding` | Float32 rms error / true change | Float32 column-mean drift |
|---|---|---|
| `nothing` | 6.19 | -2.97e-2 K |
| `RoundToNearest()` | 1.00 | 0 |
| `Compensated()` | 1.3e-5 | 0 |
| `StochasticRounding`, `TwoSum` | 2.1e-3 (`QuasiAdamsBashforth2`), 2.9e-3 (`SplitRungeKutta3`) | -1.8e-6 K, +3.0e-6 K |
| `StochasticRounding`, `WidenedSum` | 3.2e-3, 3.3e-3 | +5.3e-6 K, -6.2e-7 K |

`nothing`, `RoundToNearest()` and `Compensated()` give the same values with both time steppers. With
`RoundToNearest()` the solve no longer drifts but every increment is below half a unit in the last place
of the temperature, so the column does not change at all. Stochastic rounding leaves a random walk of
about one unit in the last place per √step in each cell (1.2e-7 K × √(0.2 × 200 000) ≈ 2e-5 K here), which
is unbiased and averages down over cells.

Slow trend, Float32 result in K/century (Float64 recovers every trend to 1e-6):

| Trend | T₀ | Time stepper | `nothing` | `RoundToNearest()` | `Compensated()` | Stochastic, `TwoSum` | Stochastic, `WidenedSum` |
|---|---|---|---|---|---|---|---|
| 0.04 | 1.5 °C | `QuasiAdamsBashforth2` | 0 | 0 | 0.04000 | 0.04004 | 0.04000 |
| 0.1 | 1.5 °C | `QuasiAdamsBashforth2` | 0.1045 | 0.1045 | 0.10000 | 0.10000 | 0.10000 |
| 0.04 | 1.5 °C | `SplitRungeKutta3` | 0 | 0 | 0.04000 | 0.04000 | 0.03998 |
| 0.1 | 1.5 °C | `SplitRungeKutta3` | 0.1045 | 0.1045 | 0.10000 | 0.10002 | 0.10002 |
| 0.04 | 1.5 °C | `QuasiAdamsBashforth2`, implicit diffusion | 0 | 0 | 0.04000 | 0.04004 | 0.04000 |
| 0.1 | 1.5 °C | `QuasiAdamsBashforth2`, implicit diffusion | 0.1045 | 0.1045 | 0.10000 | 0.10000 | 0.10000 |
| 0.04 | 1.5 °C | `SplitRungeKutta3`, implicit diffusion | 0 | 0 | 0.04000 | 0.04000 | 0.03998 |
| 0.04 | 3.5 °C | `QuasiAdamsBashforth2` | 0 | 0 | 0.04000 | 0.04001 | 0.04001 |
| 0.1 | 3.5 °C | `QuasiAdamsBashforth2` | 0 | 0 | 0.10000 | 0.10010 | 0.09991 |

The stochastic values are means over the four cells of the column, for one seed.
