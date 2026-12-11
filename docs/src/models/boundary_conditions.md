# [Boundary conditions](@id model_step_bcs)

Boundary conditions are intimately related to the grid topology, and only
need to be considered in directions with `Closed` or `Open` sides (such as `Bounded`) or across immersed boundaries.
In `Bounded` directions, tracer and momentum fluxes are conservative or "zero flux"
by default. Non-default boundary conditions are therefore required to specify non-zero fluxes
of tracers and momentum across `Bounded` directions, and across immersed boundaries
when using `ImmersedBoundaryGrid`.

See [Numerical implementation of boundary conditions](@ref numerical_bcs) for more details.

### Example: no-slip conditions on every boundary

```@meta
DocTestSetup = quote
   using Oceananigans

   using Random
   Random.seed!(1234)
end
```

```jldoctest bcsintro
julia> using Oceananigans

julia> grid = RectilinearGrid(size=(16, 16, 16), x=(0, 2π), y=(0, 1), z=(0, 1), topology=(Periodic, Bounded, Bounded))
16×16×16 RectilinearGrid{Float64, Periodic, Bounded, Bounded} on CPU with 3×3×3 halo
├── Periodic x ∈ [0.0, 6.28319) regularly spaced with Δx=0.392699
├── Bounded  y ∈ [0.0, 1.0]     regularly spaced with Δy=0.0625
└── Bounded  z ∈ [0.0, 1.0]     regularly spaced with Δz=0.0625

julia> no_slip_bc = ValueBoundaryCondition(0)
ValueBoundaryCondition: 0
```

A "no-slip" [`BoundaryCondition`](@ref) specifies that velocity components tangential to `Bounded`
directions decay to `0` at the boundary, leading to a viscous loss of momentum.

```jldoctest bcsintro
julia> no_slip_field_bcs = FieldBoundaryConditions(no_slip_bc);

julia> model = NonhydrostaticModel(grid; boundary_conditions=(u=no_slip_field_bcs, v=no_slip_field_bcs, w=no_slip_field_bcs))
NonhydrostaticModel{CPU, RectilinearGrid}(time = 0 seconds, iteration = 0)
├── grid: 16×16×16 RectilinearGrid{Float64, Periodic, Bounded, Bounded} on CPU with 3×3×3 halo
├── timestepper: RungeKutta3TimeStepper
├── advection scheme:
│   └── momentum: Centered(order=2)
├── tracers: ()
├── closure: Nothing
├── buoyancy: Nothing
└── coriolis: Nothing

julia> model.velocities.u.boundary_conditions
Oceananigans.FieldBoundaryConditions, with boundary conditions
├── west: PeriodicBoundaryCondition
├── east: PeriodicBoundaryCondition
├── south: ValueBoundaryCondition: 0.0
├── north: ValueBoundaryCondition: 0.0
├── bottom: ValueBoundaryCondition: 0.0
├── top: ValueBoundaryCondition: 0.0
└── immersed: Nothing
```

Boundary conditions are passed to `FieldBoundaryCondition` to build boundary conditions for each
field individually, and then onto the model constructor (here `NonhydrotaticModel`) via the
keyword argument `boundary_conditions`.
The model constructor then "interprets" the input and builds appropriate boundary conditions
for the grid `topology`, given the user-specified `no_slip` default boundary condition for `Bounded`
directions. In the above example, note that the `west` and `east` boundary conditions are `PeriodicBoundaryCondition`
because the `x`-topology of the grid is `Periodic`.

### Example: specifying boundary conditions on individual boundaries

To specify no-slip boundary conditions on every `Bounded` direction _except_
the surface, we write

```jldoctest bcsintro
julia> free_slip_surface_bcs = FieldBoundaryConditions(no_slip_bc, top=FluxBoundaryCondition(nothing));

julia> boundary_conditions = (u=free_slip_surface_bcs, v=free_slip_surface_bcs, w=no_slip_field_bcs);

julia> model = NonhydrostaticModel(grid; boundary_conditions);

julia> model.velocities.u.boundary_conditions
Oceananigans.FieldBoundaryConditions, with boundary conditions
├── west: PeriodicBoundaryCondition
├── east: PeriodicBoundaryCondition
├── south: ValueBoundaryCondition: 0.0
├── north: ValueBoundaryCondition: 0.0
├── bottom: ValueBoundaryCondition: 0.0
├── top: FluxBoundaryCondition: nothing
└── immersed: Nothing

julia> model.velocities.v.boundary_conditions
Oceananigans.FieldBoundaryConditions, with boundary conditions
├── west: PeriodicBoundaryCondition
├── east: PeriodicBoundaryCondition
├── south: NormalFlowBoundaryCondition{Nothing}: nothing
├── north: NormalFlowBoundaryCondition{Nothing}: nothing
├── bottom: ValueBoundaryCondition: 0.0
├── top: FluxBoundaryCondition: nothing
└── immersed: Nothing
```

Now both `u` and `v` have `FluxBoundaryCondition(nothing)` at the `top` boundary, which is `Oceananigans` lingo
for "no-flux boundary condition".

## Boundary condition classifications

There are three primary boundary condition classifications:

1. `FluxBoundaryCondition` specifies fluxes directly.

   Some applications of `FluxBoundaryCondition` are:
     * surface momentum fluxes due to wind, or "wind stress";
     * linear or quadratic bottom drag;
     * surface temperature fluxes due to heating or cooling;
     * surface salinity fluxes due to precipitation and evaporation;
     * relaxation boundary conditions that restores a field to some boundary distribution
       over a given time-scale.

2. `ValueBoundaryCondition` (Dirichlet) specifies the value of a field on
   the given boundary, which when used in combination with a turbulence closure
   results in a flux across the boundary.

   _Note_: Do not use `ValueBoundaryCondition` on a wall-normal velocity component
   (see the note below about `ImpenetrableBoundaryCondition`).

   Some applications of `ValueBoundaryCondition` are:
     * no-slip boundary condition for wall-tangential velocity components via `ValueBoundaryCondition(0)`;
     * surface temperature distribution, where heat fluxes in and out of the domain
       at a rate controlled by the near-surface temperature gradient and the temperature diffusivity;
     * constant velocity tangential to a boundary as in a driven-cavity flow (for example),
       where the top boundary is moving. Momentum will flux into the domain do the difference
       between the top boundary velocity and the interior velocity, and the prescribed viscosity.

3. `GradientBoundaryCondition` (Neumann) specifies the gradient of a field on a boundary.
   For example, if there is a known `diffusivity`, we can express `FluxBoundaryCondition(flux)`
   using `GradientBoundaryCondition(-flux / diffusivity)` (aka "Neumann" boundary condition).

In addition to these primary boundary conditions, `ImpenetrableBoundaryCondition` applies to velocity
components in wall-normal directions.

!!! warn "`ImpenetrableBoundaryCondition`"
    `ImpenetrableBoundaryCondition` is internally enforced for fields created inside the model constructor.
    As a result, `ImpenetrableBoundaryCondition` is only used for _additional_ velocity components
    that are not evolved by a model, such as a velocity component used for [`AdvectiveForcing`](@ref).

Finally, note that `Periodic` boundary conditions are internally enforced for `Periodic` directions,
and `DefaultBoundaryCondition`s may exist before boundary conditions are "materialized" by a model.

## Default boundary conditions

The default boundary condition in `Bounded` directions is no-flux, or `FluxBoundaryCondition(nothing)`.
The default boundary condition can be changed by passing a positional argument to `FieldBoundaryConditions`,
as in

```jldoctest
julia> no_slip_bc = ValueBoundaryCondition(0)
ValueBoundaryCondition: 0

julia> free_slip_surface_bcs = FieldBoundaryConditions(no_slip_bc, top=FluxBoundaryCondition(nothing))
Oceananigans.FieldBoundaryConditions, with boundary conditions
├── west: DefaultBoundaryCondition (ValueBoundaryCondition: 0)
├── east: DefaultBoundaryCondition (ValueBoundaryCondition: 0)
├── south: DefaultBoundaryCondition (ValueBoundaryCondition: 0)
├── north: DefaultBoundaryCondition (ValueBoundaryCondition: 0)
├── bottom: DefaultBoundaryCondition (ValueBoundaryCondition: 0)
├── top: FluxBoundaryCondition: nothing
└── immersed: DefaultBoundaryCondition (ValueBoundaryCondition: 0)
```

## Boundary condition structures

Oceananigans uses a hierarchical structure to express boundary conditions:

1. Each boundary of each field has one [`BoundaryCondition`](@ref)
2. Each field has seven [`BoundaryCondition`](@ref)s (`west`, `east`, `south`, `north`, `bottom`, `top`,
   and `immersed`)
1. A set of `FieldBoundaryConditions`, up to one for each field, are grouped into a `NamedTuple` and passed
   to the model constructor.

## Specifying boundary conditions for a model

Boundary conditions are defined at model construction time by passing a `NamedTuple` of `FieldBoundaryConditions`
specifying non-default boundary conditions for fields such as velocities and tracers.

Fields for which boundary conditions are not specified are assigned a default boundary conditions.

A few illustrations are provided below. See the examples for
further illustrations of boundary condition specification.

## Creating individual boundary conditions with `BoundaryCondition`

Boundary conditions may be specified with constants, functions, or arrays.
In this section we illustrate usage of the different [`BoundaryCondition`](@ref) constructors.

### 1. Constant `Value` (Dirichlet) boundary condition

```jldoctest bcs
julia> constant_T_bc = ValueBoundaryCondition(20)
ValueBoundaryCondition: 20
```

A constant [`Value`](@ref) boundary condition can be used to specify constant tracer (such as temperature),
or a constant _tangential_ velocity component at a boundary. Note that boundary conditions on the
_normal_ velocity component must use the [`NormalFlow`](@ref) boundary condition type (constructed
via `NormalFlowBoundaryCondition`). A [`Value`](@ref) condition may also carry a matching `scheme` (e.g.
`ValueBoundaryCondition(c; scheme=PerturbationAdvection())`) to radiate a tracer across an open boundary.

Finally, note that `ValueBoundaryCondition(condition)` is an alias for `BoundaryCondition(Value, condition)`.

### 2. Constant `Flux` boundary condition

```jldoctest
julia> ρ₀ = 1027;  # Reference density [kg/m³]

julia> τₓ = 0.08;  # Wind stress [N/m²]

julia> wind_stress_bc = FluxBoundaryCondition(-τₓ/ρ₀)
FluxBoundaryCondition: -7.78968e-5
```

A constant [`Flux`](@ref) boundary condition can be imposed on tracers and tangential velocity components
that can be used, for example, to specify cooling, heating, evaporation, or wind stress at the ocean surface.

!!! info "The flux convention in Oceananigans"
    `Oceananigans` uses the convention that positive fluxes produce transport in the
    _positive_ direction (east, north, and up for ``x``, ``y``, ``z``).
    This means, for example, that a _negative_ flux of momentum or velocity at a _top_
    boundary, such as in the above example, produces currents in the _positive_ direction,
    because it prescribes a downwards flux of momentum into the domain from the top.
    Likewise, a _positive_ temperature flux at the top boundary
    causes _cooling_, because it transports heat _upwards_, out of the domain.
    Conversely, a positive flux at a _bottom_ boundary acts to increase the interior
    values of a quantity.

### 3. Implicit `Flux` boundary condition

A flux that depends on the boundary-cell value of its field, like a bottom drag or a surface relaxation, limits
the time step when integrated explicitly: with ``J = \lambda \phi_b`` the explicit step is unstable for
``\lambda \Delta t / \Delta z > 2`` in the boundary-adjacent cell. Passing [`IMEXTimeDiscretization`](@ref)
to [`FluxBoundaryCondition`](@ref) integrates the part of the flux that is linear in ``\phi_b`` with the vertical
tridiagonal solver instead, which the model builds automatically:

```jldoctest
julia> @inline linear_drag(i, j, grid, clock, fields, r) = @inbounds r * fields.u[i, j, grid.Nz];

julia> drag_bc = IMEXFluxBoundaryCondition(linear_drag; discrete_form=true, parameters=1e-3)
IMEXFluxBoundaryCondition: DiscreteBoundaryFunction linear_drag with parameters 0.001
```

[`IMEXFluxBoundaryCondition`](@ref)`(flux; kwargs...)` is shorthand for
`FluxBoundaryCondition(flux; time_discretization=IMEXTimeDiscretization(), kwargs...)`.

Any flux condition, whether a number, an array, a `Field`, or a function, may be integrated this way. The flux is
split at the boundary cell into ``J \approx F_e + \lambda \phi_b`` by the Patankar rule, ``\lambda = J / \phi_b``,
keeping only the part of ``\lambda`` that damps ``\phi_b``. A flux proportional to ``\phi_b`` is thereby fully
implicit, while a source, such as a wind stress, is integrated explicitly. Because the rule only sees the value
of the flux, it cannot tell a relaxation toward a nonzero target from a source. For such a flux, or whenever the
split is known, pass the explicit part as the flux and the linear coefficient to the discretization:

```jldoctest
julia> c★, k = 20.0, 1e-4;  # relaxation target and rate

julia> relaxation_bc = IMEXFluxBoundaryCondition(-k * c★, k)
IMEXFluxBoundaryCondition: -0.002 + 0.0001 φᵦ
```

which represents ``J = k (c_b - c^\star)``.
An implicit flux is supported only on the `bottom` and `top` boundaries and on the `bottom` and `top` facets of
an [`ImmersedBoundaryCondition`](@ref). See also [`BulkDrag`](@ref), whose drag is split exactly rather than
by the Patankar rule.

### 4. Spatially- and temporally-varying flux

Boundary conditions may be specified by functions,

```jldoctest
julia> @inline surface_flux(x, y, t) = cos(2π * x) * cos(t);

julia> top_tracer_bc = FluxBoundaryCondition(surface_flux)
FluxBoundaryCondition: ContinuousBoundaryFunction surface_flux at (Nothing, Nothing, Nothing)
```

!!! info "Boundary condition functions"
    By default, a function boundary condition is called with the signature
    ```julia
    f(ξ, η, t)
    ```
    where `t` is time and `ξ, η` are spatial coordinates that vary along the boundary:
    * `f(y, z, t)` on `x`-boundaries;
    * `f(x, z, t)` on `y`-boundaries;
    * `f(x, y, t)` on `z`-boundaries.
    Alternative function signatures are specified by keyword arguments to
    `BoundaryCondition`, as illustrated in subsequent examples.

### 5. Spatially- and temporally-varying flux with parameters

Boundary condition functions may be 'parameterized',

```jldoctest
julia> @inline wind_stress(x, y, t, p) = - p.τ * cos(p.k * x) * cos(p.ω * t); # function with parameters

julia> top_u_bc = FluxBoundaryCondition(wind_stress, parameters=(k=4π, ω=3.0, τ=1e-4))
FluxBoundaryCondition: ContinuousBoundaryFunction wind_stress at (Nothing, Nothing, Nothing)
```

!!! info "Boundary condition functions with parameters"
    The keyword argument `parameters` above specifies that `wind_stress` is called
    with the signature `wind_stress(x, y, t, parameters)`. In principle, `parameters` is arbitrary.
    However, relatively simple objects such as floating point numbers or `NamedTuple`s must be used
    when running on the GPU.

### 6. 'Field-dependent' boundary conditions

Boundary conditions may also depend on model fields. For example, a linear drag boundary condition
is implemented with

```jldoctest
julia> @inline linear_drag(x, y, t, u) = - 0.2 * u
linear_drag (generic function with 1 method)

julia> u_bottom_bc = FluxBoundaryCondition(linear_drag, field_dependencies=:u)
FluxBoundaryCondition: ContinuousBoundaryFunction linear_drag at (Nothing, Nothing, Nothing)
```

`field_dependencies` specifies the name of the dependent fields either with a `Symbol` or `Tuple` of `Symbol`s.

### 7. 'Field-dependent' boundary conditions with parameters

When boundary conditions depends on fields _and_ parameters, their functions take the form

```jldoctest
julia> @inline quadratic_drag(x, y, t, u, v, drag_coeff) = - drag_coeff * u * sqrt(u^2 + v^2)
quadratic_drag (generic function with 1 method)

julia> u_bottom_bc = FluxBoundaryCondition(quadratic_drag, field_dependencies=(:u, :v), parameters=1e-3)
FluxBoundaryCondition: ContinuousBoundaryFunction quadratic_drag at (Nothing, Nothing, Nothing)
```

Put differently, `ξ, η, t` come first in the function signature, followed by field dependencies,
followed by `parameters` is `!isnothing(parameters)`.

### 8. Discrete-form boundary condition with parameters

Discrete field data may also be accessed directly from boundary condition functions
using the `discrete_form`. For example:

```jldoctest
@inline filtered_drag(i, j, grid, clock, model_fields) =
    @inbounds - 0.05 * (model_fields.u[i-1, j, 1] + 2 * model_fields.u[i, j, 1] + model_fields.u[i-1, j, 1])

u_bottom_bc = FluxBoundaryCondition(filtered_drag, discrete_form=true)

# output
FluxBoundaryCondition: DiscreteBoundaryFunction with filtered_drag
```

!!! info "The 'discrete form' for boundary condition functions"
    The argument `discrete_form=true` indicates to [`BoundaryCondition`](@ref) that `filtered_drag`
    uses the 'discrete form'. Boundary condition functions that use the 'discrete form'
    are called with the signature
    ```julia
    f(i, j, grid, clock, model_fields)
    ```
    where `i, j` are grid indices that vary along the boundary, `grid` is `model.grid`,
    `clock` is the `model.clock`, and `model_fields` is a `NamedTuple`
    containing `u, v, w` and the fields in `model.tracers`.
    The signature is similar for ``x`` and ``y`` boundary conditions expect that `i, j` is replaced
    with `j, k` and `i, k` respectively.

### 9. Discrete-form boundary condition with parameters

```jldoctest
julia> Cd = 0.2; # drag coefficient

julia> @inline linear_drag(i, j, grid, clock, model_fields, Cd) = @inbounds - Cd * model_fields.u[i, j, 1];

julia> u_bottom_bc = FluxBoundaryCondition(linear_drag, discrete_form=true, parameters=Cd)
FluxBoundaryCondition: DiscreteBoundaryFunction linear_drag with parameters 0.2
```

!!! info "Inlining and avoiding bounds-checking in boundary condition functions"
    Boundary condition functions should be decorated with `@inline` when running on CPUs for performance reasons.
    On the GPU, all functions are force-inlined by default.
    In addition, the annotation `@inbounds` should be used when accessing the elements of an array
    in a boundary condition function (such as `model_fields.u[i, j, 1]` in the above example).
    Using `@inbounds` will avoid a relatively expensive check that the index `i, j, 1` is 'in bounds'.

### 10. A random, spatially-varying, constant-in-time temperature flux specified by an array

```jldoctest
julia> Nx = Ny = 16;  # Number of grid points.

julia> Q = randn(Nx, Ny); # temperature flux

julia> white_noise_T_bc = FluxBoundaryCondition(Q)
FluxBoundaryCondition: 16×16 Matrix{Float64}
```

When running on the GPU, `Q` must be converted to a `CuArray`.

A `Field` can be used in the same way, which is convenient when the boundary values are computed
from other fields. The field may be _reduced_ along the boundary-normal direction (for example a
`Field{Center, Center, Nothing}` for a bottom or top boundary condition) or _windowed_ to a single
plane along it with `indices`, in which case it is evaluated at its own plane; a field that is
neither is windowed, when the boundary conditions are regularized (by [`FieldBoundaryConditions`](@ref)
called with a grid and a location, or by the model constructor), to its plane on (`Face`) or adjacent
to (`Center`) the boundary. For instance, a top gradient boundary condition on the pressure `p` given
by the density `ρ` at the top of the domain, which is refreshed by `compute!` whenever `ρ` changes:

```jldoctest
julia> grid = RectilinearGrid(size=(4, 4, 8), extent=(1, 1, 1));

julia> ρ = CenterField(grid);

julia> ∂z_p = Field(-9.81 * ρ, indices=(:, :, grid.Nz));

julia> p_top_bc = GradientBoundaryCondition(∂z_p)
GradientBoundaryCondition: 4×4×1 Field{Center, Center, Center} on RectilinearGrid on CPU
```

### 11. Open boundary condition with matching scheme

As discussed in [the numerical description of open boundary conditions](@ref numerical_bcs) it is often necessary to specify a matching scheme
on open boundaries to approximate the behavior of the boundary nodes given the interior state
and specified external conditions. For example if we want to specify an outflowing boundary
with a mean velocity ``U=1`` and damp the exiting flow to this speed we can setup a
[`PerturbationAdvection`](@ref) open boundary:

```jldoctest
julia> scheme = PerturbationAdvection(; outflow_timescale=10, inflow_timescale=1)
PerturbationAdvection{Float64}
├── inflow_timescale: 1.0
├── outflow_timescale: 10.0
├── gravity_wave_speed: 0.0
├── density: nothing
└── target_transport: nothing

julia> open_boundary = NormalFlowBoundaryCondition(1; scheme)
NormalFlowBoundaryCondition{PerturbationAdvection{Float64, Nothing, Nothing, Nothing}}: 1
```

The boundary value and timescales need to be carefully chosen to allow information to enter/
exit the domain in each specific problem. Open boundary conditions are set on `Open` sides, for example on a grid with
`topology = (Open, Periodic, Bounded)`, or `((Closed, Open), Periodic, Bounded)` for a domain open only on the east.
On an `Open` side the boundary-normal velocity needs an open boundary condition, while other fields default to a
zero-gradient exterior state.

### 12. Open boundary condition with a target transport

A [`PerturbationAdvection`](@ref) or [`NormalRadiation`](@ref) scheme can additionally pin the *net volume transport*
through the boundary — the integral of the normal velocity over the boundary area,
``\oint \mathbf{u} \cdot \mathrm{d} \mathbf{A}`` (units m³ s⁻¹) — to a prescribed value
through the `target_transport` keyword:

```jldoctest
julia> using Oceananigans

julia> scheme = PerturbationAdvection(; inflow_timescale=1, outflow_timescale=10, target_transport=2)
PerturbationAdvection{Float64}
├── inflow_timescale: 1.0
├── outflow_timescale: 10.0
├── gravity_wave_speed: 0.0
├── density: nothing
└── target_transport: 2.0

julia> open_boundary = NormalFlowBoundaryCondition(1; scheme)
NormalFlowBoundaryCondition{PerturbationAdvection{Float64, Nothing, Float64, Nothing}}: 1
```

The same keyword is accepted by [`NormalRadiation`](@ref) and [`ObliqueRadiation`](@ref):

```jldoctest
julia> using Oceananigans

julia> scheme = NormalRadiation(; inflow_timescale=1, outflow_timescale=10, target_transport=2)
NormalRadiation{Float64}
├── inflow_timescale: 1.0
├── outflow_timescale: 10.0
├── use_boundary_velocity: false
└── target_transport: 2.0

julia> open_boundary = NormalFlowBoundaryCondition(1; scheme)
NormalFlowBoundaryCondition{NormalRadiation{Float64, Nothing, Float64}}: 1
```

At each time step the normal velocity on a targeted boundary is shifted uniformly so that its
net transport equals `target_transport`. Boundaries that carry a `target_transport` are
corrected independently of one another. In a `NonhydrostaticModel` any remaining net
imbalance is then distributed over the open boundaries *without* a target (the "pool"
boundaries) to satisfy the zero-net-transport solvability condition.

`target_transport` holds the net transport `∮u·dA` exactly for a `NonhydrostaticModel`. For a
`HydrostaticFreeSurfaceModel` it is currently only approximate: the correction is applied
before the implicit free-surface solve so that the free surface stays consistent, but the
subsequent barotropic correction perturbs the boundary velocity slightly.

### 13. Imposed open boundary with balanced transport

An imposed `NormalFlowBoundaryCondition` is never adjusted. With `scheme = BalancedTransport()`,
the net-zero transport correction may adjust it, for example for inflow from a coarser model
that need not balance exactly:

```jldoctest
julia> using Oceananigans

julia> inflow = NormalFlowBoundaryCondition(1; scheme = BalancedTransport())
NormalFlowBoundaryCondition{BalancedTransport}: 1
```

The correction, `Oceananigans.Models.enforce_net_zero_transport!`, acts only
on the faces off an immersed boundary, and works on momentum components `(; ρu, ρv, ρw)` as well
as on velocities: the shift is then uniform in mass flux, and the velocity increment scales as `1/ρ`.

### 14. Turbulent inflow by recycling

A [`TurbulenceRecycling`](@ref) scheme feeds turbulence that has developed inside the domain back through
an inflow boundary. Each stage it samples the plane `recycling_distance`, or `recycling_index` cells, away
from the boundary, removes the mean of that plane over the `averaging` dimensions, and adds the result to
the boundary value. For a west boundary with a mean inflow velocity of ``1`` and a mean taken along ``y``:

```jldoctest
julia> using Oceananigans

julia> recycling = TurbulenceRecycling(recycling_distance=100, averaging=2, target_transport=50)
TurbulenceRecycling{Float64}
├── recycling_distance: 100.0
├── recycling_index: nothing
├── averaging: 2
├── damping: 1
└── target_transport: 50.0
```

The boundary-normal velocity takes the scheme through `NormalFlowBoundaryCondition(1; scheme = recycling)`.
The other velocity components and the tracers take it through a `ValueBoundaryCondition`, for
example `ValueBoundaryCondition(0; scheme = TurbulenceRecycling(recycling_distance=100, averaging=2))`.
On a west or east boundary `averaging` can be `2`, `3`, `(2, 3)`, or `nothing`, the default, which
recycles the plane together with its mean. A `target_transport` keeps the transport through the inflow
at a prescribed value, and the side where the flow leaves needs a scheme such as `PerturbationAdvection`.
The flow has to be turbulent to begin with, for example from an initial condition taken from a simulation
with periodic boundaries. The scheme assumes that the flow between the boundary and the recycling plane is
statistically homogeneous along the boundary-normal direction, so the plane has to lie upstream of whatever
slows down or disturbs the flow. On a distributed grid the plane has to lie on the rank that owns the boundary,
and `averaging` needs a boundary that is not partitioned among ranks.

## Building boundary conditions on a field

To create a set of [`FieldBoundaryConditions`](@ref) for a temperature field,
we write

```jldoctest
julia> T_bcs = FieldBoundaryConditions(top = ValueBoundaryCondition(20.0),
                                       bottom = GradientBoundaryCondition(0.01))
Oceananigans.FieldBoundaryConditions, with boundary conditions
├── west: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── east: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── south: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── north: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── bottom: GradientBoundaryCondition: 0.01
├── top: ValueBoundaryCondition: 20.0
└── immersed: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
```

If the grid is, e.g., horizontally-periodic, then each horizontal `DefaultBoundaryCondition`
is converted to `PeriodicBoundaryCondition` inside the model's constructor, before assigning the
boundary conditions to temperature `T`.

In general, boundary condition defaults are inferred from the field location and `topology(grid)`.

## Specifying model boundary conditions

To specify non-default boundary conditions, a named tuple of [`FieldBoundaryConditions`](@ref) objects is
passed to the keyword argument `boundary_conditions` in the [`NonhydrostaticModel`](@ref) constructor.
The keys of `boundary_conditions` indicate the field to which the boundary condition is applied.
Below, non-default boundary conditions are imposed on the ``u``-velocity and tracer ``c``.

```jldoctest
julia> topology = (Periodic, Periodic, Bounded);

julia> grid = RectilinearGrid(size=(16, 16, 16), extent=(1, 1, 1), topology=topology);

julia> u_bcs = FieldBoundaryConditions(top = ValueBoundaryCondition(+0.1),
                                       bottom = ValueBoundaryCondition(-0.1));

julia> c_bcs = FieldBoundaryConditions(top = ValueBoundaryCondition(20),
                                       bottom = GradientBoundaryCondition(0.01));

julia> boundary_conditions = (u=u_bcs, c=c_bcs);

julia> model = NonhydrostaticModel(grid; boundary_conditions, tracers=:c)
NonhydrostaticModel{CPU, RectilinearGrid}(time = 0 seconds, iteration = 0)
├── grid: 16×16×16 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── timestepper: RungeKutta3TimeStepper
├── advection scheme:
│   ├── momentum: Centered(order=2)
│   └── c: Centered(order=2)
├── tracers: c
├── closure: Nothing
├── buoyancy: Nothing
└── coriolis: Nothing

julia> model.velocities.u
16×16×16 Field{Face, Center, Center} on RectilinearGrid on CPU
├── grid: 16×16×16 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── boundary conditions: FieldBoundaryConditions
│   └── west: Periodic, east: Periodic, south: Periodic, north: Periodic, bottom: Value, top: Value, immersed: Nothing
└── data: 22×22×22 StaticStridesOffsetArray(::Array{Float64, 3}, -2:19, -2:19, -2:19) with eltype Float64 with indices -2:19×-2:19×-2:19
    └── max=0.0, min=0.0, mean=0.0

julia> model.tracers.c
16×16×16 Field{Center, Center, Center} on RectilinearGrid on CPU
├── grid: 16×16×16 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── boundary conditions: FieldBoundaryConditions
│   └── west: Periodic, east: Periodic, south: Periodic, north: Periodic, bottom: Gradient, top: Value, immersed: Nothing
└── data: 22×22×22 StaticStridesOffsetArray(::Array{Float64, 3}, -2:19, -2:19, -2:19) with eltype Float64 with indices -2:19×-2:19×-2:19
    └── max=0.0, min=0.0, mean=0.0
```

Notice that the specified non-default boundary conditions have been applied at
top and bottom of both `model.velocities.u` and `model.tracers.c`.

## Immersed boundary conditions

Immersed boundary conditions are supported experimentally. A no-slip boundary condition is specified
with

```@setup immersed_bc
using Oceananigans

# Save original stderr
original_stderr = stderr

# Redirect stderr to /dev/null (Unix) or "nul" (Windows)
redirect_stderr(devnull)
```

```jldoctest immersed_bc
# Generate a simple ImmersedBoundaryGrid
hill(x, y) = 0.1 + 0.1 * exp(-x^2 - y^2)
underlying_grid = RectilinearGrid(size=(32, 32, 16), x=(-3, 3), y=(-3, 3), z=(0, 1), topology=(Periodic, Periodic, Bounded))
grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(hill))

# Create a no-slip boundary condition for velocity fields.
# Note that the no-slip boundary condition is _only_ applied on immersed boundaries.
velocity_bcs = FieldBoundaryConditions(immersed=ValueBoundaryCondition(0))
model = NonhydrostaticModel(grid; boundary_conditions=(u=velocity_bcs, v=velocity_bcs, w=velocity_bcs))

# Inspect the boundary condition on the vertical velocity:
model.velocities.w.boundary_conditions.immersed

# output
┌ Warning: The FFT-based pressure_solver for NonhydrostaticModels on ImmersedBoundaryGrid
│ is approximate and will probably produce velocity fields that are divergent
│ adjacent to the immersed boundary. An experimental but improved pressure_solver
│ is available which may be used by writing
│
│     using Oceananigans.Solvers: ConjugateGradientPoissonSolver
│     pressure_solver = ConjugateGradientPoissonSolver(grid)
│     model = NonhydrostaticModel(grid; pressure_solver)
│
│ Please report issues to https://github.com/CliMA/Oceananigans.jl/issues.
└ @ Oceananigans.Models.NonhydrostaticModels ~/Oceananigans.jl/src/Models/NonhydrostaticModels/NonhydrostaticModels.jl:55
ImmersedBoundaryCondition:
├── west: ValueBoundaryCondition: 0.0
├── east: ValueBoundaryCondition: 0.0
├── south: ValueBoundaryCondition: 0.0
├── north: ValueBoundaryCondition: 0.0
├── bottom: Nothing
└── top: Nothing
```

!!! warning "`NonhydrostaticModel` on `ImmersedBoundaryGrid`"
    The pressure solver for `NonhydrostaticModel` is approximate, and is unable to produce
    a velocity field that is simultaneously divergence-free while also satisfying impenetrability
    on the immersed boundary. As a result, simulated dynamics with `NonhydrostaticModel` can
    exhibit egregiously unphysical errors and should be interpreted with caution.

```jldoctest immersed_bc
hill(x, y) = 0.1 + 0.1 * exp(-x^2 - y^2)
underlying_grid = RectilinearGrid(size=(32, 32, 16), x=(-3, 3), y=(-3, 3), z=(0, 1), topology=(Periodic, Periodic, Bounded))
grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom(hill))

# Create a no-slip boundary condition for velocity fields.
# Note that the no-slip boundary condition is _only_ applied on immersed boundaries.
velocity_bcs = FieldBoundaryConditions(immersed=ValueBoundaryCondition(0))
model = NonhydrostaticModel(grid; boundary_conditions=(u=velocity_bcs, v=velocity_bcs, w=velocity_bcs))

# output
┌ Warning: The FFT-based pressure_solver for NonhydrostaticModels on ImmersedBoundaryGrid
│ is approximate and will probably produce velocity fields that are divergent
│ adjacent to the immersed boundary. An experimental but improved pressure_solver
│ is available which may be used by writing
│
│     using Oceananigans.Solvers: ConjugateGradientPoissonSolver
│     pressure_solver = ConjugateGradientPoissonSolver(grid)
│     model = NonhydrostaticModel(grid; pressure_solver)
│
│ Please report issues to https://github.com/CliMA/Oceananigans.jl/issues.
└ @ Oceananigans.Models.NonhydrostaticModels ~/Oceananigans.jl/src/Models/NonhydrostaticModels/NonhydrostaticModels.jl:55
NonhydrostaticModel{CPU, ImmersedBoundaryGrid}(time = 0 seconds, iteration = 0)
├── grid: 32×32×16 ImmersedBoundaryGrid{Float64, Periodic, Periodic, Bounded} on CPU with 3×3×3 halo
├── timestepper: RungeKutta3TimeStepper
├── advection scheme:
│   └── momentum: Centered(order=2)
├── tracers: ()
├── closure: Nothing
├── buoyancy: Nothing
└── coriolis: Nothing
```

An `ImmersedBoundaryCondition` encapsulates boundary conditions on each potential boundary-facet
of a boundary-adjacent cell. Boundary conditions on specific faces of immersed-boundary-adjacent
cells may also be specified by manually building an `ImmersedBoundaryCondition`:

```jldoctest immersed_bc
bottom_drag_bc = ImmersedBoundaryCondition(bottom=ValueBoundaryCondition(0))

# output
ImmersedBoundaryCondition:
├── west: Nothing
├── east: Nothing
├── south: Nothing
├── north: Nothing
├── bottom: ValueBoundaryCondition: 0
└── top: Nothing
```

The `ImmersedBoundaryCondition` may then be incorporated into the boundary conditions for a
`Field` by prescribing it to the `immersed` boundary label,

```jldoctest immersed_bc
velocity_bcs = FieldBoundaryConditions(immersed=bottom_drag_bc)

# output
Oceananigans.FieldBoundaryConditions, with boundary conditions
├── west: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── east: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── south: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── north: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── bottom: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── top: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
└── immersed: ImmersedBoundaryCondition with west=Nothing, east=Nothing, south=Nothing, north=Nothing, bottom=Value, top=Nothing
```

!!! warning "`ImmersedBoundaryCondition`"
    `ImmersedBoundaryCondition` is experimental.
    Therefore, one should use it only when a finer level of control over the boundary conditions
    at the immersed boundary is required, and the user is familiar with the implementation of boundary
    conditions on staggered grids. For all other cases , using the `immersed` argument of
    `FieldBoundaryConditions` is preferred.

A boundary condition that depends on the fields may be prescribed using the `immersed`
keyword argument in [`FieldBoundaryConditions`](@ref).
We illustrate field-dependent boundary conditions with an example that imposes linear bottom drag
on `u` on both the bottom facets of cells adjacent to an immersed boundary, _and_ the bottom boundary
of the underlying grid.

First we create the boundary condition for the grid's bottom:

```jldoctest immersed_bc
@inline linear_drag(x, y, t, u) = - 0.2 * u
drag_u = FluxBoundaryCondition(linear_drag, field_dependencies=:u)

# output
FluxBoundaryCondition: ContinuousBoundaryFunction linear_drag at (Nothing, Nothing, Nothing)
```

Next, we create the immersed boundary condition by adding the argument `z` to `linear_drag`
and imposing drag only on "bottom" facets of cells that neighbor immersed cells:

```jldoctest immersed_bc
@inline immersed_linear_drag(x, y, z, t, u) = - 0.2 * u
immersed_drag_u = FluxBoundaryCondition(immersed_linear_drag, field_dependencies=:u)

u_immersed_bc = ImmersedBoundaryCondition(bottom = immersed_drag_u)

# output
ImmersedBoundaryCondition:
├── west: Nothing
├── east: Nothing
├── south: Nothing
├── north: Nothing
├── bottom: FluxBoundaryCondition: ContinuousBoundaryFunction immersed_linear_drag at (Nothing, Nothing, Nothing)
└── top: Nothing
```

Finally, we combine the two:

```jldoctest immersed_bc
u_bcs = FieldBoundaryConditions(bottom = drag_u, immersed = u_immersed_bc)

# output
Oceananigans.FieldBoundaryConditions, with boundary conditions
├── west: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── east: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── south: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── north: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── bottom: FluxBoundaryCondition: ContinuousBoundaryFunction linear_drag at (Nothing, Nothing, Nothing)
├── top: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
└── immersed: ImmersedBoundaryCondition with west=Nothing, east=Nothing, south=Nothing, north=Nothing, bottom=Flux, top=Nothing
```

!!! warning "Positional argument requirements"
    Note the difference between the arguments required for the function within the `bottom` boundary
    condition versus the arguments for the function within the `immersed` boundary condition. E.g.,
    `x, y, t` in `linear_drag()` versus `x, y, z, t` in `immersed_linear_drag()`.

```@setup immersed_bc
# Restore original stderr
redirect_stderr(original_stderr)
```

## Bulk drag boundary conditions

[`BulkDrag`](@ref) is a convenient constructor for velocity-flux boundary conditions
that implement drag proportional to the near-boundary flow speed. It can be applied to
any combination of domain boundaries and [immersed boundaries](@ref "Immersed boundary conditions").

Two drag formulations are available:

- [`QuadraticFormulation`](@ref) (default): ``\tau^x = -C^D \, |\boldsymbol{U}| \, u``,
  where ``|\boldsymbol{U}|`` is the total 3D speed. Non-dimensional drag coefficient ``C^D``.
  Standard bottom drag for ocean models.
- [`LinearFormulation`](@ref) (Rayleigh friction): ``\tau^x = -C^D \, u``. The coefficient
  ``C^D`` has units of velocity (m s⁻¹).

### Bottom drag on domain boundaries

The simplest usage applies quadratic drag to the domain bottom. First we create
a BulkDrag:

```jldoctest bulk_drag
using Oceananigans
drag = BulkDrag(coefficient=2e-3)

# output

FluxBoundaryCondition: BulkDragFunction(QuadraticFormulation(), Nothing, Cᴰ=0.002)
```

and then we use that to create boundary conditions

```jldoctest bulk_drag
u_bcs = FieldBoundaryConditions(bottom=drag)
v_bcs = FieldBoundaryConditions(bottom=drag)

grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1))
model = NonhydrostaticModel(grid; boundary_conditions=(; u=u_bcs, v=v_bcs))

model.velocities.u.boundary_conditions.bottom

# output
FluxBoundaryCondition: BulkDragFunction(QuadraticFormulation(), XDirection(), Cᴰ=0.002)
```

The direction (`XDirection`, `YDirection`, `ZDirection`) is automatically inferred from
the velocity component during model construction.

### Drag on immersed boundaries

For grids with [`ImmersedBoundaryGrid`](@ref), wrap the drag condition in
[`ImmersedBoundaryCondition`](@ref) to target specific facets of immersed cells:

```jldoctest
using Oceananigans

underlying_grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1))
grid = ImmersedBoundaryGrid(underlying_grid, GridFittedBottom((x, y) -> -0.5))

drag = BulkDrag(coefficient=2e-3)
u_bcs = FieldBoundaryConditions(bottom=drag, immersed=ImmersedBoundaryCondition(bottom=drag))
v_bcs = FieldBoundaryConditions(bottom=drag, immersed=ImmersedBoundaryCondition(bottom=drag))

model = HydrostaticFreeSurfaceModel(grid; boundary_conditions=(; u=u_bcs, v=v_bcs))
model.velocities.u.boundary_conditions.immersed

# output
ImmersedBoundaryCondition:
├── west: Nothing
├── east: Nothing
├── south: Nothing
├── north: Nothing
├── bottom: FluxBoundaryCondition: BulkDragFunction(QuadraticFormulation(), XDirection(), Cᴰ=0.002)
└── top: Nothing
```

Passing `immersed=drag` directly (without [`ImmersedBoundaryCondition`](@ref)) applies drag to
all non-normal facets of immersed cells, which is appropriate for rough topography.

### Background velocities

When using [background fields](@ref "Background fields") to represent a mean current,
the drag should act on the total velocity — resolved plus background. Pass the same
background velocity values to `background_velocities` so that the drag coefficient sees
the full flow magnitude:

```jldoctest
using Oceananigans

V∞ = 0.1  # background meridional current; should match the value used in BackgroundField
drag = BulkDrag(coefficient=2e-3, background_velocities=(0, V∞, 0))

# output
FluxBoundaryCondition: BulkDragFunction(QuadraticFormulation(), Nothing, Cᴰ=0.002)
```

The tuple `(U∞, V∞, W∞)` is added to the prognostic velocities when computing both the
speed `|U|` and the drag flux. Without this, the drag would only see the resolved
perturbation velocity and underestimate the stress in the presence of a strong background
current.

### Implicit-explicit bottom drag

An explicit drag flux limits the time step to ``C^D |\boldsymbol{U}| \Delta t / \Delta z < 2`` in the
boundary-adjacent cell, which can be restrictive with thin bottom cells or strong near-bottom flow.
Since the drag ``\tau = \lambda (u + U_\infty)`` with ``\lambda = -C^D |\boldsymbol{U}|`` is affine in the
tangential velocity, its linear part can be integrated by the vertical tridiagonal solver instead.
Pass `time_discretization=IMEXTimeDiscretization()` to [`BulkDrag`](@ref):

```jldoctest
using Oceananigans

drag = BulkDrag(coefficient=2e-3, time_discretization=IMEXTimeDiscretization())
u_bcs = FieldBoundaryConditions(bottom=drag)
v_bcs = FieldBoundaryConditions(bottom=drag)

grid = RectilinearGrid(size=(4, 4, 4), extent=(1, 1, 1))
model = HydrostaticFreeSurfaceModel(grid; boundary_conditions=(; u=u_bcs, v=v_bcs))

model.velocities.u.boundary_conditions.bottom

# output
IMEXFluxBoundaryCondition: BulkDragFunction(QuadraticFormulation(), XDirection(), Cᴰ=0.002)
```

The explicit part ``\lambda U_\infty`` is integrated through the tendency, and the linear part
``\lambda u`` is embedded in the boundary-cell diagonal of the implicit vertical solver, which the model
builds automatically. For the quadratic formulation the speed ``|\boldsymbol{U}|`` is evaluated from the
current velocities when the implicit solve is built, so the drag is linearized about the current speed.
[`IMEXTimeDiscretization`](@ref) for a `BulkDrag` is supported only on the `bottom` and `top` domain
boundaries and on the `bottom` and `top` facets of an [`ImmersedBoundaryCondition`](@ref); lateral facets
must keep the explicit drag.
