# Coriolis

The Coriolis option determines whether the fluid experiences the effect of the Coriolis force, or rotation.
Several Coriolis approximations are available, from the simple ``f``-plane to full spherical Coriolis.

!!! info "Coriolis vs. rotation"
    If you are wondering why this option is called "Coriolis" it is because rotational effects could include the
    Coriolis and centripetal forces, both of which arise in non-inertial reference frames. But here the model only
    considers the Coriolis force.

## No rotation

By default there is no rotation. This can be made explicit by passing `coriolis = nothing` to a model constructor.

## Traditional ``f``-plane

To set up an ``f``-plane with, for example, Coriolis parameter ``f = 10^{-4} \text{s}^{-1}``

```@meta
DocTestSetup = quote
    using Oceananigans
end
```

```jldoctest
julia> coriolis = FPlane(f=1e-4)
FPlane{Float64}(f=0.0001)
```

An ``f``-plane can also be specified at some latitude on a spherical planet with a planetary rotation rate.
For example, to specify an ``f``-plane at a latitude of ``\varphi = 45°\text{N}`` on Earth that has a rotation rate of
``\Omega = 7.292115 \times 10^{-5} \text{s}^{-1}``

```jldoctest
julia> coriolis = FPlane(rotation_rate=7.292115e-5, latitude=45)
FPlane{Float64}(f=0.000103126)
```

in which case the value of ``f`` is given by ``2\Omega\sin\varphi``.

## Coriolis term for constant rotation in a Cartesian coordinate system

One can use `ConstantCartesianCoriolis` to set up a Coriolis acceleration term where the Coriolis parameter
is constant and the rotation axis is arbitrary. For example, with
``\boldsymbol{f} = (0, f_y, f_z) = (0, 2, 1) \times 10^{-4} \text{s}^{-1}``,

```jldoctest
julia> coriolis = ConstantCartesianCoriolis(fx=0, fy=2e-4, fz=1e-4)
ConstantCartesianCoriolis{Float64}: fx = 0.00e+00, fy = 2.00e-04, fz = 1.00e-04
```

Or alternatively, the same result can be achieved by specifying the magnitude of the Coriolis
frequency `f` and the `rotation_axis`. So another way to get a Coriolis acceleration with the same
values is:

```jldoctest
julia> using LinearAlgebra: norm

julia> (fx, fy, fz) = (0, 2e-4, 1e-4)
(0, 0.0002, 0.0001)

julia> f = norm((fx, fy, fz))
0.00022360679774997898

julia> rotation_axis = (fx, fy, fz) ./ f # rotation_axis has to be a unit vector
(0.0, 0.8944271909999159, 0.4472135954999579)

julia> coriolis = ConstantCartesianCoriolis(; f, rotation_axis)
ConstantCartesianCoriolis{Float64}: fx = 0.00e+00, fy = 2.00e-04, fz = 1.00e-04
```

An ``f``-plane with non-traditional Coriolis terms can also be specified at some latitude on a spherical planet
with a planetary rotation rate. For example, to specify an ``f``-plane at a latitude of ``\varphi = 45°\text{N}``
on Earth which has a rotation rate of ``\Omega = 7.292115 \times 10^{-5} \text{s}^{-1}``

```jldoctest
julia> coriolis = ConstantCartesianCoriolis(rotation_rate=7.292115e-5, latitude=45)
ConstantCartesianCoriolis{Float64}: fx = 0.00e+00, fy = 1.03e-04, fz = 1.03e-04
```

in which case ``f_z = 2\Omega\sin\varphi`` and ``f_y = 2\Omega\cos\varphi``.

## Traditional ``β``-plane

To set up a ``\beta``-plane the background rotation rate ``f_0`` and the ``\beta`` parameter must be specified. For example,
a ``\beta``-plane with ``f_0 = 10^{-4} \text{s}^{-1}`` and ``\beta = 1.5 \times 10^{-11} \text{s}^{-1}\text{m}^{-1}`` can be
set up with

```jldoctest
julia> coriolis = BetaPlane(f₀=1e-4, β=1.5e-11)
BetaPlane{Float64}(f₀=0.0001, β=1.5e-11)
```

Alternatively, a ``\beta``-plane can also be set up at some latitude on a spherical planet with a planetary rotation rate
and planetary radius. For example, to specify a ``\beta``-plane at a latitude of ``\varphi = 10^\circ{S}`` on Earth
which has a rotation rate of ``\Omega = 7.292115 \times 10^{-5} \text{s}^{-1}`` and a radius of ``R = 6,371 \text{km}``

```jldoctest
julia> coriolis = BetaPlane(rotation_rate=7.292115e-5, latitude=-10, radius=6371e3)
BetaPlane{Float64}(f₀=-2.53252e-5, β=2.25438e-11)
```

in which case ``f_0 = 2\Omega\sin\varphi`` and ``\beta = 2\Omega\cos\varphi / R``.

## Non-traditional ``β``-plane

A non-traditional ``\beta``-plane requires either 5 parameters (by default Earth's radius and
rotation rate are used):

```jldoctest
julia> NonTraditionalBetaPlane(fz=1e-4, fy=2e-4, β=4e-11, γ=-8e-11)
NonTraditionalBetaPlane{Float64}(fz = 1.00e-04, fy = 2.00e-04, β = 4.00e-11, γ = -8.00e-11, R = 6.37e+06)
```

or the rotation rate, radius, and latitude:

```jldoctest
julia> NonTraditionalBetaPlane(rotation_rate=5.31e-5, radius=252.1e3, latitude=10)
NonTraditionalBetaPlane{Float64}(fz = 1.84e-05, fy = 1.05e-04, β = 4.15e-10, γ = -1.46e-10, R = 2.52e+05)
```

## Spherical Coriolis

For simulations on latitude-longitude grids, use [`HydrostaticSphericalCoriolis`](@ref) (for hydrostatic models)
or [`SphericalCoriolis`](@ref) (for nonhydrostatic models). Both evaluate the Coriolis parameter
``f = 2\Omega\sin\varphi`` from the grid's latitude.

`HydrostaticSphericalCoriolis` uses the traditional approximation (only the locally vertical component
of rotation). `SphericalCoriolis` additionally includes the horizontal component
(the non-traditional terms), which matter in strongly stratified or near-equatorial regimes.
`SphericalCoriolis` discretizes ``f \hat{\boldsymbol{z}} \times \boldsymbol{v}`` with the horizontal
stencil of its `scheme`, as `HydrostaticSphericalCoriolis` does, and adds the non-traditional terms
``(\tilde{f}^y w, -\tilde{f}^x w, \tilde{f}^x v - \tilde{f}^y u)``, where ``(\tilde{f}^x, \tilde{f}^y)``
are the components of ``\tilde{f} = 2\Omega\cos\varphi`` along the grid's axes, rotated or not. They do
no net work on the discrete kinetic energy.

```jldoctest
julia> coriolis = HydrostaticSphericalCoriolis()
SphericalCoriolis
├─ rotation rate: 7.29e-05 s⁻¹ = 1.00 Ω_Earth
├─ formulation: HydrostaticFormulation
└─ scheme: EnstrophyConserving

julia> coriolis = SphericalCoriolis()
SphericalCoriolis
├─ rotation rate: 7.29e-05 s⁻¹ = 1.00 Ω_Earth
├─ formulation: NonhydrostaticFormulation
└─ scheme: EnstrophyConserving
```

A custom rotation rate can be specified for either:

```jldoctest
julia> coriolis = HydrostaticSphericalCoriolis(rotation_rate=1e-4)
SphericalCoriolis
├─ rotation rate: 1.00e-04 s⁻¹ = 1.37 Ω_Earth
├─ formulation: HydrostaticFormulation
└─ scheme: EnstrophyConserving
```

## Discretization schemes

The Coriolis term ``\boldsymbol{f} \times \boldsymbol{v}`` requires interpolating velocities on the C-grid,
since ``u`` and ``v`` are not collocated. The `scheme` keyword argument controls how this
interpolation is performed. Different schemes have different conservation properties and different
behavior near immersed boundaries.

Five schemes are available:

| Scheme | Conserves | Immersed boundary correction |
|--------|-----------|------------------------------|
| `EnstrophyConserving()` | Potential enstrophy | No |
| `EnergyConserving()` | Kinetic energy | No |
| `TriadScheme()` | Both energy and enstrophy | No |
| `ActiveWeightedEnstrophyConserving()` | Potential enstrophy | Yes |
| `ActiveWeightedEnergyConserving()` | Kinetic energy | Yes |

The default scheme is `EnstrophyConserving()` for `SphericalCoriolis`, `HydrostaticSphericalCoriolis`,
`FPlane`, and `BetaPlane`.

### Selecting a scheme

Pass the `scheme` keyword to any Coriolis constructor:

```jldoctest
julia> using Oceananigans.Advection: EnergyConserving, EnstrophyConserving

julia> coriolis = FPlane(f=1e-4, scheme=EnergyConserving())
FPlane{Float64}(f=0.0001)

julia> coriolis = FPlane(f=1e-4, scheme=EnstrophyConserving())
FPlane{Float64}(f=0.0001)

julia> coriolis = HydrostaticSphericalCoriolis(scheme=EnergyConserving())
SphericalCoriolis
├─ rotation rate: 7.29e-05 s⁻¹ = 1.00 Ω_Earth
├─ formulation: HydrostaticFormulation
└─ scheme: EnergyConserving
```

### Active-weighted schemes for immersed boundaries

When using immersed boundaries, the standard 4-point averaging of velocities in the Coriolis
term includes masked (land) points where velocity is zero. This dilutes the Coriolis force
near boundaries, creating spurious numerical boundary layers
[JamartOzer1986](@citep).

The `ActiveWeightedEnstrophyConserving` and `ActiveWeightedEnergyConserving` schemes correct this by
weighting each pair of a ``u``-face and a ``v``-face by ``2 / (N^u + N^v)`` instead of ``1/4``,
where ``N^u`` is the number of active ``v``-faces around the ``u``-face and ``N^v`` the number of
active ``u``-faces around the ``v``-face. Because the pair weight is the same in both momentum
equations, the Coriolis term does no work, for any ``f`` with `ActiveWeightedEnergyConserving`
and on an ``f``-plane with `ActiveWeightedEnstrophyConserving`. This also holds on partial-cell and
z-star grids (see below):

```jldoctest
julia> coriolis = FPlane(f=1e-4, scheme=Oceananigans.Coriolis.ActiveWeightedEnstrophyConserving())
FPlane{Float64}(f=0.0001)

julia> coriolis = HydrostaticSphericalCoriolis(scheme=Oceananigans.Coriolis.ActiveWeightedEnergyConserving())
SphericalCoriolis
├─ rotation rate: 7.29e-05 s⁻¹ = 1.00 Ω_Earth
├─ formulation: HydrostaticFormulation
└─ scheme: ActiveWeightedEnergyConserving
```

!!! warning "When to use active-weighted schemes"
    The active-weighted correction can reduce spurious numerical boundary layers along simple, flat immersed boundaries. However, the larger coastal weights change the discretization next to every coastline, so results near complex topography (narrow passages, sharp capes, jagged coastlines) can differ from the standard schemes. For this reason, the standard (non-active-weighted) schemes are the default. Users should test the active-weighted schemes carefully before adopting them
    in production simulations.

### Partial cells and z-star

The schemes above interpolate thickness-weighted transports and divide by the thickness-weighted face area
at the velocity point. Their discrete Coriolis work vanishes only when the cell thickness ``Δz`` is the same
in neighboring cells. With `PartialCellBottom`, ``Δz`` varies near topography, and in a single-level model
whose partial cell spans the whole ocean depth it varies everywhere. With a z-star vertical coordinate,
``Δz = σ Δr`` varies wherever the free surface does, even without partial cells. The Coriolis term then does net work
and can drive a spurious, exponentially growing mode.

For this reason, on `PartialCellBottom` and z-star (`MutableVerticalDiscretization`) grids `EnergyConserving()` uses the [Sadourny1975](@citet)
energy-conserving form written for volume transports ``𝒰 = A_x u`` and ``𝒱 = A_y v``, with potential
vorticity ``q = f / h`` at cell corners, where ``h`` is the mean thickness of the active velocity faces
meeting at the corner. It divides by the horizontal spacing only, so that its discrete work vanishes
identically for any ``Δz``. The conserved kinetic energy is ``\sum Δx A_x u^2 / 2 + \sum Δy A_y v^2 / 2``,
the same energy that the pressure gradient and continuity equation exchange consistently. With uniform ``Δz``
the two forms are identical. The vorticity term of `VectorInvariant(vorticity_scheme=EnergyConserving())`
uses the same flux with ``q = ζ / h``, so the total ``(f + ζ)`` term is energy-neutral. `TriadScheme()`
likewise builds its triads from ``q = f / h`` and divides by the horizontal spacing only, as in
[ArakawaLamb1981](@citet), so its discrete work also vanishes for any ``Δz``.

The price of using a single corner ``q`` for both velocity components is that where ``Δz`` varies the local
Coriolis strength changes. A thin face next to thicker ones feels its neighbors' Coriolis acceleration
amplified by up to a factor of 4, and a thick face next to thinner ones feels it reduced.

On these grids the active-weighted schemes likewise divide each ``u``-``v`` pair by the thickness ``h``
of the corner it shares and by the horizontal spacing, so their pair weights still cancel in the work.
The default `EnstrophyConserving()` is unchanged on these grids and still does net work there.
With partial cells, especially in single-level models, use `EnergyConserving()`, `ActiveWeightedEnergyConserving()` or `TriadScheme()`.

### Triad (Energy- and Enstrophy-Conserving) scheme

The `TriadScheme` scheme is based on the triad formulation of [ArakawaLamb1981](@citet).
It uses a 12-point stencil that conserves both kinetic energy and potential enstrophy in
the limit of horizontally non-divergent flow:

```jldoctest
julia> coriolis = FPlane(f=1e-4, scheme=Oceananigans.Coriolis.TriadScheme())
FPlane{Float64}(f=0.0001)
```

The default scheme for `FPlane`, `BetaPlane`, and `HydrostaticSphericalCoriolis` is `EnstrophyConserving`.
