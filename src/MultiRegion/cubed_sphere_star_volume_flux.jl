#####
##### Volume fluxes on the conformal cubed sphere from an operator that accounts for its non-orthogonal grid lines
#####
##### The product of `u` and `Δxᶠᶜᶜ` is a circulation along the line between two cell centers. Near the cube vertices this
##### line is not normal to the face, so `u` is not the mean velocity normal to the face. A `StarVolumeFlux` computes the
##### normal velocity from the velocities on seven faces.
#####

module StarVolumeFluxes

export StarVolumeFlux, LinearFlowCorrection, set_line_mean_velocity!, compute_face_normal_velocities!

using Adapt: Adapt
using DocStringExtensions: TYPEDSIGNATURES
using KernelAbstractions: @kernel, @index
using LinearAlgebra: Diagonal, I, Symmetric, cholesky, dot, norm
using SparseArrays: SparseMatrixCSC

using Oceananigans.Architectures: Architectures, CPU, architecture, on_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Fields: Field, XFaceField, YFaceField, ZeroField, interior
using Oceananigans.Grids: Center, Face, halo_size, znodes
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Models.HydrostaticFreeSurfaceModels: HydrostaticFreeSurfaceModels, ExplicitFreeSurface, PrescribedVelocityFields, ZCoordinate
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: CompleteHaloFilling, ForwardBackwardScheme,
                                                                                  FrozenSlowForcing, SplitExplicitFreeSurface
using Oceananigans.Operators
using Oceananigans.TimeSteppers: MultiStageTimeStepper, SSPRungeKutta3TimeStepper
using Oceananigans.Utils: Utils, getregion, launch!

using ..StarStencils: RegionalCorrection, corner_distance, u_correction, u_extra_points, u_star_points, v_correction, v_extra_points, v_star_points
using ..BarotropicSolvers: BarotropicSolver, center_location, solve_barotropic!, supports_forcing, vector_locations
using ..PanelExchanges: exchange!, halo_sources, panel_exchange, supports_exchange
using ..MultiRegion: MultiRegion, MultiRegionGrids, number_of_regions, volume_flux_operator

"""
    StarVolumeFlux(; radius = Inf, correction = nothing)

**Experimental, opt-in.** An operator that computes the volume fluxes through the cell faces of a `ConformalCubedSphereGrid`
from the evolved velocities, for the keyword `volume_flux_operator` of the grid:

```jldoctest
using Oceananigans
using Oceananigans.MultiRegion: StarVolumeFlux, volume_flux_operator

grid = ConformalCubedSphereGrid(panel_size = (12, 12, 1), z = (-1, 0), volume_flux_operator = StarVolumeFlux())
volume_flux_operator(grid)

# output
StarVolumeFlux(radius=Inf)
```

Grid lines meet at angles other than 90 degrees near the eight cube vertices, and no refinement removes that. With this
operator, the velocity component at a face is the **line mean** of the velocity along the line from one cell center, through
the face point, to the next cell center. It is **not** the mean velocity normal to the face; away from the vertices the two
differ little. Then pressure gradients are exact differences along these lines, and the flux through a face is a
combination of the velocities on seven faces: the face itself and those that share a vertex with it. The operator is
symmetric and positive definite, and exact for uniform flow on the plane tangent at each grid vertex.

`HydrostaticFreeSurfaceModel` on such a grid uses these volume fluxes in continuity, for the free surface and to advect
tracers, with any momentum advection scheme. The momentum advection scheme itself reads the evolved velocities. A scheme
that takes them for normal velocities, such as `WENOVectorInvariant()`, is then inconsistent with `w` near the cube vertices.
This combination is **less** accurate there than `WENOVectorInvariant()` without a `StarVolumeFlux`: for a steady rotation the
error after a day is about twice as large. Use the [`VertexFrames`](@ref) reconstruction geometry instead.

For initial conditions, use `set!(model; u, v)` with eastward and northward components that are numbers or functions of
`(λ, φ, z)`, or [`set_line_mean_velocity!`](@ref). Use [`compute_face_normal_velocities!`](@ref) to diagnose the normal velocities. Closures,
output and time step limits read the evolved velocities.

The model needs a static vertical coordinate, and either an `ExplicitFreeSurface` or a `SplitExplicitFreeSurface` with
`extend_halos = false` and the `ForwardBackwardScheme`. Immersed boundaries and panels split into several regions are not
supported. The operator is not written to grid files.

Keyword arguments
=================

- `radius`: distance from the cube vertices, in edges, within which the operator is used; beyond, the evolved velocity is
  taken as the normal velocity. The default, everywhere, avoids the false divergence that a cutoff creates and that grows
  with resolution.

- `correction`: a [`LinearFlowCorrection`](@ref) adds the velocities on up to 14 more faces around the cube vertices, for volume fluxes that are
  also close to exact for flows that vary linearly. Default: `nothing`.
"""
struct StarVolumeFlux{W, C}
    radius :: Float64
    weights :: W     # per panel, `(wu, wv)`, each 7 × (N+1) × (N+1), the same at every level; `nothing` until in a grid
    correction :: C
end

function StarVolumeFlux(; radius = Inf, correction = nothing)
    isnothing(correction) || radius == Inf || throw(ArgumentError("a correction of the StarVolumeFlux needs `radius = Inf`"))
    return StarVolumeFlux(Float64(radius), nothing, correction)
end

Base.summary(H::StarVolumeFlux) = string("StarVolumeFlux(radius=", H.radius, isnothing(H.correction) ? "" : string(", correction=", summary(H.correction)), ")")
Base.show(io::IO, H::StarVolumeFlux) = print(io, summary(H))

Architectures.on_architecture(arch, H::StarVolumeFlux) = StarVolumeFlux(H.radius, on_architecture(arch, H.weights), on_architecture(arch, H.correction))

function MultiRegion.materialize_volume_flux_operator(H::StarVolumeFlux, grid)
    number_of_regions(grid) == 6 || throw(ArgumentError("StarVolumeFlux needs one region per panel"))
    weights = ntuple(p -> panel_flux_weights(grid, p, H.radius), 6)
    return StarVolumeFlux(H.radius, materialize_correction(H.correction, weights, grid)...)
end

#####
##### Geometry on the unit sphere
#####

const Point = NTuple{3, Float64}

dot³(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
cross³(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
norm³(a) = sqrt(dot³(a, a))
unit³(a) = a ./ norm³(a)
tangent³(a, r) = a .- dot³(a, r) .* r
arc(a, b) = atan(norm³(cross³(a, b)), dot³(a, b))
vector(a) = [a[1], a[2], a[3]]
cartesian(λ, φ) = (cosd(φ) * cosd(λ), cosd(φ) * sind(λ), sind(φ))
triangle_area(a, b, c) = 2atan(dot³(a, cross³(b, c)), 1 + dot³(a, b) + dot³(b, c) + dot³(c, a))

function tangent_basis(o)
    e₁ = unit³(tangent³(abs(o[3]) < 0.9 ? (0.0, 0.0, 1.0) : (1.0, 0.0, 0.0), o))
    return e₁, cross³(o, e₁)
end

const three_gauss_points = ((-sqrt(3/5), 5/18), (0.0, 8/18), (sqrt(3/5), 5/18))
const four_gauss_points = ((-0.8611363115940526, 0.3478548451374538), (-0.3399810435848563, 0.6521451548625461),
                           ( 0.3399810435848563, 0.6521451548625461), ( 0.8611363115940526, 0.3478548451374538))

#####
##### Weights
#####

# Contribution of the vertex at o to the map from circulations to fluxes through its faces: symmetric positive definite,
# and exact for uniform flows on the plane tangent at o. `lines` holds, for each face, the cell centers on its two
# sides, and `signs` the orientation of these lines in the counterclockwise circulation
function flux_piece(o, lines, signs)
    e₁, e₂ = tangent_basis(o)
    project(x) = (dot³(x, e₁), dot³(x, e₂)) ./ dot³(x, o)
    A, B = zeros(length(lines), 2), zeros(length(lines), 2)

    for (n, line) in enumerate(lines)
        a, b = project(line[1]), project(line[2])
        middle = (a .+ b) ./ 2
        A[n, :] .= signs[n] .* (b .- a)
        B[n, :] .= (-middle[2], middle[1])
    end

    S = A' * B
    P = (S[1, 1] + S[2, 2]) / 2
    D = Diagonal([norm(B[n, :]) / norm(A[n, :]) for n in eachindex(lines)])
    projector = I - A * B' / P
    H = B * B' / P + projector' * D * projector
    return (H .+ H') ./ 2 .* (signs * signs')
end

# Weights of the line-mean velocities in the face-normal velocities of one panel, in its own index space.
# The faces at vertex (i, j) are ordered u[i, j-1], u[i, j], v[i-1, j], v[i, j].
# Three faces meet at a cube vertex. The halos hold the one outside the panel twice; its `u` is used and its `v` has no weight.
function panel_flux_weights(grid, p, flux_radius)
    g = on_architecture(CPU(), getregion(grid, p))
    FT = eltype(grid)
    N = size(g, 1)
    node(λ, φ, i, j) = cartesian(Float64(λ[i, j]), Float64(φ[i, j]))
    cube_vertex(i, j) = (i == 1 || i == N + 1) && (j == 1 || j == N + 1)
    distance(i, j) = min(i - 1, N + 1 - i) + min(j - 1, N + 1 - j)

    # at a cube vertex the cell diagonally outside the panel does not exist, and the line that would start or end there
    # joins the two other cells outside
    inside(i, j) = (1 <= i <= N) + (1 <= j <= N) > 0
    center(i, j) = node(g.λᶜᶜᵃ, g.φᶜᶜᵃ, i, j)
    cell_center(i, j, iᵒ, jᵒ) = inside(i, j) ? center(i, j) : center(iᵒ, jᵒ)

    pieces = zeros(4, 4, N + 1, N + 1)
    Threads.@threads for j in 1:N+1
        for i in 1:N+1
            if distance(i, j) <= flux_radius
                below = (cell_center(i-1, j-1, i-1, j), cell_center(i, j-1, i, j))
                above = (cell_center(i-1, j, i-1, j-1), cell_center(i, j, i, j-1))
                lines, signs, slots = [below, above], [1, -1], [1, 2]
                inside(i-1, j-1) && inside(i-1, j) && (push!(lines, (center(i-1, j-1), center(i-1, j))); push!(signs, -1); push!(slots, 3))
                inside(i, j-1) && inside(i, j) && (push!(lines, (center(i, j-1), center(i, j))); push!(signs, 1); push!(slots, 4))
                pieces[slots, slots, i, j] .= flux_piece(node(g.λᶠᶠᵃ, g.φᶠᶠᵃ, i, j), lines, signs)
            else
                for (n, (iᶠ, jᶠ, d)) in enumerate(((i, j-1, 1), (i, j, 1), (i-1, j, 2), (i, j, 2)))
                    pieces[n, n, i, j] = d == 1 ? Δyᶠᶜᶜ(iᶠ, jᶠ, 1, g) / Δxᶠᶜᶜ(iᶠ, jᶠ, 1, g) / 2 :
                                                  Δxᶜᶠᶜ(iᶠ, jᶠ, 1, g) / Δyᶜᶠᶜ(iᶠ, jᶠ, 1, g) / 2
                end
            end
        end
    end

    Δu(i, j) = Δxᶠᶜᶜ(i, j, 1, g)
    Δv(i, j) = Δyᶜᶠᶜ(i, j, 1, g)
    wu, wv = zeros(FT, 7, N + 1, N + 1), zeros(FT, 7, N + 1, N + 1)

    for j in 1:N, i in 1:N+1
        a, b = view(pieces, :, :, i, j), view(pieces, :, :, i, j+1)
        wu[:, i, j] .= ((a[2, 2] + b[1, 1]) * Δu(i, j), a[2, 1] * Δu(i, j-1), b[1, 2] * Δu(i, j+1),
                        a[2, 3] * Δv(i-1, j), a[2, 4] * Δv(i, j),
                        b[1, 3] * Δv(i-1, j+1), b[1, 4] * Δv(i, j+1)) ./ Δyᶠᶜᶜ(i, j, 1, g)
    end

    for j in 1:N+1, i in 1:N
        a, b = view(pieces, :, :, i, j), view(pieces, :, :, i+1, j)
        wv[:, i, j] .= ((a[4, 4] + b[3, 3]) * Δv(i, j), a[4, 3] * Δv(i-1, j), b[3, 4] * Δv(i+1, j),
                        a[4, 1] * Δu(i, j-1), a[4, 2] * Δu(i, j),
                        b[3, 1] * Δu(i+1, j-1), b[3, 2] * Δu(i+1, j)) ./ Δxᶜᶠᶜ(i, j, 1, g)
    end

    return on_architecture(architecture(grid), wu), on_architecture(architecture(grid), wv)
end

include("cubed_sphere_vertex_mesh.jl")
include("cubed_sphere_star_correction.jl")

#####
##### Normal velocities
#####

# Weights in the order of `panel_flux_weights`. At i = N+1 (j = N+1), only ũ (ṽ) is meaningful
@kernel function _compute_normal_velocities!(ũ, ṽ, wu, wv, correction, N, u, v)
    i, j, k = @index(Global, NTuple)
    uᵖ(m, n) = @inbounds u[i + m, j + n, k]
    vᵖ(m, n) = @inbounds v[i + m, j + n, k]
    @inbounds begin
        ũ[i, j, k] = wu[1, i, j] * u[i, j, k] + wu[2, i, j] * u[i, j-1, k] + wu[3, i, j] * u[i, j+1, k] +
                     wu[4, i, j] * v[i-1, j, k] + wu[5, i, j] * v[i, j, k] +
                     wu[6, i, j] * v[i-1, j+1, k] + wu[7, i, j] * v[i, j+1, k] +
                     u_correction(i, j, N, correction, uᵖ, vᵖ)

        ṽ[i, j, k] = wv[1, i, j] * v[i, j, k] + wv[2, i, j] * v[i-1, j, k] + wv[3, i, j] * v[i+1, j, k] +
                     wv[4, i, j] * u[i, j-1, k] + wv[5, i, j] * u[i, j, k] +
                     wv[6, i, j] * u[i+1, j-1, k] + wv[7, i, j] * u[i+1, j, k] +
                     v_correction(i, j, N, correction, uᵖ, vᵖ)
    end
end

# On all faces of the cells of each panel. This includes those stored by a neighbor, so that a divergence needs no
# exchange of halos. Reads the first halo point of `u` and `v`, and the second one with a correction
function apply_star!(ũ, ṽ, H::StarVolumeFlux, u, v, Nz)
    grid = u.grid
    N = size(getregion(grid, 1), 1)
    for r in 1:6
        launch!(architecture(grid), getregion(grid, r), (N + 1, N + 1, Nz), _compute_normal_velocities!,
                getregion(ũ, r), getregion(ṽ, r), H.weights[r]..., panel_correction(H.correction, r), N, getregion(u, r), getregion(v, r))
    end
    return nothing
end

"""
$(TYPEDSIGNATURES)

Compute the mean velocities normal to the faces, `ũ` and `ṽ`, from the line means `u` and `v` that a model evolves on a
grid with a [`StarVolumeFlux`](@ref). `ũ Δyᶠᶜᶜ` and `ṽ Δxᶜᶠᶜ` are the volume fluxes per unit height. The halos of `u` and `v`
must be filled, and those of `ũ` and `ṽ` are filled on return.
"""
function compute_face_normal_velocities!(ũ, ṽ, u, v)
    apply_star!(ũ, ṽ, u, v)
    fill_halo_regions!((ũ, ṽ))
    return nothing
end

function apply_star!(ũ, ṽ, u, v)
    grid = u.grid
    H = volume_flux_operator(grid)
    isnothing(H) && throw(ArgumentError("the grid has no `volume_flux_operator`"))
    return apply_star!(ũ, ṽ, H, u, v, size(getregion(grid, 1), 3))
end

#####
##### Volume fluxes in the hydrostatic model
#####

const HFSM = HydrostaticFreeSurfaceModels

struct StarVolumeFluxFields{H, V, B, X, S}
    operator :: H
    velocities :: V              # the normal velocities `(ũ, ṽ)` of the last `update_state!`
    barotropic_velocities :: B   # the depth integrals of `ũ` and `ṽ`, for the substeps of the free surface
    exchange :: X                # of the halos of the normal velocities
    barotropic_solver :: S       # advances the free surface on all panels at once; `nothing` without a split-explicit one
end

Base.summary(::StarVolumeFluxFields) = "StarVolumeFluxFields"
Base.show(io::IO, fluxes::StarVolumeFluxFields) = print(io, summary(fluxes))

# Regional copies hold only the velocities
Utils.getregion(fluxes::StarVolumeFluxFields, r) = StarVolumeFluxFields(nothing, map(u -> getregion(u, r), fluxes.velocities), nothing, nothing, nothing)
Utils._getregion(fluxes::StarVolumeFluxFields, r) = getregion(fluxes, r)

supports_volume_fluxes(free_surface) = false
supports_volume_fluxes(::Union{Nothing, ExplicitFreeSurface}) = true
supports_volume_fluxes(free_surface::SplitExplicitFreeSurface{CompleteHaloFilling}) = free_surface.timestepper isa ForwardBackwardScheme

function HFSM.materialize_volume_fluxes(grid::MultiRegionGrids, velocities, free_surface, vertical_coordinate)
    H = volume_flux_operator(grid)
    (isnothing(H) || velocities isa PrescribedVelocityFields) && return nothing

    grid isa ImmersedBoundaryGrid && throw(ArgumentError("StarVolumeFlux does not support immersed boundaries"))
    vertical_coordinate isa ZCoordinate ||
        throw(ArgumentError("StarVolumeFlux needs a static vertical coordinate, not $(summary(vertical_coordinate))"))
    supports_volume_fluxes(free_surface) ||
        throw(ArgumentError(string("StarVolumeFlux needs an ExplicitFreeSurface, or a SplitExplicitFreeSurface ",
                                   "with extend_halos = false and timestepper = ForwardBackwardScheme()")))

    barotropic_velocities = (Field{Face, Center, Nothing}(grid), Field{Center, Face, Nothing}(grid))
    velocities = (XFaceField(grid), YFaceField(grid))
    supports_exchange(grid) || return StarVolumeFluxFields(H, velocities, barotropic_velocities, nothing, nothing)

    exchange = panel_exchange(grid, vector_locations)
    solver = free_surface isa SplitExplicitFreeSurface ?
        BarotropicSolver(grid, H.weights, ntuple(p -> panel_correction(H.correction, p), 6), panel_exchange(grid, center_location), exchange) : nothing

    return StarVolumeFluxFields(H, velocities, barotropic_velocities, exchange, solver)
end

# Nothing in the model reads the normal velocities above the top or below the bottom, so those halos are not filled
function HFSM.compute_volume_flux_velocities!(fluxes::StarVolumeFluxFields, velocities)
    ũ, ṽ = fluxes.velocities
    if isnothing(fluxes.exchange)
        compute_face_normal_velocities!(ũ, ṽ, velocities.u, velocities.v)
    else
        apply_star!(ũ, ṽ, velocities.u, velocities.v)
        exchange!(fluxes.exchange, (ũ, ṽ))
    end
    return (u = ũ, v = ṽ, w = velocities.w)
end

# The normal velocities of the last `update_state!` are those of the start of the stage
function HFSM.replace_transport_velocities!(transport_velocities, fluxes::StarVolumeFluxFields)
    ũ, ṽ = fluxes.velocities
    copyto!(parent(transport_velocities.u), parent(ũ))
    copyto!(parent(transport_velocities.v), parent(ṽ))
    return nothing
end

HFSM.barotropic_flux_velocities(fluxes::StarVolumeFluxFields, U, V) = fluxes.barotropic_velocities

# The weights are the same at all levels, so the operator commutes with the depth integral
function HFSM.compute_barotropic_fluxes!(fluxes::StarVolumeFluxFields, U, V)
    Uᶠ, Vᶠ = fluxes.barotropic_velocities
    apply_star!(Uᶠ, Vᶠ, fluxes.operator, U, V, 1)
    return nothing
end

function HFSM.advance_barotropic_state!(fluxes::StarVolumeFluxFields, free_surface, model, timestepper, Δτᴮ, Δt, weights, transport_weights)
    solver = fluxes.barotropic_solver
    supported = !isnothing(solver) && supports_forcing(model.forcing.η) &&
                free_surface.slow_forcing isa FrozenSlowForcing && !(timestepper isa SSPRungeKutta3TimeStepper)
    supported || return false

    state = (η = free_surface.displacement, U = free_surface.barotropic_velocities.U, V = free_surface.barotropic_velocities.V)
    initial_state = timestepper isa MultiStageTimeStepper ? (; timestepper.Ψ⁻.η, timestepper.Ψ⁻.U, timestepper.Ψ⁻.V) : state
    slow_forcing = (timestepper.Gⁿ.U, timestepper.Gⁿ.V)

    solve_barotropic!(solver, state, free_surface.filtered_state, initial_state, slow_forcing,
                      free_surface.gravitational_acceleration, Δτᴮ, weights, transport_weights)
    return true
end

#####
##### Initial conditions
#####

"""
$(TYPEDSIGNATURES)

Set `velocities.u` and `velocities.v` to the line means that a model evolves on a grid with a [`StarVolumeFlux`](@ref), for the flow
`U(r)`: a function of the unit position vector `r` (a tuple) that returns the Cartesian velocity vector (a tuple).
"""
set_line_mean_velocity!(velocities, U) = set_line_means!((z, r) -> U(r), velocities, (nothing,))

# The means of `U(z, r)` along the lines between cell centers, which bend at the nodes of the faces, for one `z` per level or one for all levels
function set_line_means!(U, velocities, heights)
    u, v = velocities.u, velocities.v
    grid = u.grid

    function circulation(U, a, b)
        θ = arc(a, b)
        n = unit³(cross³(cross³(a, b), a))
        return θ / 2 * sum(w * dot³(U(cos(s) .* a .+ sin(s) .* n), cos(s) .* n .- sin(s) .* a)
                           for (ξ, w) in four_gauss_points for s in (θ * (1 + ξ) / 2,))
    end

    for p in 1:6
        g = on_architecture(CPU(), getregion(grid, p))
        N = size(g, 1)
        node(λ, φ, i, j) = cartesian(Float64(λ[i, j]), Float64(φ[i, j]))
        center(i, j) = node(g.λᶜᶜᵃ, g.φᶜᶜᵃ, i, j)
        line_mean(U, a, r, b) = (circulation(U, a, r) + circulation(U, r, b)) * g.radius
        uᵖ = [line_mean(r -> U(z, r), center(i-1, j), node(g.λᶠᶜᵃ, g.φᶠᶜᵃ, i, j), center(i, j)) / Δxᶠᶜᶜ(i, j, 1, g) for i in 1:N, j in 1:N, z in heights]
        vᵖ = [line_mean(r -> U(z, r), center(i, j-1), node(g.λᶜᶠᵃ, g.φᶜᶠᵃ, i, j), center(i, j)) / Δyᶜᶠᶜ(i, j, 1, g) for i in 1:N, j in 1:N, z in heights]

        for (field, values) in ((u, uᵖ), (v, vᵖ))
            interior(getregion(field, p), 1:N, 1:N, :) .= on_architecture(architecture(grid), eltype(grid).(values))
        end
    end

    fill_halo_regions!((u, v))
    return nothing
end

const GeographicComponent = Union{Number, Function, ZeroField}

component(u::Number, λ, φ, z) = u
component(u::Function, λ, φ, z) = u(λ, φ, z)
component(::ZeroField, λ, φ, z) = 0

# `set!(model; u, v)` with the eastward and northward components
function MultiRegion.set_geographic_velocities!(::StarVolumeFlux, velocities, u::GeographicComponent, v::GeographicComponent)
    heights = all(c -> c isa Union{Number, ZeroField}, (u, v)) ? (nothing,) : znodes(getregion(velocities.u.grid, 1), Center())
    set_line_means!(velocities, heights) do z, r
        λ, φ = atand(r[2], r[1]), asind(clamp(r[3], -1, 1))
        east = (-sind(λ), cosd(λ), 0)
        north = (-sind(φ) * cosd(λ), -sind(φ) * sind(λ), cosd(φ))
        return component(u, λ, φ, z) .* east .+ component(v, λ, φ, z) .* north
    end
    return nothing
end

MultiRegion.set_geographic_velocities!(::StarVolumeFlux, velocities, u, v) =
    throw(ArgumentError(string("on a grid with a StarVolumeFlux, `u` and `v` are means along the lines between cell centers: set them from numbers or ",
                               "functions of (λ, φ, z), or pass components along the grid's lines with `intrinsic_velocities = true`")))

end # module
