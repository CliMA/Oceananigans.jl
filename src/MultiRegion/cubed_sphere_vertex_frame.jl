#####
##### Reconstruction in local orthogonal frames near the vertices of the conformal cubed sphere
#####
##### Near the eight cube vertices grid lines meet at angles other than 90 degrees, and no refinement removes that.
##### There, vorticity and kinetic energy are reconstructed along straight orthogonal lines, from samples fitted to the
##### native velocities. Farther away the samples are the native values themselves. This file does not use the other
##### cubed-sphere operators of this directory except the star volume flux, so it lives in its own module.
#####

module CubedSphereVertexFrames

export VertexFrames

using Adapt: Adapt, adapt
using KernelAbstractions: @kernel, @index
using LinearAlgebra: Diagonal, Symmetric, pinv

using Oceananigans.Advection: Advection, KineticEnergyUpwinding, VectorInvariant, WENO, weno_order
using Oceananigans.Architectures: Architectures, CPU, architecture, on_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Coriolis: fᶠᶠᵃ
using Oceananigans.Fields: CenterField, Field, XFaceField, YFaceField
using Oceananigans.Grids: Grids, Center, Face
using Oceananigans.Operators
using Oceananigans.Utils: Utils, MultiRegionObject, getregion, launch!

using ..BarotropicSolvers: center_location, vector_locations
using ..StarStencils: corner_distance
using ..PanelExchanges: array_position, exchange!, halo_sources, level_parameters, panel_arrays, panel_exchange, panel_value, set_panel_value!, supports_exchange
using ..MultiRegion: ConformalCubedSphereGrid, MultiRegionGrids, volume_flux_operator
using ..StarVolumeFluxes: FaceNumbers, LinearFlows, PatchGeometry, PatchMesh, Point, Row, StarVolumeFlux, apply_star!, arc, cartesian, cell_vertices, collect_row, correct_flux_rows!,
                          circulations, combine, counterclockwise, cross³, cube_vertex_corners, dot³, edges_to_cube_vertex, face_number, flux_row, interior_face, interior_vertex, norm³, number_of_faces, patch_flux_piece, rotation_value, rotations,
                          set_line_mean_velocity!, tangent_basis, tangent³, three_gauss_points, unit³, vector, vorticity_row

include("cubed_sphere_vertex_frame_weights.jl")

"""
    VertexFrames(; radius = nothing,
                   fade_radius = nothing,
                   transport_radius = Inf,
                   planetary_vorticity = nothing)

**Experimental, opt-in.** A `reconstruction_geometry` for `VectorInvariant` momentum advection on a `ConformalCubedSphereGrid`
that accounts for the non-orthogonality of the grid lines near the cube vertices. For example,

```jldoctest
using Oceananigans
using Oceananigans.Advection: KineticEnergyUpwinding
using Oceananigans.MultiRegion: LinearFlowCorrection, StarVolumeFlux, VertexFrames

grid = ConformalCubedSphereGrid(panel_size = (24, 24, 1), z = (-1, 0), horizontal_direction_halo = 4,
                                volume_flux_operator = StarVolumeFlux(correction = LinearFlowCorrection()))
momentum_advection = WENOVectorInvariant(vorticity_order = 5,
                                         upwinding = KineticEnergyUpwinding(),
                                         reconstruction_geometry = VertexFrames())
momentum_advection.reconstruction_geometry

# output
VertexFrames(radius=max(20, N/12), fade_radius=radius, transport_radius=Inf)
```

The momentum equation is

```math
∂_t (u Δx) = F ζ - δ K
```

- `ζ`, the vorticity at a face, is a fifth-order WENO reconstruction along the straight line that crosses the line
  between the two cell centers at a right angle.
- `F` is the volume transport across the line between the two cell centers: a combination of the volume fluxes, from the
  [`StarVolumeFlux`](@ref) of the grid, through the seven faces of these cells and the two faces that continue the face along the grid line. The weights are as close as
  possible to the mean of four fluxes, and make `F` exact for all flows that are linear in the tangent plane.
- `K`, the kinetic energy, is one value per cell, so its gradient creates no vorticity. It is the sum, over two
  orthogonal straight lines through the cell center, of the fifth-order WENO reconstruction of the squared velocity
  along the line, biased by the flow along that line.

Faces and cells no more than `radius` edges from a cube vertex use fitted values: samples on the straight lines are
least-squares fits of quadratic polynomials to the native values, and the linear part of `ζ` is exact for every rigid
rotation. From `fade_radius` edges outward, the same formulas read native values, with the grid's stored metrics.
In between, the weights of the vorticity and velocity samples are linear blends of both.

By default `radius` is `max(20, N / 12)` on panels of `N` cells along an edge, so that the region keeps its physical size from `N = 240` on.
At a fixed `radius` the error at this change does not converge with resolution. Fitted and native values of `K` differ there
by an amount that hardly shrinks, so the error of its gradient grows as the grid spacing decreases. A larger `radius`
moves the change to where the grid is closer to orthogonal and reduces the error.

The evolved velocities are line means of the velocity along the lines between cell centers, and not velocities normal to
the faces; see [`StarVolumeFlux`](@ref), which the grid must have. Use [`set_line_mean_velocity!`](@ref) for initial conditions.

The geometry needs `upwinding = KineticEnergyUpwinding()` and `WENO(order = 5)` for the vorticity. Its WENO weights measure the
smoothness of the reconstructed samples themselves, relative to their size, so the `vorticity_stencil` is not used.
Immersed boundaries are not supported. The six panels must be on one device.

Keyword arguments
=================

- `radius`: distance from the cube vertices, in edges, within which fitted values are used. At least 4. The default, `nothing`, is
  `max(20, N / 12)`. A number that does not grow with `N` gives an error that does not converge.
- `fade_radius`: distance from which on only native values are used. At least `radius`, which is the default.
- `transport_radius`: distance from the cube vertices, in edges, within which `F` is exact for all flows that are linear in
  the tangent plane; beyond, it is the plain mean of four volume fluxes. A change close to the vertices creates a vorticity error that does not converge.
- `planetary_vorticity`: a Coriolis object whose `f` is added to `ζ`; the model's `coriolis` must then be `nothing`.
"""
struct VertexFrames{C, R, S, P, T, K, Q, X}
    planetary_vorticity :: C
    radius :: R              # `nothing` stands for the default until materialized on a grid
    fade_radius :: S
    transport_radius :: Float64
    patch :: P               # weights and buffers near the vertices; `nothing` until materialized on a grid
    transport_weights :: T   # per panel, `(tu, tv)`, each 9 × N × N: from normal velocities to transports across center lines
    kinetic_energy :: K
    vorticity_flux :: Q      # `(; u, v)`: F ζ divided by the spacing between the cell centers
    exchange :: X            # of the first halo point of `kinetic_energy`
end

default_radius(grid) = max(20, round(Int, size(getregion(grid, 1), 1) / 12))

function check_radius(radius, fade_radius)
    radius >= 4 || throw(ArgumentError("radius must be at least 4: nearer the vertices, native stencils do not exist"))
    fade_radius >= radius || throw(ArgumentError("fade_radius must be at least radius"))
    return nothing
end

function VertexFrames(; radius = nothing, fade_radius = radius, transport_radius = Inf, planetary_vorticity = nothing)
    isnothing(radius) || check_radius(radius, fade_radius)
    return VertexFrames(planetary_vorticity, radius, fade_radius, Float64(transport_radius), nothing, nothing, nothing, nothing, nothing)
end

Base.summary(s::VertexFrames) = string("VertexFrames(radius=", something(s.radius, "max(20, N/12)"), ", fade_radius=", something(s.fade_radius, "radius"),
                                       ", transport_radius=", s.transport_radius, ")")
Base.show(io::IO, s::VertexFrames) = print(io, summary(s))

const VertexFramesVectorInvariant =
    VectorInvariant{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:KineticEnergyUpwinding, <:VertexFrames}

#####
##### Materialization needs the six panels together
#####

function Advection.materialize_reconstruction_geometry(s::VertexFrames, scheme, grid::ConformalCubedSphereGrid)
    isnothing(s.patch) || return s
    vorticity_scheme = scheme.vorticity_scheme

    scheme.upwinding isa KineticEnergyUpwinding ||
        throw(ArgumentError("VertexFrames needs `upwinding = KineticEnergyUpwinding()`, not $(summary(scheme.upwinding))"))
    vorticity_scheme isa WENO && weno_order(vorticity_scheme) == 5 ||
        throw(ArgumentError("VertexFrames needs a fifth-order WENO vorticity scheme, not $(summary(vorticity_scheme))"))
    volume_flux_operator(grid) isa StarVolumeFlux ||
        throw(ArgumentError("VertexFrames needs a grid with `volume_flux_operator = StarVolumeFlux()`"))
    # the vorticity three points into the halo reads the velocity one point further
    minimum(Grids.halo_size(getregion(grid, 1))[1:2]) >= 4 ||
        throw(ArgumentError("VertexFrames needs a horizontal halo of at least 4"))

    radius = something(s.radius, default_radius(grid))
    fade_radius = something(s.fade_radius, radius)
    check_radius(radius, fade_radius)
    patch = VertexPatch(grid, radius, fade_radius, s.planetary_vorticity)
    vorticity_flux = (u = XFaceField(grid), v = YFaceField(grid))
    return VertexFrames(s.planetary_vorticity, radius, fade_radius, s.transport_radius, patch,
                        build_transport_weights(grid, s.transport_radius), CenterField(grid), vorticity_flux,
                        supports_exchange(grid) ? panel_exchange(grid, center_location; rings = 1) : nothing)
end

# A model may first have split the scheme into regional copies
Advection.materialize_advection(s::MultiRegionObject{<:Tuple{Vararg{VectorInvariant{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:VertexFrames}}}},
                                grid::MultiRegionGrids) = Advection.materialize_advection(first(s.regional_objects), grid)

# The regional copy that tendency kernels read
regional_frames(s::VertexFrames, r) =
    VertexFrames(nothing, s.radius, s.fade_radius, s.transport_radius, nothing, nothing,
                 getregion(s.kinetic_energy, r), getregion(s.vorticity_flux, r), nothing)

Utils.getregion(s::VertexFrames, r)  = isnothing(s.patch) ? s : regional_frames(s, r)
Utils._getregion(s::VertexFrames, r) = isnothing(s.patch) ? s : regional_frames(s, r)

Adapt.adapt_structure(to, s::VertexFrames) =
    VertexFrames(nothing, s.radius, s.fade_radius, s.transport_radius, nothing, nothing, adapt(to, s.kinetic_energy), adapt(to, s.vorticity_flux), nothing)

# Fields and weights are built on the grid's architecture
Architectures.on_architecture(to, s::VertexFrames) = s

#####
##### Reconstruction
#####

# Fifth-order WENO value between q₃ and q₄, upwind on the side of q₁. The smoothness floor is relative to the data, so
# that the scheme does not depend on units and works in single precision.
@inline function weno_reconstruction(q₁, q₂, q₃, q₄, q₅)
    FT = typeof(q₁)

    p₀ = (2q₁ - 7q₂ + 11q₃) / 6
    p₁ = (-q₂ + 5q₃ + 2q₄) / 6
    p₂ = (2q₃ + 5q₄ - q₅) / 6

    a = convert(FT, 13/12)
    β₀ = a * (q₁ - 2q₂ + q₃)^2 + (q₁ - 4q₂ + 3q₃)^2 / 4
    β₁ = a * (q₂ - 2q₃ + q₄)^2 + (q₂ - q₄)^2 / 4
    β₂ = a * (q₃ - 2q₄ + q₅)^2 + (3q₃ - 4q₄ + q₅)^2 / 4

    τ = abs(β₀ - β₂)
    ϵ = eps(FT) * (β₀ + β₁ + β₂) + floatmin(FT)
    α₀ = 1 + (τ / (β₀ + ϵ))^2
    α₁ = 6 * (1 + (τ / (β₁ + ϵ))^2)
    α₂ = 3 * (1 + (τ / (β₂ + ϵ))^2)

    return (α₀ * p₀ + α₁ * p₁ + α₂ * p₂) / (α₀ + α₁ + α₂)
end

@inline upwind_reconstruction(forward, q₁, q₂, q₃, q₄, q₅, q₆) =
    ifelse(forward, weno_reconstruction(q₁, q₂, q₃, q₄, q₅), weno_reconstruction(q₆, q₅, q₄, q₃, q₂))

#####
##### Native values, on every face and cell
#####

@inline absolute_vorticity(i, j, k, grid, ::Nothing, u, v) = ζ₃ᶠᶠᶜ(i, j, k, grid, u, v)
@inline absolute_vorticity(i, j, k, grid, f, u, v) = ζ₃ᶠᶠᶜ(i, j, k, grid, u, v) + fᶠᶠᵃ(i, j, k, grid, f)

@kernel function _compute_native_terms!(K, Qu, Qv, grid, f, u, v, ũ, ṽ, tu, tv, N, last_fitted_ring)
    i, j, k = @index(Global, NTuple)

    @inbounds begin
        Kx = upwind_reconstruction(u[i, j, k] + u[i+1, j, k] >= 0,
                                   u[i-2, j, k]^2, u[i-1, j, k]^2, u[i, j, k]^2, u[i+1, j, k]^2, u[i+2, j, k]^2, u[i+3, j, k]^2)
        Ky = upwind_reconstruction(v[i, j, k] + v[i, j+1, k] >= 0,
                                   v[i, j-2, k]^2, v[i, j-1, k]^2, v[i, j, k]^2, v[i, j+1, k]^2, v[i, j+2, k]^2, v[i, j+3, k]^2)
        K[i, j, k] = (Kx + Ky) / 2

        # the transport across the center line of a u face is along y, from the normal velocities at `u_transport_points`.
        # Near the vertices only the transport is stored here
        F = tu[1, i, j] * ũ[i, j, k] + tu[2, i, j] * ũ[i-1, j, k] + tu[3, i, j] * ũ[i+1, j, k] +
            tu[4, i, j] * ṽ[i-1, j, k] + tu[5, i, j] * ṽ[i, j, k] + tu[6, i, j] * ṽ[i-1, j+1, k] + tu[7, i, j] * ṽ[i, j+1, k] +
            tu[8, i, j] * ũ[i, j-1, k] + tu[9, i, j] * ũ[i, j+1, k]
        ζ(n) = absolute_vorticity(i, j + n, k, grid, f, u, v)
        fitted = min(corner_distance(i, j, N), corner_distance(i, j + 1, N)) <= last_fitted_ring
        Qu[i, j, k] = fitted ? F : F * upwind_reconstruction(F >= 0, ζ(-2), ζ(-1), ζ(0), ζ(1), ζ(2), ζ(3))

        # and that of a v face is along -x
        F = tv[1, i, j] * ṽ[i, j, k] + tv[2, i, j] * ṽ[i, j-1, k] + tv[3, i, j] * ṽ[i, j+1, k] +
            tv[4, i, j] * ũ[i, j-1, k] + tv[5, i, j] * ũ[i, j, k] + tv[6, i, j] * ũ[i+1, j-1, k] + tv[7, i, j] * ũ[i+1, j, k] +
            tv[8, i, j] * ṽ[i-1, j, k] + tv[9, i, j] * ṽ[i+1, j, k]
        η(n) = absolute_vorticity(i + n, j, k, grid, f, u, v)
        fitted = min(corner_distance(i, j, N), corner_distance(i + 1, j, N)) <= last_fitted_ring
        Qv[i, j, k] = fitted ? F : F * upwind_reconstruction(F >= 0, η(3), η(2), η(1), η(0), η(-1), η(-2))
    end
end

#####
##### Fitted values, near the vertices
#####

@inline function apply_row(stencils, row, q, k)
    value = zero(eltype(q))
    @inbounds for n in axes(stencils.columns, 1)
        value += stencils.weights[n, row] * q[stencils.columns[n, row], k]
    end
    return value
end

# Values of the fields on the panels to buffer rows
@kernel function _gather!(buffer, arrays, points, stride, levels_below)
    n, k = @index(Global, NTuple)
    @inbounds buffer[n, k] = panel_value(arrays, points[1, n], points[2, n] + stride * (k + levels_below - 1))
end

@kernel function _compute_patch_vorticity!(ζ, circulation, f, velocity)
    q, k = @index(Global, NTuple)
    @inbounds ζ[q, k] = apply_row(circulation, q, velocity, k) + f[q]
end

@kernel function _compute_patch_vorticity_flux!(Q, targets, stride, levels_below, samples, correction, ζ)
    e, k = @index(Global, NTuple)
    n, l = @inbounds targets[1, e], targets[2, e] + stride * (k + levels_below - 1)
    F = panel_value(Q, n, l)    # the transport, from `_compute_native_terms!`
    z = ntuple(n -> apply_row(samples, 6 * (e - 1) + n, ζ, k), Val(6))
    ζᶠ = upwind_reconstruction(F >= 0, z...) + apply_row(correction, e, ζ, k)
    set_panel_value!(Q, n, l, F * ζᶠ)
end

@kernel function _compute_patch_kinetic_energy!(K, targets, stride, levels_below, samples, velocity)
    c, k = @index(Global, NTuple)
    s = ntuple(n -> apply_row(samples, 12 * (c - 1) + n, velocity, k), Val(6))
    t = ntuple(n -> apply_row(samples, 12 * (c - 1) + 6 + n, velocity, k), Val(6))
    Kˢ = upwind_reconstruction(s[3] + s[4] >= 0, map(abs2, s)...)
    Kᵗ = upwind_reconstruction(t[3] + t[4] >= 0, map(abs2, t)...)
    @inbounds set_panel_value!(K, targets[1, c], targets[2, c] + stride * (k + levels_below - 1), (Kˢ + Kᵗ) / 2)
end

@kernel function _apply_stencils!(result, stencils, q)
    n, k = @index(Global, NTuple)
    @inbounds result[n, k] = apply_row(stencils, n, q, k)
end

grid_levels(grid) = size(getregion(grid, 1), 3)

# All panels at once
function gather_velocity!(patch, grid, u, v)
    arrays = panel_arrays((u, v))
    stride, levels, levels_below = level_parameters(grid, first(arrays))
    launch!(architecture(grid), getregion(grid, 1), (size(patch.velocity, 1), levels), _gather!,
            patch.velocity, arrays, patch.velocity_points, stride, levels_below)
    return nothing
end

Advection.update_momentum_advection!(::VertexFramesVectorInvariant, velocities) =
    throw(ArgumentError("VertexFrames needs the velocities normal to the faces: update_momentum_advection!(scheme, velocities, normal_velocities)"))

# The halos of the evolved and of the normal velocities must be filled
function Advection.update_reconstruction_geometry!(s::VertexFrames, velocities, volume_flux_velocities)
    u, v = velocities.u, velocities.v
    ũ, ṽ = volume_flux_velocities.u, volume_flux_velocities.v
    grid = u.grid
    arch = architecture(grid)
    K, Q, patch = s.kinetic_energy, s.vorticity_flux, s.patch
    N = size(getregion(grid, 1), 1)
    last_fitted_ring = max(s.radius, s.fade_radius - 1)

    for r in 1:6
        panel = getregion(grid, r)
        launch!(arch, panel, :xyz, _compute_native_terms!, getregion(K, r), getregion(Q.u, r), getregion(Q.v, r),
                panel, s.planetary_vorticity, getregion(u, r), getregion(v, r), getregion(ũ, r), getregion(ṽ, r),
                s.transport_weights[r]..., N, last_fitted_ring)
    end

    gather_velocity!(patch, grid, u, v)
    panel, Nz = getregion(grid, 1), grid_levels(grid)
    launch!(arch, panel, (size(patch.vorticity, 1), Nz), _compute_patch_vorticity!,
            patch.vorticity, patch.circulation, patch.planetary_vorticity, patch.velocity)
    flux_arrays, energy_arrays = panel_arrays((Q.u, Q.v)), panel_arrays((K,))
    stride, _, levels_below = level_parameters(grid, first(energy_arrays))
    launch!(arch, panel, (size(patch.face_targets, 2), Nz), _compute_patch_vorticity_flux!,
            flux_arrays, patch.face_targets, stride, levels_below, patch.vorticity_samples, patch.vorticity_correction, patch.vorticity)
    launch!(arch, panel, (size(patch.kinetic_energy_targets, 2), Nz), _compute_patch_kinetic_energy!,
            energy_arrays, patch.kinetic_energy_targets, stride, levels_below, patch.velocity_samples, patch.velocity)

    isnothing(s.exchange) ? fill_halo_regions!(K) : exchange!(s.exchange, (K,))
    return nothing
end

#####
##### Tendency terms (u·∇u sign). `update_momentum_advection!` must have been called for these velocities.
#####

@inline Advection.U_dot_∇u(i, j, k, grid, scheme::VertexFramesVectorInvariant, U) = @inbounds (
    - scheme.reconstruction_geometry.vorticity_flux.u[i, j, k]
    + Advection.vertical_advection_U(i, j, k, grid, scheme, U)
    + δxᶠᶜᶜ(i, j, k, grid, scheme.reconstruction_geometry.kinetic_energy) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid))

@inline Advection.U_dot_∇v(i, j, k, grid, scheme::VertexFramesVectorInvariant, U) = @inbounds (
    - scheme.reconstruction_geometry.vorticity_flux.v[i, j, k]
    + Advection.vertical_advection_V(i, j, k, grid, scheme, U)
    + δyᶜᶠᶜ(i, j, k, grid, scheme.reconstruction_geometry.kinetic_energy) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid))

end # module
