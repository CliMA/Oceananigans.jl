using Oceananigans.Advection: implicit_advection_diagonal,
                              implicit_advection_lower_diagonal,
                              implicit_advection_upper_diagonal
using Oceananigans.BoundaryConditions: Bottom, ImmersedFacet, Top, implicit_flux_coefficient, needs_implicit_solver
using Oceananigans.Fields: location
using Oceananigans.Forcings: implicit_forcing_coefficient
using Oceananigans.Grids: Periodic, ZDirection, topology
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryCondition, ImmersedBoundaryGrid, immersed_inactive_node,
                                       immersed_peripheral_node
using Oceananigans.Operators: Δz⁻¹
using Oceananigans.RoundingTreatments: rounded_add!
using Oceananigans.Solvers: BatchedTridiagonalSolver, solve!, masked_multiply

const IBG = ImmersedBoundaryGrid

#####
##### implicit_step! interface
#####
##### Closures with `VerticallyImplicitTimeDiscretization` can define
#####
##### 1. "Coefficient extractors" `νz` and `κz` to support vertically-implicit
#####    treatment of a diffusive term iwth the form `∂z κz ∂z ϕ` for a variable `ϕ`.
#####    There are three extractors for momentum (`νz`) and one for tracers (`κz`)
#####    relevant to implicit vertical diffusion.
#####
##### 2. `implicit_linear_coefficient` to support the implicit treament of a _linear_ term.
#####

const c = Center()
const f = Face()
const C = Center
const F = Face

# Fallbacks: extend these function for `closure` to support.
@inline implicit_linear_coefficient(i, j, k, grid, args...) = zero(grid)

# General implementation
@inline νzᶠᶜᶠ(i, j, k, grid, args...) = zero(grid)
@inline νzᶜᶠᶠ(i, j, k, grid, args...) = zero(grid)
@inline νzᶜᶜᶜ(i, j, k, grid, args...) = zero(grid)
@inline κzᶜᶜᶠ(i, j, k, grid, args...) = zero(grid)

# Vertical momentum diffusivities: u, v, w
@inline ivd_diffusivity(i, j, k, grid, ::F, ::C, ::F, clo, K, id, clk, fields) = νzᶠᶜᶠ(i, j, k, grid, clo, K, id, clk, fields) * !inactive_node(i, j, k, grid, f, c, f)
@inline ivd_diffusivity(i, j, k, grid, ::C, ::F, ::F, clo, K, id, clk, fields) = νzᶜᶠᶠ(i, j, k, grid, clo, K, id, clk, fields) * !inactive_node(i, j, k, grid, c, f, f)
@inline ivd_diffusivity(i, j, k, grid, ::C, ::C, ::C, clo, K, id, clk, fields) = νzᶜᶜᶜ(i, j, k, grid, clo, K, id, clk, fields) * !inactive_node(i, j, k, grid, c, c, c)

# Tracer diffusivity
@inline ivd_diffusivity(i, j, k, grid, ::C, ::C, ::F, clo, K, id, clk, fields) = κzᶜᶜᶠ(i, j, k, grid, clo, K, id, clk, fields) * !inactive_node(i, j, k, grid, c, c, f)

#####
##### Batched Tridiagonal solver for implicit diffusion
#####

implicit_diffusion_solver(::ExplicitTimeDiscretization, args...; kwargs...) = nothing

#####
##### Solver kernel functions for tracers / horizontal velocities and for vertical velocities
##### Note: "ivd" stands for implicit vertical diffusion.
#####

# Tracers and horizontal velocities at cell centers in z
@inline function ivd_upper_diagonal(i, j, k, grid, closure, K, id, ℓx, ℓy, ::Center, Δt, clock, fields)
    closure_ij = getclosure(i, j, closure)
    κᵏ⁺¹     = ivd_diffusivity(i, j, k+1, grid, ℓx, ℓy, f, closure_ij, K, id, clock, fields)
    Δz⁻¹ᶜₖ   = Δz⁻¹(i, j, k,   grid, ℓx, ℓy, c)
    Δz⁻¹ᶠₖ₊₁ = Δz⁻¹(i, j, k+1, grid, ℓx, ℓy, f)
    du       = - Δt * κᵏ⁺¹ * (Δz⁻¹ᶜₖ * Δz⁻¹ᶠₖ₊₁)
    # The column end is excluded even on an `Open` side, whose boundary flux is explicit
    return du * !(peripheral_node(i, j, k+1, grid, ℓx, ℓy, f) | (k == grid.Nz))
end

@inline function ivd_lower_diagonal(i, j, k′, grid, closure, K, id, ℓx, ℓy, ::Center, Δt, clock, fields)
    k = k′ + 1 # Shift index to match LinearAlgebra.Tridiagonal indexing convenction
    closure_ij = getclosure(i, j, closure)
    κᵏ     = ivd_diffusivity(i, j, k, grid, ℓx, ℓy, f, closure_ij, K, id, clock, fields)
    Δz⁻¹ᶜₖ = Δz⁻¹(i, j, k, grid, ℓx, ℓy, c)
    Δz⁻¹ᶠₖ = Δz⁻¹(i, j, k, grid, ℓx, ℓy, f)
    dl     = - Δt * κᵏ * (Δz⁻¹ᶜₖ * Δz⁻¹ᶠₖ)

    # The flux through face k vanishes when that face lies on a boundary, which also makes the diagonal
    # correct. (Note we use LinearAlgebra.Tridiagonal indexing convention, so that lower_diagonal
    # should be defined for k′ = 1 ⋯ N-1.)
    return dl * !(peripheral_node(i, j, k, grid, ℓx, ℓy, f) | (k == 1))
end

#####
##### Vertical velocity kernel functions (at cell interfaces in z)
#####
##### Note: these coefficients are specific to vertically-bounded grids (and so is
##### the BatchedTridiagonalSolver).

@inline function ivd_upper_diagonal(i, j, k, grid, closure, K, id, ℓx, ℓy, ::Face, Δt, clock, fields)
    closure_ij = getclosure(i, j, closure)
    νᵏ     = ivd_diffusivity(i, j, k, grid, ℓx, ℓy, c, closure_ij, K, id, clock, fields)
    Δz⁻¹ᶜₖ = Δz⁻¹(i, j, k, grid, ℓx, ℓy, c)
    Δz⁻¹ᶠₖ = Δz⁻¹(i, j, k, grid, ℓx, ℓy, f)
    du     = - Δt * νᵏ * (Δz⁻¹ᶜₖ * Δz⁻¹ᶠₖ)
    # w = 0 on a face that lies on the bottom or on an immersed boundary, so its row is an identity row
    return du * !peripheral_node(i, j, k, grid, ℓx, ℓy, f)
end

# `dl(m)` multiplies `ϕ[m]` in row `m + 1`, and the viscous flux between faces `m` and `m + 1` sits at center `m`
@inline function ivd_lower_diagonal(i, j, m, grid, closure, K, id, ℓx, ℓy, ::Face, Δt, clock, fields)
    closure_ij = getclosure(i, j, closure)
    νᵐ       = ivd_diffusivity(i, j, m,   grid, ℓx, ℓy, c, closure_ij, K, id, clock, fields)
    Δz⁻¹ᶜₘ   = Δz⁻¹(i, j, m,   grid, ℓx, ℓy, c)
    Δz⁻¹ᶠₘ₊₁ = Δz⁻¹(i, j, m+1, grid, ℓx, ℓy, f)
    dl       = - Δt * νᵐ * (Δz⁻¹ᶜₘ * Δz⁻¹ᶠₘ₊₁)
    return dl * !peripheral_node(i, j, m+1, grid, ℓx, ℓy, f)
end

### Diagonal terms
@inline ivd_diagonal(i, j, k, grid, closure, K, id, ℓx, ℓy, ℓz, Δt, clock, fields) =
    one(grid) - Δt * _implicit_linear_coefficient(i, j, k,   grid, closure, K, id, ℓx, ℓy, ℓz, Δt, clock, fields) -
                              _ivd_upper_diagonal(i, j, k,   grid, closure, K, id, ℓx, ℓy, ℓz, Δt, clock, fields) -
                              _ivd_lower_diagonal(i, j, k-1, grid, closure, K, id, ℓx, ℓy, ℓz, Δt, clock, fields)


# Fallback for single closure. These coefficients are extended for tupled closures in `closure_tuples.jl`
@inline _implicit_linear_coefficient(i, j, k, grid, closure, K, id, ℓx, ℓy, ℓz, Δt, clock, fields) =
    implicit_linear_coefficient(i, j, k, grid, closure, K, id, ℓx, ℓy, ℓz, Δt, clock, fields)

@inline _ivd_upper_diagonal(i, j, k, grid, closure, K, id, ℓx, ℓy, ℓz, Δt, clock, fields) =
    ivd_upper_diagonal(i, j, k, grid, closure, K, id, ℓx, ℓy, ℓz, Δt, clock, fields)

@inline _ivd_lower_diagonal(i, j, k, grid, closure, K, id, ℓx, ℓy, ℓz, Δt, clock, fields) =
    ivd_lower_diagonal(i, j, k, grid, closure, K, id, ℓx, ℓy, ℓz, Δt, clock, fields)

# When closure is `nothing`, diffusion contributions are zero.
@inline _implicit_linear_coefficient(i, j, k, grid, ::Nothing, args...) = zero(grid)
@inline _ivd_upper_diagonal(i, j, k, grid, ::Nothing, args...) = zero(grid)
@inline _ivd_lower_diagonal(i, j, k, grid, ::Nothing, args...) = zero(grid)

#####
##### Implicit-explicit flux boundary conditions: the linear flux coefficient λ is embedded in the
##### boundary-cell diagonal (top: k = Nz, bottom: k = 1).
#####

# `ϕ` is the field being solved for; the coefficients see its boundary-cell value after the explicit step.
@inline function boundary_flux_diagonal(i, j, k, grid, ℓx, ℓy, ℓz, Δt, clk, fields, top_bc, bottom_bc, immersed_bc, ϕ)
    # Constant-folds away unless a boundary condition is implicit-explicit
    if !(needs_implicit_solver(top_bc) | needs_implicit_solver(bottom_bc) | needs_implicit_solver(immersed_bc))
        return zero(grid)
    end

    Nz    = size(grid, 3)
    Δz⁻¹ᵏ = Δz⁻¹(i, j, k, grid, ℓx, ℓy, ℓz)
    λᵗ    = implicit_flux_coefficient(top_bc,    Top(),    i, j, Nz, grid, ϕ, clk, fields)
    λᵇ    = implicit_flux_coefficient(bottom_bc, Bottom(), i, j, 1,  grid, ϕ, clk, fields)
    dᵗ    = ifelse(k == Nz,  Δt * λᵗ * Δz⁻¹ᵏ, zero(grid))  # top flux:     tendency −J/Δz
    dᵇ    = ifelse(k == 1,  -Δt * λᵇ * Δz⁻¹ᵏ, zero(grid))  # bottom flux:  tendency +J/Δz
    dⁱ    = immersed_flux_diagonal(i, j, k, grid, ℓx, ℓy, ℓz, Δt, clk, fields, immersed_bc, ϕ)
    return dᵗ + dᵇ + dⁱ
end

@inline immersed_flux_diagonal(i, j, k, grid, ℓx, ℓy, ℓz, Δt, clk, fields, immersed_bc, ϕ) = zero(grid)

@inline immersed_bottom_facet(i, j, k, grid, ℓx, ℓy, ::Center) = immersed_peripheral_node(i, j, k,   grid, ℓx, ℓy, f)
@inline    immersed_top_facet(i, j, k, grid, ℓx, ℓy, ::Center) = immersed_peripheral_node(i, j, k+1, grid, ℓx, ℓy, f)
@inline immersed_bottom_facet(i, j, k, grid, ℓx, ℓy, ::Face)   = immersed_peripheral_node(i, j, k-1, grid, ℓx, ℓy, c)
@inline    immersed_top_facet(i, j, k, grid, ℓx, ℓy, ::Face)   = immersed_peripheral_node(i, j, k,   grid, ℓx, ℓy, c)

# Immersed fluxes point along the inward-facing normal on every facet, so both immersed faces contribute
# `+J/Δz` to the tendency, unlike the domain top which contributes `-J/Δz`.
@inline function immersed_flux_diagonal(i, j, k, grid, ℓx, ℓy, ℓz, Δt, clk, fields, immersed_bc::ImmersedBoundaryCondition, ϕ)
    Δz⁻¹ᵏ = Δz⁻¹(i, j, k, grid, ℓx, ℓy, ℓz)
    active = !immersed_inactive_node(i, j, k, grid, ℓx, ℓy, ℓz)

    on_bottom = active & immersed_bottom_facet(i, j, k, grid, ℓx, ℓy, ℓz)
    on_top    = active &    immersed_top_facet(i, j, k, grid, ℓx, ℓy, ℓz)

    λᵇ = implicit_flux_coefficient(immersed_bc.bottom, ImmersedFacet(), i, j, k, grid, ϕ, clk, fields)
    λᵗ = implicit_flux_coefficient(immersed_bc.top,    ImmersedFacet(), i, j, k, grid, ϕ, clk, fields)

    return ifelse(on_bottom, -Δt * λᵇ * Δz⁻¹ᵏ, zero(grid)) +
           ifelse(on_top,    -Δt * λᵗ * Δz⁻¹ᵏ, zero(grid))
end

@inline function forcing_diagonal(i, j, k, grid, ℓx, ℓy, ℓz, Δt, clk, fields, forcing)
    # Constant-folds away unless the forcing is implicit
    needs_implicit_solver(forcing) || return zero(grid)
    L = implicit_forcing_coefficient(i, j, k, grid, forcing, clk, fields)
    return - Δt * L * !peripheral_node(i, j, k, grid, ℓx, ℓy, ℓz)
end

#####
##### Solver constructor
#####

struct VerticallyImplicitDiffusionLowerDiagonal end
struct VerticallyImplicitDiffusionDiagonal end
struct VerticallyImplicitDiffusionUpperDiagonal end

"""
$(TYPEDSIGNATURES)

Build tridiagonal solvers for the elliptic equations

```math
(1 - Δt ∂_z κ_z ∂_z - Δt L) cⁿ⁺¹ = c_★
```

and

```math
(1 - Δt ∂_z ν_z ∂_z - Δt L) wⁿ⁺¹ = w_★
```

where ``cⁿ⁺¹`` and ``c_★`` live at cell `Center`s in the vertical,
and ``wⁿ⁺¹`` and ``w_★`` live at cell `Face`s in the vertical.

The row of ``w`` on the bottom face, and on any immersed face, is an identity row since ``w = 0``
there; the top face is not part of the system, so its ``w`` enters the right hand side of row `Nz`.
On an `ImmersedBoundaryGrid`, the off-diagonals vanish across the immersed boundary, so the rows
of the inactive cells are decoupled from the active part of the column.
"""
function implicit_diffusion_solver(::VerticallyImplicitTimeDiscretization, grid)
    topo = topology(grid)

    topo[3] == Periodic && error("VerticallyImplicitTimeDiscretization can only be specified on " *
                                 "grids that are Bounded in the z-direction.")

    z_solver = BatchedTridiagonalSolver(grid;
                                        lower_diagonal = VerticallyImplicitDiffusionLowerDiagonal(),
                                        diagonal       = VerticallyImplicitDiffusionDiagonal(),
                                        upper_diagonal = VerticallyImplicitDiffusionUpperDiagonal())

    return z_solver
end

# Extend `get_coefficient` to retrieve `ivd_diagonal`, `_ivd_lower_diagonal` and `_ivd_upper_diagonal`.
# Note that we use the "periphery-aware" upper and lower diagonals. The trailing arguments are supplied
# by `implicit_step!` below. `density` selects volume-conserving (Boussinesq) versus
# density-weighted (mass-flux) advection coefficients.
@inline function Solvers.get_coefficient(i, j, k, grid, ::VerticallyImplicitDiffusionUpperDiagonal, p, ::ZDirection,
                                         clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields,
                                         advection, w, density, top_bc, bottom_bc, immersed_bc, ϕ, forcing)
    duκ = _ivd_upper_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    duw = implicit_advection_upper_diagonal(i, j, k, grid, advection, w, Δt, ℓx, ℓy, ℓz, density)
    return duκ + duw
end

@inline function Solvers.get_coefficient(i, j, k, grid, ::VerticallyImplicitDiffusionLowerDiagonal, p, ::ZDirection,
                                         clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields,
                                         advection, w, density, top_bc, bottom_bc, immersed_bc, ϕ, forcing)
    dlκ = _ivd_lower_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    dlw = implicit_advection_lower_diagonal(i, j, k, grid, advection, w, Δt, ℓx, ℓy, ℓz, density)
    return dlκ + dlw
end

@inline function Solvers.get_coefficient(i, j, k, grid, ::VerticallyImplicitDiffusionDiagonal, p, ::ZDirection,
                                         clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields,
                                         advection, w, density, top_bc, bottom_bc, immersed_bc, ϕ, forcing)
    dκ  = ivd_diagonal(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    dw  = implicit_advection_diagonal(i, j, k, grid, advection, w, Δt, ℓx, ℓy, ℓz, density)
    dbc = boundary_flux_diagonal(i, j, k, grid, ℓx, ℓy, ℓz, Δt, clk, fields, top_bc, bottom_bc, immersed_bc, ϕ)
    dF  = forcing_diagonal(i, j, k, grid, ℓx, ℓy, ℓz, Δt, clk, fields, forcing)
    return dκ + dw + dbc + dF
end

# The known w[Nz+1], nonzero with a free surface or an open top, enters the right hand side of row Nz
@inline function Solvers.get_coefficient(i, j, k, grid, f::AbstractArray{<:Any, 3}, p, d::ZDirection, clo, K, id, ℓx, ℓy, ℓz::Face, args...)
    Nz = size(grid, 3)
    cᴺ = Solvers.get_coefficient(i, j, Nz, grid, VerticallyImplicitDiffusionUpperDiagonal(), p, d, clo, K, id, ℓx, ℓy, ℓz, args...)
    return @inbounds f[i, j, k] - masked_multiply(cᴺ * (k == Nz), f[i, j, Nz+1])
end

#####
##### Implicit step functions
#####

is_vertically_implicit(closure) = TimeSteppers.time_discretization(closure) isa VerticallyImplicitTimeDiscretization

# The closures (and their fields) that are stepped implicitly: a closure tuple is filtered
# by recursion so that the result is a tuple whose length is known at compile time.
@inline vertically_implicit_closures(::Nothing, closure_fields) = nothing, nothing
@inline vertically_implicit_closures(closure, closure_fields) =
    is_vertically_implicit(closure) ? (closure, closure_fields) : (nothing, nothing)

@inline vertically_implicit_closures(::Tuple{}, ::Tuple{}) = (), ()

@inline function vertically_implicit_closures(closures::Tuple, closure_fields::Tuple)
    first_closures, first_fields = vertically_implicit_closure_tuple(first(closures), first(closure_fields))
    other_closures, other_fields = vertically_implicit_closures(Base.tail(closures), Base.tail(closure_fields))
    return (first_closures..., other_closures...), (first_fields..., other_fields...)
end

@inline vertically_implicit_closure_tuple(closure, closure_fields) =
    is_vertically_implicit(closure) ? ((closure,), (closure_fields,)) : ((), ())

"""
$(TYPEDSIGNATURES)

Initialize the right hand side array `solver.batched_tridiagonal_solver.f`, and then solve the
tridiagonal system for vertically-implicit diffusion, passing the arguments into the coefficient
functions that return coefficients of the lower diagonal, diagonal, and upper diagonal of the
resulting tridiagonal system.

`advection` and `velocities` add the implicit vertical-advection contribution of an adaptive-implicit
scheme; `density` selects density-weighted coefficients for mass-flux (anelastic / compressible)
models, while `nothing` keeps the volume-conserving Boussinesq behavior. `forcing` adds the
linear coefficient of an implicit `Relaxation` to the diagonal.

With a `rounding` treatment, the system is solved for the increment `δ` of `field` in `increment`,
`A δ = (I - A) field`, and `δ` is added to `field` with `rounded_add!(residual, rounding, ..., key)`.
"""
function TimeSteppers.implicit_step!(field::Field,
                                     implicit_solver::BatchedTridiagonalSolver,
                                     closure, closure_fields, tracer_index,
                                     clock, fields, Δt,
                                     advection=nothing, velocities=nothing, density=nothing, forcing=nothing;
                                     rounding=nothing, key=nothing, residual=nothing, increment=nothing)

    vi_closure, vi_closure_fields = vertically_implicit_closures(closure, closure_fields)

    if vi_closure === ()
        vi_closure = nothing
        vi_closure_fields = nothing
    end

    bcs = field.boundary_conditions
    isnothing(vi_closure) && !needs_implicit_solver(advection) && !needs_implicit_solver(bcs) && !needs_implicit_solver(forcing) && return nothing

    LX, LY, LZ = location(field)
    w = isnothing(velocities) ? nothing : velocities.w

    args = (vi_closure, vi_closure_fields, tracer_index,
            LX(), LY(), LZ(), Δt, clock, fields,
            advection, w, density, bcs.top, bcs.bottom, bcs.immersed, field, forcing)

    return solve_implicit_step!(rounding, field, implicit_solver, args, key, residual, increment)
end

solve_implicit_step!(::Nothing, field, implicit_solver, args, key, residual, increment) = solve!(field, implicit_solver, field, args...)

function solve_implicit_step!(rounding, field, implicit_solver, args, key, residual, increment)
    grid = implicit_solver.grid
    arch = Architectures.architecture(grid)

    launch!(arch, grid, :xyz, _compute_implicit_increment_source!, increment, grid, args, residual)
    solve!(increment, implicit_solver, increment, args...)
    launch!(arch, grid, :xyz, _add_implicit_increment!, field, increment, rounding, key, residual)

    return nothing
end

@inline residual_difference(::Nothing, i, j, k⁺, k) = 0
@inline residual_difference(r, i, j, k⁺, k) = @inbounds r[i, j, k⁺] - r[i, j, k]

# Row k of b = (I - A) ϕ, with the diffusive fluxes written with differences of ϕ and of its residual r
@kernel function _compute_implicit_increment_source!(b, grid, args, r)
    i, j, k = @index(Global, NTuple)
    clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields, advection, w, density, top_bc, bottom_bc, immersed_bc, ϕ, forcing = args

    duκ = _ivd_upper_diagonal(i, j, k,   grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    dlκ = _ivd_lower_diagonal(i, j, k-1, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    duw = implicit_advection_upper_diagonal(i, j, k,   grid, advection, w, Δt, ℓx, ℓy, ℓz, density)
    dlw = implicit_advection_lower_diagonal(i, j, k-1, grid, advection, w, Δt, ℓx, ℓy, ℓz, density)

    dL  = - Δt * _implicit_linear_coefficient(i, j, k, grid, clo, K, id, ℓx, ℓy, ℓz, Δt, clk, fields)
    dw  = implicit_advection_diagonal(i, j, k, grid, advection, w, Δt, ℓx, ℓy, ℓz, density)
    dbc = boundary_flux_diagonal(i, j, k, grid, ℓx, ℓy, ℓz, Δt, clk, fields, top_bc, bottom_bc, immersed_bc, ϕ)
    dF  = forcing_diagonal(i, j, k, grid, ℓx, ℓy, ℓz, Δt, clk, fields, forcing)

    @inbounds begin
        ϕ⁻, ϕᵏ, ϕ⁺ = ϕ[i, j, k-1], ϕ[i, j, k], ϕ[i, j, k+1]
        δϕ⁺ = (ϕ⁺ - ϕᵏ) + residual_difference(r, i, j, k+1, k)
        δϕ⁻ = (ϕ⁻ - ϕᵏ) + residual_difference(r, i, j, k-1, k)
        b[i, j, k] = - masked_multiply(duκ, δϕ⁺) - masked_multiply(dlκ, δϕ⁻) -
                       masked_multiply(duw, ϕ⁺) - masked_multiply(dlw, ϕ⁻) - masked_multiply(dL + dw + dbc + dF, ϕᵏ)
    end
end

@kernel function _add_implicit_increment!(c, δ, rounding, key, residual)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = rounded_add!(residual, rounding, c[i, j, k], δ[i, j, k], i, j, k, key)
end
