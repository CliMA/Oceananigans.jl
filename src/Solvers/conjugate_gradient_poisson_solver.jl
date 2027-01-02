using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Architectures: device
using Oceananigans.BoundaryConditions: FieldBoundaryConditions
using Oceananigans.Fields: Field, condition_operand, conditional_length
using Oceananigans.Grids: Center
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Operators: V⁻¹ᶜᶜᶜ, Ax_∂xᶠᶜᶜ, Axᶠᶜᶜ, Ay_∂yᶜᶠᶜ, Ayᶜᶠᶜ, Az_∂zᶜᶜᶠ,
                              Azᶜᶜᶠ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ, Δz⁻¹ᶜᶜᶠ, Δzᵃᵃᶠ, δxᶜᶜᶜ, δyᶜᶜᶜ, δzᶜᶜᶜ
using KernelAbstractions: @localmem, @synchronize, StaticSize

#####
##### Volume-inverse-weighted residual norm
#####
##### The V∇² residuals scale with cell volume, so convergence is measured with ||V⁻¹r||
##### instead of ||r|| to make the criterion independent of cell volume.
#####

struct VolumeInverseNorm{G}
    grid :: G
end

@inline volume_inverse_weighted(i, j, k, grid, r) = @inbounds r[i, j, k] * V⁻¹ᶜᶜᶜ(i, j, k, grid)

function (vin::VolumeInverseNorm)(r)
    V⁻¹r = KernelFunctionOperation{Center, Center, Center}(volume_inverse_weighted, vin.grid, r)
    return norm(V⁻¹r)
end

Base.summary(::VolumeInverseNorm) = "VolumeInverseNorm"

struct ConjugateGradientPoissonSolver{G, R, S}
    grid :: G
    right_hand_side :: R
    conjugate_gradient_solver :: S
end

Architectures.architecture(solver::ConjugateGradientPoissonSolver) = architecture(solver.grid)
iteration(cgps::ConjugateGradientPoissonSolver) = iteration(cgps.conjugate_gradient_solver)

Base.summary(ips::ConjugateGradientPoissonSolver) =
    "ConjugateGradientPoissonSolver with $(summary(ips.conjugate_gradient_solver.preconditioner)) on $(summary(ips.grid))"

function Base.show(io::IO, ips::ConjugateGradientPoissonSolver)
    A = architecture(ips.grid)
    print(io, "ConjugateGradientPoissonSolver:", '\n',
              "├── grid: ", summary(ips.grid), '\n',
              "└── conjugate_gradient_solver: ", summary(ips.conjugate_gradient_solver), '\n',
              "    ├── maxiter: ", prettysummary(ips.conjugate_gradient_solver.maxiter), '\n',
              "    ├── reltol: ", prettysummary(ips.conjugate_gradient_solver.reltol), '\n',
              "    ├── abstol: ", prettysummary(ips.conjugate_gradient_solver.abstol), '\n',
              "    ├── preconditioner: ", prettysummary(ips.conjugate_gradient_solver.preconditioner), '\n',
              "    └── iteration: ", prettysummary(ips.conjugate_gradient_solver.iteration))
end

@inline function V∇²ᶜᶜᶜ(i, j, k, grid, c)
    return δxᶜᶜᶜ(i, j, k, grid, Ax_∂xᶠᶜᶜ, c) +
           δyᶜᶜᶜ(i, j, k, grid, Ay_∂yᶜᶠᶜ, c) +
           δzᶜᶜᶜ(i, j, k, grid, Az_∂zᶜᶜᶠ, c)
end

@inline symmetric_laplacian(i, j, k, grid, ϕ, ::Nothing) = V∇²ᶜᶜᶜ(i, j, k, grid, ϕ)

# With a free surface, the top flux is the homogeneous Robin flux -Az ϕ / (g Δt² + Δzᶠ / 2)
@inline function symmetric_laplacian(i, j, k, grid, ϕ, gΔt²)
    Nz = grid.Nz
    Δzᶠ = Δzᵃᵃᶠ(i, j, Nz+1, grid)
    Az = Azᶜᶜᶠ(i, j, Nz+1, grid)
    @inbounds begin
        halo_flux = Az * (ϕ[i, j, Nz+1] - ϕ[i, j, Nz]) / Δzᶠ
        robin_flux = - Az * ϕ[i, j, Nz] / (gΔt² + Δzᶠ / 2)
    end
    top = (k == Nz) & !inactive_cell(i, j, Nz, grid)
    return V∇²ᶜᶜᶜ(i, j, k, grid, ϕ) + ifelse(top, robin_flux - halo_flux, zero(grid))
end

@kernel function _symmetric_laplacian_operator!(∇²ϕ, grid, ϕ, gΔt²)
    i, j, k = @index(Global, NTuple)
    @inbounds ∇²ϕ[i, j, k] = symmetric_laplacian(i, j, k, grid, ϕ, gΔt²)
end

function compute_symmetric_laplacian!(∇²ϕ, ϕ, gΔt² = nothing)
    grid = ϕ.grid
    arch = architecture(grid)
    fill_halo_regions!(ϕ)
    launch!(arch, grid, :xyz, _symmetric_laplacian_operator!, ∇²ϕ, grid, ϕ, gΔt²)
    return nothing
end

#####
##### Zero-mean gauge condition
#####

struct ZeroMeanGaugeCondition{S, P, V, N}
    solution_sum :: S
    residual_sum :: S
    laplacian_partial_sums :: P
    residual_partial_sums :: P
    laplacian_sums :: V
    residual_sums :: V
    number_of_active_cells :: N
end

"""
$(TYPEDSIGNATURES)

Return a gauge condition for the `ConjugateGradientPoissonSolver` on `grid`, which
subtracts the mean over the active cells of `grid` from the solution and from the residual
after every iteration.

The fused iteration of the `ConjugateGradientPoissonSolver` accumulates the sums it needs
in the kernels that write `q = A p` and update `x` and `r`. Every thread sums one segment of a column,
every workgroup adds its threads' sums into `laplacian_partial_sums` (`p ⋅ q`, `Σp`, `Σq`)
or `residual_partial_sums` (`Σx`, `Σr`, `r ⋅ r`, `‖V⁻¹r‖²`), and one workgroup reduces those
into `laplacian_sums` and `residual_sums`.
"""
function ZeroMeanGaugeCondition(grid)
    solution_sum = Field{Nothing, Nothing, Nothing}(grid)
    residual_sum = Field{Nothing, Nothing, Nothing}(grid)

    workgroups = column_workgroups(grid)
    laplacian_partial_sums = zeros(grid, workgroups, 3)
    residual_partial_sums = zeros(grid, workgroups, 4)
    laplacian_sums = zeros(grid, 1, 3)
    residual_sums = zeros(grid, 1, 4)

    # The normalization of `mean(c)` for a field `c` at cell centers
    c = CenterField(grid)
    number_of_active_cells = conditional_length(condition_operand(identity, c, nothing, 0))

    return ZeroMeanGaugeCondition(solution_sum, residual_sum,
                                  laplacian_partial_sums, residual_partial_sums,
                                  laplacian_sums, residual_sums,
                                  number_of_active_cells)
end

function (gauge::ZeroMeanGaugeCondition)(x, r)
    grid = x.grid
    arch = architecture(grid)

    Σx = sum!(gauge.solution_sum, x)
    Σr = sum!(gauge.residual_sum, r)

    launch!(arch, grid, :xyz, _subtract_means_and_mask!, x, r, grid, Σx, Σr, gauge.number_of_active_cells)

    return nothing
end

@kernel function _subtract_means_and_mask!(x, r, grid, Σx, Σr, number_of_active_cells)
    i, j, k = @index(Global, NTuple)
    active = !inactive_cell(i, j, k, grid)

    @inbounds begin
        x̄ = Σx[1, 1, 1] / number_of_active_cells
        r̄ = Σr[1, 1, 1] / number_of_active_cells
        x[i, j, k] = (x[i, j, k] - x̄) * active
        r[i, j, k] = (r[i, j, k] - r̄) * active
    end
end

#####
##### No gauge condition, for a Poisson equation whose solution is unique (e.g. with a free surface)
#####

struct NoGaugeCondition{P, V}
    laplacian_partial_sums :: P
    residual_partial_sums :: P
    laplacian_sums :: V
    residual_sums :: V
end

function NoGaugeCondition(grid)
    workgroups = column_workgroups(grid)
    return NoGaugeCondition(zeros(grid, workgroups, 3), zeros(grid, workgroups, 4), zeros(grid, 1, 3), zeros(grid, 1, 4))
end

(::NoGaugeCondition)(x, r) = nothing

number_of_active_cells(gauge::ZeroMeanGaugeCondition) = gauge.number_of_active_cells
number_of_active_cells(::NoGaugeCondition) = nothing

@inline active_mean(Σ, number_of_active_cells) = Σ / number_of_active_cells
@inline active_mean(Σ, ::Nothing) = zero(Σ)

#####
##### Fused iteration: the Laplacian kernel accumulates p ⋅ q, Σp and Σq while it writes q, and
##### the update kernel applies the gauge and the mask while it writes x and r, accumulating
##### Σx, Σr, r ⋅ r and ‖V⁻¹r‖². One thread sums one segment of a column.
#####

const FusedPoissonSolver = ConjugateGradientSolver{<:Any, <:Any, typeof(compute_symmetric_laplacian!), <:Any, <:Any, <:Any, <:Any,
                                                   <:Union{ZeroMeanGaugeCondition, NoGaugeCondition}, <:VolumeInverseNorm, <:Any}

const reduction_workgroup_size = 256

# Enough column segments for the fused kernels to launch about 2^20 threads
@inline column_segments(grid) = clamp(cld(2^20, size(grid, 1) * size(grid, 2)), 1, cld(size(grid, 3), 16))

@inline column_workgroups(grid) = cld(size(grid, 1) * size(grid, 2) * column_segments(grid), reduction_workgroup_size)

# The fused kernels launch over the column segments in one dimension, so consecutive threads read consecutive i.
# The launch is padded to whole workgroups, and the padding threads get an empty k-range.
function launch_columns!(arch, grid, kernel!, args...)
    workgroup = StaticSize((reduction_workgroup_size,))
    worksize = StaticSize((column_workgroups(grid) * reduction_workgroup_size,))
    kernel!(device(arch), workgroup, worksize)(args...)
    return nothing
end

@inline function column_indices(n, grid)
    Nx, Ny, Nz = size(grid)
    S = column_segments(grid)
    L = cld(Nz, S)
    s = (n - 1) ÷ (Nx * Ny) + 1
    return (n - 1) % Nx + 1, (n - 1) ÷ Nx % Ny + 1, (s - 1) * L + 1:ifelse(n <= Nx * Ny * S, min(s * L, Nz), 0)
end

# Thread m adds the m-th sum of the workgroup's threads into partial_sums[g, m]
@inline function add_workgroup_sums!(partial_sums, workgroup_sums, g, m)
    if m <= size(partial_sums, 2)
        Σ = zero(eltype(partial_sums))
        for t in 1:reduction_workgroup_size
            @inbounds Σ += workgroup_sums[t, m]
        end
        @inbounds partial_sums[g, m] = Σ
    end
    return nothing
end

@kernel function _initialize_residual!(partial_sums, r, grid, x, b, q)
    n = @index(Global, Linear)
    t = @index(Local, Linear)
    g = @index(Group, Linear)
    i, j, ks = column_indices(n, grid)
    workgroup_sums = @localmem eltype(partial_sums) (reduction_workgroup_size, 4)
    FT = eltype(partial_sums)
    Σx = Σr = rᵀr = n² = zero(FT)

    for k in ks
        @inbounds begin
            active = !inactive_cell(i, j, k, grid)
            rᵢ = b[i, j, k] - q[i, j, k]
            r[i, j, k] = rᵢ
            V⁻¹rᵢ = rᵢ * V⁻¹ᶜᶜᶜ(i, j, k, grid)
            Σx   += x[i, j, k] * active
            Σr   += rᵢ * active
            rᵀr  += rᵢ * rᵢ * active
            n²   += V⁻¹rᵢ * V⁻¹rᵢ * active
        end
    end

    @inbounds begin
        workgroup_sums[t, 1] = Σx
        workgroup_sums[t, 2] = Σr
        workgroup_sums[t, 3] = rᵀr
        workgroup_sums[t, 4] = n²
    end

    @synchronize
    add_workgroup_sums!(partial_sums, workgroup_sums, g, t)
end

@kernel function _symmetric_laplacian_with_sums!(partial_sums, q, grid, p, gΔt²)
    n = @index(Global, Linear)
    t = @index(Local, Linear)
    g = @index(Group, Linear)
    i, j, ks = column_indices(n, grid)
    workgroup_sums = @localmem eltype(partial_sums) (reduction_workgroup_size, 3)
    FT = eltype(partial_sums)
    pᵀq = Σp = Σq = zero(FT)

    for k in ks
        @inbounds begin
            active = !inactive_cell(i, j, k, grid)
            pᵢ = p[i, j, k]
            qᵢ = symmetric_laplacian(i, j, k, grid, p, gΔt²)
            q[i, j, k] = qᵢ
            pᵀq += pᵢ * qᵢ * active
            Σp  += pᵢ * active
            Σq  += qᵢ * active
        end
    end

    @inbounds begin
        workgroup_sums[t, 1] = pᵀq
        workgroup_sums[t, 2] = Σp
        workgroup_sums[t, 3] = Σq
    end

    @synchronize
    add_workgroup_sums!(partial_sums, workgroup_sums, g, t)
end

@kernel function _update_search_direction!(p, z, ρ, ρⁱ⁻¹, iteration)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        β = ρ[1] / ρⁱ⁻¹[1]
        zᵢ = z[i, j, k]
        p[i, j, k] = ifelse(iteration == 0, zᵢ, zᵢ + β * p[i, j, k])
    end
end

@kernel function _update_solution_and_residual!(partial_sums, x, r, grid, p, q, ρ, ρⁱ⁻¹, laplacian_sums, residual_sums, number_of_active_cells)
    n = @index(Global, Linear)
    t = @index(Local, Linear)
    g = @index(Group, Linear)
    i, j, ks = column_indices(n, grid)
    workgroup_sums = @localmem eltype(partial_sums) (reduction_workgroup_size, 4)
    FT = eltype(partial_sums)
    Σx = Σr = rᵀr = n² = zero(FT)

    @inbounds begin
        a = ρ[1] / laplacian_sums[1]
        x̄ = active_mean(residual_sums[1] + a * laplacian_sums[2], number_of_active_cells)
        r̄ = active_mean(residual_sums[2] - a * laplacian_sums[3], number_of_active_cells)

        # Without a preconditioner ρ lives in the residual sums, which this kernel's reduction overwrites
        n == 1 && (ρⁱ⁻¹[1] = ρ[1])
    end

    for k in ks
        @inbounds begin
            active = !inactive_cell(i, j, k, grid)
            xᵢ = (x[i, j, k] + a * p[i, j, k] - x̄) * active
            rᵢ = (r[i, j, k] - a * q[i, j, k] - r̄) * active
            x[i, j, k] = xᵢ
            r[i, j, k] = rᵢ
            V⁻¹rᵢ = rᵢ * V⁻¹ᶜᶜᶜ(i, j, k, grid)
            Σx  += xᵢ
            Σr  += rᵢ
            rᵀr += rᵢ * rᵢ
            n²  += V⁻¹rᵢ * V⁻¹rᵢ
        end
    end

    @inbounds begin
        workgroup_sums[t, 1] = Σx
        workgroup_sums[t, 2] = Σr
        workgroup_sums[t, 3] = rᵀr
        workgroup_sums[t, 4] = n²
    end

    @synchronize
    add_workgroup_sums!(partial_sums, workgroup_sums, g, t)
end

@kernel function _column_dot!(partial_sums, grid, a, b)
    n = @index(Global, Linear)
    t = @index(Local, Linear)
    g = @index(Group, Linear)
    i, j, ks = column_indices(n, grid)
    workgroup_sums = @localmem eltype(partial_sums) (reduction_workgroup_size, 1)
    aᵀb = zero(eltype(partial_sums))

    for k in ks
        @inbounds aᵀb += a[i, j, k] * b[i, j, k] * !inactive_cell(i, j, k, grid)
    end

    @inbounds workgroup_sums[t, 1] = aᵀb

    @synchronize
    add_workgroup_sums!(partial_sums, workgroup_sums, g, t)
end

# One workgroup adds the workgroups' sums in a fixed order, so the result is deterministic
@kernel function _reduce_partial_sums!(sums, partial_sums)
    t = @index(Local, Linear)
    workgroup_sums = @localmem eltype(sums) (reduction_workgroup_size, 4)

    for m in 1:size(partial_sums, 2)
        Σ = zero(eltype(sums))
        for g in t:reduction_workgroup_size:size(partial_sums, 1)
            @inbounds Σ += partial_sums[g, m]
        end
        @inbounds workgroup_sums[t, m] = Σ
    end

    @synchronize
    add_workgroup_sums!(sums, workgroup_sums, 1, t)
end

function reduce_partial_sums!(sums, partial_sums, arch)
    workgroup = StaticSize((reduction_workgroup_size,))
    _reduce_partial_sums!(device(arch), workgroup, workgroup)(sums, partial_sums)
    return sums
end

function initialize_solution!(q, x, b, solver::FusedPoissonSolver, gΔt² = nothing)
    r = solver.residual
    grid = r.grid
    arch = architecture(grid)
    gauge = solver.enforce_gauge_condition!
    partial_sums = gauge.residual_partial_sums

    compute_symmetric_laplacian!(q, x, gΔt²)
    launch_columns!(arch, grid, _initialize_residual!, partial_sums, r, grid, x, b, q)
    reduce_partial_sums!(gauge.residual_sums, partial_sums, arch)

    return nothing
end

function iterate!(x, solver::FusedPoissonSolver, b, gΔt² = nothing)
    r = solver.residual
    p = solver.search_direction
    q = solver.linear_operator_product
    grid = r.grid
    arch = architecture(grid)
    gauge = solver.enforce_gauge_condition!

    # Preconditioned:   z = P * r, ρ = z ⋅ r
    # Unpreconditioned: z = r, so ρ = r ⋅ r is already in the residual sums
    z = precondition!(solver.preconditioner_product, solver.preconditioner, r)
    if z === r
        ρ = view(gauge.residual_sums, 3:3)
    else
        partial_sums = view(gauge.laplacian_partial_sums, :, 1:1)
        launch_columns!(arch, grid, _column_dot!, partial_sums, grid, z, r)
        ρ = reduce_partial_sums!(solver.ρ, partial_sums, arch)
    end

    launch!(arch, grid, :xyz, _update_search_direction!, p, z, ρ, solver.ρⁱ⁻¹, solver.iteration)
    fill_halo_regions!(p)

    partial_sums = gauge.laplacian_partial_sums
    launch_columns!(arch, grid, _symmetric_laplacian_with_sums!, partial_sums, q, grid, p, gΔt²)
    reduce_partial_sums!(gauge.laplacian_sums, partial_sums, arch)

    partial_sums = gauge.residual_partial_sums
    launch_columns!(arch, grid, _update_solution_and_residual!,
                    partial_sums, x, r, grid, p, q, ρ, solver.ρⁱ⁻¹, gauge.laplacian_sums, gauge.residual_sums, number_of_active_cells(gauge))
    reduce_partial_sums!(gauge.residual_sums, partial_sums, arch)

    solver.iteration += 1

    return nothing
end

function iterating(solver::FusedPoissonSolver, tolerance)
    solver.iteration >= solver.maxiter && return false
    n² = @allowscalar solver.enforce_gauge_condition!.residual_sums[4]
    return sqrt(n²) > tolerance
end

struct DefaultPreconditioner end

"""
$(SIGNATURES)

Creates a `ConjugateGradientPoissonSolver` on `grid` using a `preconditioner`.
`ConjugateGradientPoissonSolver` is iterative, and will stop when both the relative error in the
pressure solution is smaller than `reltol` and the absolute error is smaller than `abstol`. Other
keyword arguments are passed to `ConjugateGradientSolver`.

Convergence is measured using a volume-inverse-weighted residual norm, `||V⁻¹r||₂`, which
normalizes out the cell volume scaling introduced by the symmetric volume-weighted Laplacian
operator `V∇²`. This makes convergence behavior independent of cell volume.

The Poisson solver has a zero mean gauge condition enforced with
`enforce_gauge_condition! = ZeroMeanGaugeCondition(grid)`,
which pins the pressure field to have a mean of zero.
This is because the pressure field is defined only up to an arbitrary constant, and the zero mean gauge condition
is a common choice to remove this degree of freedom.
"""
function ConjugateGradientPoissonSolver(grid;
                                        preconditioner = DefaultPreconditioner(),
                                        reltol = sqrt(eps(grid)),
                                        abstol = sqrt(eps(grid)),
                                        top_bc = nothing,
                                        enforce_gauge_condition! = isnothing(top_bc) ? ZeroMeanGaugeCondition(grid) : NoGaugeCondition(grid),
                                        kw...)

    if preconditioner isa DefaultPreconditioner # try to make a useful default
        if grid isa ImmersedBoundaryGrid && grid.underlying_grid isa GridWithFFTSolver
            preconditioner = fft_poisson_solver(grid.underlying_grid)
        else
            preconditioner = DiagonallyDominantPreconditioner(grid)
        end
    end

    if isnothing(top_bc)
        rhs = CenterField(grid)
    else
        pressure_bcs = FieldBoundaryConditions(grid, (Center(), Center(), Center()), top=top_bc)
        rhs = CenterField(grid; boundary_conditions=pressure_bcs)
    end

    volume_inverse_norm = VolumeInverseNorm(grid)

    conjugate_gradient_solver = ConjugateGradientSolver(compute_symmetric_laplacian!;
                                                        reltol,
                                                        abstol,
                                                        preconditioner,
                                                        template_field = rhs,
                                                        enforce_gauge_condition!,
                                                        residual_norm = volume_inverse_norm,
                                                        kw...)

    return ConjugateGradientPoissonSolver(grid, rhs, conjugate_gradient_solver)
end

#####
##### A preconditioner based on the FFT solver
#####

@kernel function fft_preconditioner_rhs!(preconditioner_rhs, rhs, grid)
    i, j, k = @index(Global, NTuple)
    @inbounds preconditioner_rhs[i, j, k] = rhs[i, j, k] * V⁻¹ᶜᶜᶜ(i, j, k, grid)
end

const FFTBasedPreconditioner = Union{FFTBasedPoissonSolver, FourierTridiagonalPoissonSolver}

function compute_preconditioner_rhs!(solver::FFTBasedPreconditioner, rhs)
    grid = solver.grid
    arch = architecture(grid)
    launch!(arch, grid, :xyz, fft_preconditioner_rhs!, solver.storage, rhs, grid)
    return nothing
end

@inline function precondition!(p, preconditioner::FFTBasedPreconditioner, r, args...)
    compute_preconditioner_rhs!(preconditioner, r)
    solve!(p, preconditioner, preconditioner.storage)
    return p
end

#####
##### The "DiagonallyDominantPreconditioner" (Marshall et al 1997)
#####

struct DiagonallyDominantPreconditioner{D, X, Y, Z}
    diagonal :: D
    x_weights :: X
    y_weights :: Y
    z_weights :: Z
end

Base.summary(::DiagonallyDominantPreconditioner) = "DiagonallyDominantPreconditioner"

"""
    DiagonallyDominantPreconditioner(grid)

Construct an approximate-inverse preconditioner for the `ConjugateGradientPoissonSolver` that extends
to three dimensions the preconditioner that MITgcm uses for its two-dimensional surface pressure
equation ([Marshall et al., 1997](@cite Marshall97FV), §4.2.1). It is applied in one sweep over the
seven-point stencil of the symmetric volume-weighted Laplacian `V∇²`,

```math
p_c = \\frac{r_c}{A_c} - \\sum_n \\frac{a_n}{\\left [ θ \\left ( A_c + A_n \\right ) \\right ]^2} \\, r_n ,
```

where the sum runs over the six neighbors `n` of cell `c`, `aₙ` is the area of the shared face divided by
the distance between the cell centers, `A = -Σₙ aₙ` is the diagonal of `V∇²`, and `θ = 0.51`.
Coefficients of faces on domain and immersed boundaries are zero. The coefficients are computed once, when the
preconditioner is constructed.

In general, using the FFT preconditioner is recommended as it requires much fewer iterations.

References
==========
* Marshall, J., Adcroft, A., Hill, C., Perelman, L., & Heisey, C. (1997). "A finite-volume,
  incompressible Navier Stokes model for studies of the ocean on parallel computers."
  Journal of Geophysical Research: Oceans, 102(C3), 5753-5766.
"""
function DiagonallyDominantPreconditioner(grid::AbstractGrid)
    arch = architecture(grid)
    diagonal = CenterField(grid)
    launch!(arch, grid, :xyz, _compute_laplacian_diagonal!, diagonal, grid)
    fill_halo_regions!(diagonal)

    weights = (XFaceField(grid), YFaceField(grid), ZFaceField(grid))
    launch!(arch, grid, :xyz, _compute_neighbor_weights!, weights..., grid, diagonal)
    fill_halo_regions!(weights)

    return DiagonallyDominantPreconditioner(diagonal, weights...)
end

@inline function precondition!(p, preconditioner::DiagonallyDominantPreconditioner, r, args...)
    grid = r.grid
    arch = architecture(p)
    fill_halo_regions!(r)
    launch!(arch, grid, :xyz, _diagonally_dominant_precondition!, p, r,
            preconditioner.diagonal, preconditioner.x_weights, preconditioner.y_weights, preconditioner.z_weights)

    return p
end

# Off-diagonal coefficients of V∇², which vanish on domain and immersed boundaries and along directions with a single cell
@inline Ax⁻(i, j, k, grid) = ifelse((grid.Nx == 1) | inactive_cell(i-1, j, k, grid), zero(grid), Axᶠᶜᶜ(i,   j, k, grid) * Δx⁻¹ᶠᶜᶜ(i,   j, k, grid))
@inline Ax⁺(i, j, k, grid) = ifelse((grid.Nx == 1) | inactive_cell(i+1, j, k, grid), zero(grid), Axᶠᶜᶜ(i+1, j, k, grid) * Δx⁻¹ᶠᶜᶜ(i+1, j, k, grid))
@inline Ay⁻(i, j, k, grid) = ifelse((grid.Ny == 1) | inactive_cell(i, j-1, k, grid), zero(grid), Ayᶜᶠᶜ(i, j,   k, grid) * Δy⁻¹ᶜᶠᶜ(i, j,   k, grid))
@inline Ay⁺(i, j, k, grid) = ifelse((grid.Ny == 1) | inactive_cell(i, j+1, k, grid), zero(grid), Ayᶜᶠᶜ(i, j+1, k, grid) * Δy⁻¹ᶜᶠᶜ(i, j+1, k, grid))
@inline Az⁻(i, j, k, grid) = ifelse(inactive_cell(i, j, k-1, grid), zero(grid), Azᶜᶜᶠ(i, j, k,   grid) * Δz⁻¹ᶜᶜᶠ(i, j, k,   grid))
@inline Az⁺(i, j, k, grid) = ifelse(inactive_cell(i, j, k+1, grid), zero(grid), Azᶜᶜᶠ(i, j, k+1, grid) * Δz⁻¹ᶜᶜᶠ(i, j, k+1, grid))

# Diagonal of V∇², or -1 in inactive cells and in cells without active neighbors
@inline function laplacian_diagonal(i, j, k, grid)
    Σa = Ax⁻(i, j, k, grid) + Ax⁺(i, j, k, grid) +
         Ay⁻(i, j, k, grid) + Ay⁺(i, j, k, grid) +
         Az⁻(i, j, k, grid) + Az⁺(i, j, k, grid)

    return ifelse(inactive_cell(i, j, k, grid) | iszero(Σa), -one(grid), -Σa)
end

@kernel function _compute_laplacian_diagonal!(diagonal, grid)
    i, j, k = @index(Global, NTuple)
    @inbounds diagonal[i, j, k] = laplacian_diagonal(i, j, k, grid)
end

@inline neighbor_weight(a, Aᶜ, Aⁿ) = a / (convert(typeof(a), 51//100) * (Aᶜ + Aⁿ))^2

@kernel function _compute_neighbor_weights!(wx, wy, wz, grid, A)
    i, j, k = @index(Global, NTuple)
    active = !inactive_cell(i, j, k, grid)

    @inbounds begin
        wx[i, j, k] = active * neighbor_weight(Ax⁻(i, j, k, grid), A[i, j, k], A[i-1, j, k])
        wy[i, j, k] = active * neighbor_weight(Ay⁻(i, j, k, grid), A[i, j, k], A[i, j-1, k])
        wz[i, j, k] = active * neighbor_weight(Az⁻(i, j, k, grid), A[i, j, k], A[i, j, k-1])
    end
end

@kernel function _diagonally_dominant_precondition!(p, r, A, wx, wy, wz)
    i, j, k = @index(Global, NTuple)
    @inbounds p[i, j, k] = r[i, j, k] / A[i, j, k] -
                           wx[i, j, k] * r[i-1, j, k] - wx[i+1, j, k] * r[i+1, j, k] -
                           wy[i, j, k] * r[i, j-1, k] - wy[i, j+1, k] * r[i, j+1, k] -
                           wz[i, j, k] * r[i, j, k-1] - wz[i, j, k+1] * r[i, j, k+1]
end

#####
##### The "ColumnwiseTridiagonalPreconditioner" (Marshall et al. 1997, §4)
#####
##### Block-diagonal preconditioner M = T⁻¹, where T is the tridiagonal part of V∇² that couples
##### the cells of each column (i, j), including the full diagonal of V∇².
#####

struct ColumnwiseTridiagonalPreconditioner{D, L}
    inverse_pivots :: D
    elimination_ratios :: L
end

Base.summary(::ColumnwiseTridiagonalPreconditioner) = "ColumnwiseTridiagonalPreconditioner"

"""
    ColumnwiseTridiagonalPreconditioner(grid)

Construct a block-diagonal preconditioner for the `ConjugateGradientPoissonSolver` that solves,
in each horizontal column `(i, j)`, the tridiagonal part of the symmetric volume-weighted Laplacian
`V∇²` ([Marshall et al., 1997](@cite Marshall97FV), §4).

For each horizontal column `(i, j)` the preconditioning system solved is

```math
A_z^- \\, p_{k-1} + A^c_k \\, p_k + A_z^+ \\, p_{k+1} = r_k ,
```

where `Ac = -(Ax⁻ + Ax⁺ + Ay⁻ + Ay⁺ + Az⁻ + Az⁺)` is the full diagonal of `V∇²`, with, for example,
`Az⁻ = Azᶜᶜᶠ(i, j, k) / Δzᶜᶜᶠ(i, j, k)`. Coefficients of faces on domain and immersed boundaries are zero.
The couplings to neighboring columns are discarded. Each column is factorized as `L D Lᵀ` once, when the
preconditioner is constructed, and applying the preconditioner sweeps up and down the column with the stored factors.

This preconditioner is best suited for thin cells (`Δz ≪ Δx`), where the vertical coefficients dominate.

In general, using the FFT preconditioner is recommended as it requires much fewer iterations than the
`ColumnwiseTridiagonalPreconditioner` or the [`DiagonallyDominantPreconditioner`](@ref DiagonallyDominantPreconditioner)
in most scenarios.

The same `grid` must be passed to both `ColumnwiseTridiagonalPreconditioner` and the
`ConjugateGradientPoissonSolver` that uses it.

References
==========
* Marshall, J., Adcroft, A., Hill, C., Perelman, L., & Heisey, C. (1997). "A finite-volume,
  incompressible Navier Stokes model for studies of the ocean on parallel computers."
  Journal of Geophysical Research: Oceans, 102(C3), 5753-5766.
"""
function ColumnwiseTridiagonalPreconditioner(grid::AbstractGrid)
    inverse_pivots = zeros(grid, size(grid)...)
    elimination_ratios = zeros(grid, size(grid)...)
    launch!(architecture(grid), grid, :xy, _factorize_columns!, inverse_pivots, elimination_ratios, grid)

    return ColumnwiseTridiagonalPreconditioner(inverse_pivots, elimination_ratios)
end

@inline function precondition!(p, preconditioner::ColumnwiseTridiagonalPreconditioner, r, args...)
    grid = r.grid
    launch!(architecture(p), grid, :xy, _solve_columns!, p, r,
            preconditioner.inverse_pivots, preconditioner.elimination_ratios, grid.Nz)

    return p
end

@kernel function _factorize_columns!(D⁻¹, L, grid)
    i, j = @index(Global, NTuple)

    # A column segment without horizontal neighbors is singular; the shift keeps its pivots nonzero
    shift = 1 + sqrt(eps(eltype(grid)))

    @inbounds begin
        d⁻¹ = 1 / (shift * laplacian_diagonal(i, j, 1, grid))
        D⁻¹[i, j, 1] = d⁻¹

        for k in 2:grid.Nz
            a = ifelse(inactive_cell(i, j, k, grid), zero(grid), Az⁻(i, j, k, grid))
            ℓ = a * d⁻¹
            d⁻¹ = 1 / (shift * laplacian_diagonal(i, j, k, grid) - a * ℓ)
            L[i, j, k] = ℓ
            D⁻¹[i, j, k] = d⁻¹
        end
    end
end

@kernel function _solve_columns!(p, r, D⁻¹, L, Nz)
    i, j = @index(Global, NTuple)

    @inbounds begin
        y = r[i, j, 1]
        p[i, j, 1] = y

        for k in 2:Nz
            y = r[i, j, k] - L[i, j, k] * y
            p[i, j, k] = y
        end

        pᵏ = y * D⁻¹[i, j, Nz]
        p[i, j, Nz] = pᵏ

        for k in Nz-1:-1:1
            pᵏ = p[i, j, k] * D⁻¹[i, j, k] - L[i, j, k+1] * pᵏ
            p[i, j, k] = pᵏ
        end
    end
end
