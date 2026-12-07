using Oceananigans.Utils: KernelParameters, worksize
using Oceananigans.Grids: topology, Flat

"""
    struct CriticalRichardsonStabilityFunction{FT}

Inverse Prandtl number of `GradientLimitedMixingLength` as a function of the Richardson number `Ri`,

    Pr⁻¹ = max(1 / Prᵐᵃˣ, Riᶜ / max(Riᶜ, Ri)),

so that the tracer diffusivity is `κᶜ = Pr⁻¹ κᵘ`. The defaults are NEMO's (`nn_pdl = 1`), where
`Riᶜ = 2 / (2 + Cᴰ / Cᵏ)`.
"""
Base.@kwdef struct CriticalRichardsonStabilityFunction{FT}
    Riᶜ   :: FT = 2 / 9 # Critical Richardson number
    Prᵐᵃˣ :: FT = 10.0  # Maximum Prandtl number
end

"""
    struct GradientLimitedMixingLength{FT, S}

A mixing length limited by the stratification and by its own vertical gradient, for the one-equation TKE
closure of Gaspar et al. (1990) as implemented in NEMO's TKE scheme (`zdftke.F90`; Blanke & Delecluse 1993),
used by `CATKEVerticalDiffusivity` with `turbulent_kinetic_energy_equation = FixedSurfaceTKEEquation()`.

The mixing length is computed on cell faces. First, at each face,

    ℓ = max(ℓᵐⁱⁿ, √(2e) / N),

the distance a parcel with kinetic energy `e` travels against a uniform stratification `N`.
Then two vertical sweeps limit its change with depth to `|∂z ℓ| ≤ 1`: up from the sea floor,
`ℓₖ ≤ ℓₖ₋₁ + Δz` starting from `ℓᵐⁱⁿ`, and down from the surface, `ℓₖ ≤ ℓₖ₊₁ + Δz` starting from
`ℓ₀ = max(ℓ₀ᵐⁱⁿ, Cᴿ u★²)` (NEMO's `nn_mxl = 2` with `ln_mxl0`). This approximates Gaspar et al.'s
upward and downward lengths, which integrate the stratification along the parcel's path.

The viscosity and diffusivities are

    ν = max(Cᵏ ℓ √e, νᵇ),   κᵉ = ν,   κᶜ = max(Pr⁻¹ max(Cᵏ ℓ √e, κᵇ), κᵇ),

with `Pr⁻¹` from the `stability_function`. Where `N² < 0`, `κᶜ = κᵉᵛᵈ` and `ν ≥ νᵉᵛᵈ`
(NEMO's enhanced vertical diffusion of convecting water).

The defaults are NEMO's reference values. NEMO 3.1 fixes the surface length at 0.4 m
(`Cᴿ = 0`, `ℓ₀ᵐⁱⁿ = 0.4`) and uses `ℓᵐⁱⁿ = 0.1`.

References
==========
* Gaspar, P., Grégoris, Y., & Lefevre, J.-M. (1990). "A simple eddy kinetic energy model for simulations
  of the oceanic vertical mixing: Tests at station Papa and long-term upper ocean study site."
  Journal of Geophysical Research, 95(C9), 16179-16193.
* Blanke, B., & Delecluse, P. (1993). "Variability of the tropical Atlantic Ocean simulated by a general
  circulation model with two different mixed-layer physics." Journal of Physical Oceanography, 23, 1363-1388.
* Madec, G., & the NEMO System Team. "NEMO ocean engine." Scientific Notes of Climate Modelling Center,
  Institut Pierre-Simon Laplace.
"""
Base.@kwdef struct GradientLimitedMixingLength{FT, S}
    Cᵏ                 :: FT = 0.1                       # Eddy viscosity coefficient, ν = Cᵏ ℓ √e
    Cᴿ                 :: FT = 0.4 * 2e5 / 9.80665       # Surface mixing length coefficient, ℓ₀ = Cᴿ u★²
    ℓᵐⁱⁿ               :: FT = 0.01                      # Minimum mixing length in the interior and at the bottom
    ℓ₀ᵐⁱⁿ              :: FT = 0.01                      # Minimum mixing length at the surface
    νᵇ                 :: FT = 1.2e-4                    # Background viscosity
    κᵇ                 :: FT = 1.2e-5                    # Background tracer diffusivity
    κᵉᵛᵈ               :: FT = 100.0                     # Tracer diffusivity where N² < 0
    νᵉᵛᵈ               :: FT = 0.0                       # Minimum viscosity where N² < 0
    stability_function :: S  = CriticalRichardsonStabilityFunction() # Inverse Prandtl number as a function of Ri
end

"""
    struct FixedSurfaceTKEEquation{FT}

Parameters of the turbulent kinetic energy equation with `GradientLimitedMixingLength`,

    ∂t e = ∂z(κᵉ ∂z e) + ν S² - κᶜ N² - Cᴰ e³ᐟ² / ℓ,

with the surface value `e₀ = max(e₀ᵐⁱⁿ, Cᵉᵇ u★²)` in place of a surface flux. Since `e` sits at cell
centres (at `w` points in NEMO), `e₀` is imposed on the top cell by an implicit relaxation through the
half cell above its centre, `∂t e = 2κᵉ (e₀ - e) / Δz²`, and the dissipation length is the average of
the two faces' lengths. NEMO's reference `Cᵉᵇ = 67.83` represents wave breaking; Gaspar et al.'s value
without waves, used by NEMO 3.1, is 3.75.
"""
Base.@kwdef struct FixedSurfaceTKEEquation{FT}
    Cᴰ    :: FT = 0.7   # Dissipation coefficient
    Cᵉᵇ   :: FT = 67.83 # Surface TKE coefficient, e₀ = Cᵉᵇ u★²
    e₀ᵐⁱⁿ :: FT = 1e-4  # Minimum surface TKE
end

const GradientLimitedVD = CATKEVerticalDiffusivity{<:Any, <:GradientLimitedMixingLength, <:Any, <:Any, <:FixedSurfaceTKEEquation}

@inline convert_eltype(::Type{FT}, ℓ::GradientLimitedMixingLength) where FT =
    GradientLimitedMixingLength(; Dict(p => convert_eltype(FT, getproperty(ℓ, p)) for p in propertynames(ℓ))...)

@inline convert_eltype(::Type{FT}, x::Number) where FT = convert(FT, x)

#####
##### Closure fields
#####

struct GradientLimitedClosureFields{K, L, M, E, U, KC, LC}
    κu :: K
    κc :: K
    κe :: K
    Le :: L
    ℓ  :: M
    e₀ :: E
    previous_velocities :: U
    _tupled_tracer_diffusivities :: KC
    _tupled_implicit_linear_coefficients :: LC
end

Adapt.adapt_structure(to, fields::GradientLimitedClosureFields) =
    GradientLimitedClosureFields(adapt(to, fields.κu),
                                 adapt(to, fields.κc),
                                 adapt(to, fields.κe),
                                 adapt(to, fields.Le),
                                 adapt(to, fields.ℓ),
                                 adapt(to, fields.e₀),
                                 adapt(to, fields.previous_velocities),
                                 adapt(to, fields._tupled_tracer_diffusivities),
                                 adapt(to, fields._tupled_implicit_linear_coefficients))

function BoundaryConditions.fill_halo_regions!(fields::GradientLimitedClosureFields, args...; kw...)
    κ = (fields.κu, fields.κc, fields.κe)
    return fill_halo_regions!(κ, args...; kw...)
end

Base.@constprop :aggressive function TurbulenceClosures.build_closure_fields(grid, clock, tracer_names, bcs,
                                                                              closure::GradientLimitedVD)

    default_diffusivity_bcs = (κu = FieldBoundaryConditions(grid, (Center(), Center(), Face())),
                               κc = FieldBoundaryConditions(grid, (Center(), Center(), Face())),
                               κe = FieldBoundaryConditions(grid, (Center(), Center(), Face())))

    bcs = merge(default_diffusivity_bcs, bcs)

    κu = ZFaceField(grid, boundary_conditions=bcs.κu)
    κc = ZFaceField(grid, boundary_conditions=bcs.κc)
    κe = ZFaceField(grid, boundary_conditions=bcs.κe)
    Le = CenterField(grid)
    ℓ  = ZFaceField(grid)
    e₀ = Field{Center, Center, Nothing}(grid)

    u⁻ = XFaceField(grid)
    v⁻ = YFaceField(grid)
    previous_velocities = (; u=u⁻, v=v⁻)

    _tupled_tracer_diffusivities = named_tuple(tracer_names) do name
        Base.@constprop :aggressive
        name === :e ? κe : κc
    end

    _tupled_implicit_linear_coefficients = named_tuple(tracer_names) do name
        Base.@constprop :aggressive
        name === :e ? Le : ZeroField()
    end

    return GradientLimitedClosureFields(κu, κc, κe, Le, ℓ, e₀, previous_velocities,
                                        _tupled_tracer_diffusivities,
                                        _tupled_implicit_linear_coefficients)
end

function TimeSteppers.reset!(closure_fields, ::GradientLimitedVD)
    fields = (closure_fields.κu, closure_fields.κc, closure_fields.κe, closure_fields.ℓ, closure_fields.e₀,
              closure_fields.previous_velocities...)

    for field in fields
        fill!(field, 0)
    end

    return nothing
end

Oceananigans.prognostic_state(cf::GradientLimitedClosureFields) =
    (previous_velocities = prognostic_state(cf.previous_velocities),
     κu = prognostic_state(cf.κu),
     κc = prognostic_state(cf.κc),
     κe = prognostic_state(cf.κe))

function Oceananigans.restore_prognostic_state!(restored::GradientLimitedClosureFields, from)
    restore_prognostic_state!(restored.previous_velocities, from.previous_velocities)
    restore_prognostic_state!(restored.κu, from.κu)
    restore_prognostic_state!(restored.κc, from.κc)
    restore_prognostic_state!(restored.κe, from.κe)
    return restored
end

Oceananigans.restore_prognostic_state!(::GradientLimitedClosureFields, ::Nothing) = nothing

#####
##### Mixing length and surface TKE, one column at a time
#####

column_kernel_parameters(::Symbol, grid) = :xy
column_kernel_parameters(::KernelParameters{S, O}, grid) where {S, O} = KernelParameters(S[1:2], O[1:2])

# With an active-cells map, cover the interior plus one cell around it, as the map does
function column_kernel_parameters(::AbstractArray, grid)
    Wx, Wy, _ = worksize(grid)
    Tx, Ty, _ = topology(grid)
    ii = ifelse(Tx == Flat, 1:Wx, 0:Wx+1)
    jj = ifelse(Ty == Flat, 1:Wy, 0:Wy+1)
    return KernelParameters(ii, jj)
end

function TurbulenceClosures.compute_closure_fields!(closure_fields, closure::GradientLimitedVD, model; parameters = :xyz)
    arch = model.architecture
    grid = model.grid
    velocities = model.velocities
    tracers = buoyancy_tracers(model)
    buoyancy = buoyancy_force(model)
    top_velocity_bcs = (u = velocities.u.boundary_conditions.top,
                        v = velocities.v.boundary_conditions.top)

    launch!(arch, grid, column_kernel_parameters(parameters, grid),
            compute_gradient_limited_mixing_length!,
            closure_fields.ℓ, closure_fields.e₀, grid, closure,
            tracers, buoyancy, top_velocity_bcs, model.clock, fields(model))

    launch!(arch, grid, parameters,
            compute_CATKE_closure_fields!,
            closure_fields, grid, closure, velocities, tracers, buoyancy)

    return nothing
end

# √(2e)/N on face k; ℓᵐⁱⁿ on boundary faces and below an immersed sea floor
@inline function stratification_lengthᶜᶜᶠ(i, j, k, grid, ℓᵐⁱⁿ, eᵐⁱⁿ, tracers, buoyancy)
    FT = eltype(grid)
    N² = ∂z_b(i, j, k, grid, buoyancy, tracers)
    N²⁺ = max(N², convert(FT, 1e-20))
    eᶠ = ℑzᵃᵃᶠ(i, j, k, grid, tracers.e)
    e⁺ = max(eᵐⁱⁿ, eᶠ)
    ℓᴺ = max(ℓᵐⁱⁿ, sqrt(2 * e⁺ / N²⁺))
    boundary = peripheral_node(i, j, k, grid, c, c, f) | inactive_node(i, j, k, grid, c, c, f)
    return ifelse(boundary, ℓᵐⁱⁿ, ℓᴺ)
end

@kernel function compute_gradient_limited_mixing_length!(ℓ, e₀, grid, closure, tracers, buoyancy, top_velocity_bcs, clock, model_fields)
    i, j = @index(Global, NTuple)

    closure_ij = getclosure(i, j, closure)
    ℓᵐⁱⁿ  = closure_ij.mixing_length.ℓᵐⁱⁿ
    ℓ₀ᵐⁱⁿ = closure_ij.mixing_length.ℓ₀ᵐⁱⁿ
    Cᴿ    = closure_ij.mixing_length.Cᴿ
    Cᵉᵇ   = closure_ij.turbulent_kinetic_energy_equation.Cᵉᵇ
    e₀ᵐⁱⁿ = closure_ij.turbulent_kinetic_energy_equation.e₀ᵐⁱⁿ
    eᵐⁱⁿ  = closure_ij.minimum_tke
    Nz = size(grid, 3)

    u★ = friction_velocity(i, j, grid, clock, model_fields, top_velocity_bcs)
    @inbounds e₀[i, j, 1] = max(e₀ᵐⁱⁿ, Cᵉᵇ * u★^2)

    # Up from the sea floor, where ℓ = ℓᵐⁱⁿ: ℓ grows by at most the distance between faces...
    @inbounds ℓ[i, j, 1] = ℓᵐⁱⁿ
    for k in 2:Nz
        ℓᴺ = stratification_lengthᶜᶜᶠ(i, j, k, grid, ℓᵐⁱⁿ, eᵐⁱⁿ, tracers, buoyancy)
        @inbounds ℓ[i, j, k] = min(ℓᴺ, ℓ[i, j, k-1] + Δzᶜᶜᶜ(i, j, k-1, grid))
    end

    # ... and down from the surface, where ℓ = ℓ₀
    @inbounds ℓ[i, j, Nz+1] = max(ℓ₀ᵐⁱⁿ, Cᴿ * u★^2)
    for k in Nz:-1:2
        @inbounds ℓ[i, j, k] = min(ℓ[i, j, k], ℓ[i, j, k+1] + Δzᶜᶜᶜ(i, j, k, grid))
    end
end

#####
##### Diffusivities on faces
#####

@inline function gradient_limited_eddy_diffusivityᶜᶜᶠ(i, j, k, grid, closure, tracers, closure_fields)
    w★ = ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure, tracers.e)
    ℓ = @inbounds closure_fields.ℓ[i, j, k]
    return closure.mixing_length.Cᵏ * ℓ * w★
end

@inline function inverse_prandtl_numberᶜᶜᶠ(i, j, k, grid, stability_function::CriticalRichardsonStabilityFunction,
                                            velocities, tracers, buoyancy)
    Riᶜ = stability_function.Riᶜ
    Ri = Riᶜᶜᶠ(i, j, k, grid, velocities, tracers, buoyancy)
    return max(1 / stability_function.Prᵐᵃˣ, Riᶜ / max(Riᶜ, Ri))
end

@inline unstable_columnᶜᶜᶠ(i, j, k, grid, buoyancy, tracers) = ∂z_b(i, j, k, grid, buoyancy, tracers) < -convert(eltype(grid), 1e-12)

@inline function κuᶜᶜᶠ(i, j, k, grid, closure::GradientLimitedVD, velocities, tracers, buoyancy, closure_fields)
    mixing_length = closure.mixing_length
    K = gradient_limited_eddy_diffusivityᶜᶜᶠ(i, j, k, grid, closure, tracers, closure_fields)
    κu = max(K, mixing_length.νᵇ)
    unstable = unstable_columnᶜᶜᶠ(i, j, k, grid, buoyancy, tracers)
    κu = ifelse(unstable, max(κu, mixing_length.νᵉᵛᵈ), κu)
    κu★ = min(κu, closure.maximum_viscosity)
    FT = eltype(grid)
    return FT(κu★)
end

@inline function κcᶜᶜᶠ(i, j, k, grid, closure::GradientLimitedVD, velocities, tracers, buoyancy, closure_fields)
    mixing_length = closure.mixing_length
    K = gradient_limited_eddy_diffusivityᶜᶜᶠ(i, j, k, grid, closure, tracers, closure_fields)
    κᵇ = mixing_length.κᵇ
    Pr⁻¹ = inverse_prandtl_numberᶜᶜᶠ(i, j, k, grid, mixing_length.stability_function, velocities, tracers, buoyancy)
    κc = max(Pr⁻¹ * max(K, κᵇ), κᵇ)
    unstable = unstable_columnᶜᶜᶠ(i, j, k, grid, buoyancy, tracers)
    κc = ifelse(unstable, mixing_length.κᵉᵛᵈ, κc)
    κc★ = min(κc, closure.maximum_tracer_diffusivity)
    FT = eltype(grid)
    return FT(κc★)
end

@inline function κeᶜᶜᶠ(i, j, k, grid, closure::GradientLimitedVD, velocities, tracers, buoyancy, closure_fields)
    K = gradient_limited_eddy_diffusivityᶜᶜᶠ(i, j, k, grid, closure, tracers, closure_fields)
    κe = max(K, closure.mixing_length.νᵇ)
    κe★ = min(κe, closure.maximum_tke_diffusivity)
    FT = eltype(grid)
    return FT(κe★)
end

#####
##### TKE equation
#####

@inline function dissipation_rate(i, j, k, grid, closure::GradientLimitedVD, velocities, tracers, buoyancy, closure_fields)
    Cᴰ = closure.turbulent_kinetic_energy_equation.Cᴰ
    ℓ = ℑzᵃᵃᶜ(i, j, k, grid, closure_fields.ℓ)
    eᵢ = @inbounds tracers.e[i, j, k]
    ω_numerical = 1 / closure.negative_tke_damping_time_scale
    ω_physical = Cᴰ * sqrt(abs(eᵢ)) / ℓ
    return ifelse(eᵢ < 0, ω_numerical, ω_physical)
end

# The surface value e₀ enters as a relaxation of the top cell, implicit in e: ∂t e = τ⁻¹ (e₀ − e), τ⁻¹ = 2κᵉ / Δz²
@inline function fast_tke_tendency(i, j, k, grid, Le, closure::GradientLimitedVD,
                                   next_velocities, previous_velocities,
                                   tracers, buoyancy, closure_fields)

    e = tracers.e
    wb = explicit_buoyancy_flux(i, j, k, grid, closure, next_velocities, tracers, buoyancy, closure_fields)
    wb⁻ = min(zero(grid), wb)
    wb⁺ = max(zero(grid), wb)

    eⁱʲᵏ = @inbounds e[i, j, k]
    eᵐⁱⁿ = closure.minimum_tke
    wb⁻_e = wb⁻ / eⁱʲᵏ * (eⁱʲᵏ > eᵐⁱⁿ)

    at_top = k == size(grid, 3)
    κe = @inbounds closure_fields.κe[i, j, k]
    Δz = Δzᶜᶜᶜ(i, j, k, grid)
    τ⁻¹ = 2 * κe / Δz^2 * at_top
    e₀ = @inbounds closure_fields.e₀[i, j, 1]

    ω = dissipation_rate(i, j, k, grid, closure, next_velocities, tracers, buoyancy, closure_fields)
    active = !inactive_cell(i, j, k, grid)
    @inbounds Le[i, j, k] = (wb⁻_e - ω - τ⁻¹) * active

    u⁺ = next_velocities.u
    v⁺ = next_velocities.v
    uⁿ = previous_velocities.u
    vⁿ = previous_velocities.v
    P = shear_production(i, j, k, grid, closure_fields.κu, uⁿ, u⁺, vⁿ, v⁺)

    return P + wb⁺ + τ⁻¹ * e₀
end

@inline _top_tke_flux(i, j, grid, clock, fields, tke::FixedSurfaceTKEEquation, closure, buoyancy, top_tracer_bcs, top_velocity_bcs) = zero(grid)

@kernel function clip_tke!(e, grid, eᵐⁱⁿ)
    i, j, k = @index(Global, NTuple)
    active = !inactive_cell(i, j, k, grid)
    @inbounds e[i, j, k] = ifelse(active, max(e[i, j, k], eᵐⁱⁿ), e[i, j, k])
end

function finish_tke_time_step!(closure_fields, closure::GradientLimitedVD, model, Δt)
    launch!(model.architecture, model.grid, :xyz, clip_tke!, model.tracers.e, model.grid, closure.minimum_tke)
    return nothing
end

#####
##### Show
#####

function Base.summary(closure::GradientLimitedVD)
    TD = nameof(typeof(time_discretization(closure)))
    return string("CATKEVerticalDiffusivity{$TD} with a gradient-limited mixing length")
end

function Base.show(io::IO, clo::GradientLimitedVD)
    print(io, summary(clo))
    print(io, '\n')
    print(io, "├── maximum_tracer_diffusivity: ", prettysummary(clo.maximum_tracer_diffusivity), '\n',
              "├── maximum_tke_diffusivity: ", prettysummary(clo.maximum_tke_diffusivity), '\n',
              "├── maximum_viscosity: ", prettysummary(clo.maximum_viscosity), '\n',
              "├── minimum_tke: ", prettysummary(clo.minimum_tke), '\n',
              "├── negative_tke_time_scale: ", prettysummary(clo.negative_tke_damping_time_scale), '\n',
              "├── tke_time_step: ", prettysummary(clo.tke_time_step), '\n',
              "├── mixing_length: GradientLimitedMixingLength", '\n',
              "│   ├── Cᵏ:    ", prettysummary(clo.mixing_length.Cᵏ), '\n',
              "│   ├── Cᴿ:    ", prettysummary(clo.mixing_length.Cᴿ), '\n',
              "│   ├── ℓᵐⁱⁿ:  ", prettysummary(clo.mixing_length.ℓᵐⁱⁿ), '\n',
              "│   ├── ℓ₀ᵐⁱⁿ: ", prettysummary(clo.mixing_length.ℓ₀ᵐⁱⁿ), '\n',
              "│   ├── νᵇ:    ", prettysummary(clo.mixing_length.νᵇ), '\n',
              "│   ├── κᵇ:    ", prettysummary(clo.mixing_length.κᵇ), '\n',
              "│   ├── κᵉᵛᵈ:  ", prettysummary(clo.mixing_length.κᵉᵛᵈ), '\n',
              "│   ├── νᵉᵛᵈ:  ", prettysummary(clo.mixing_length.νᵉᵛᵈ), '\n',
              "│   └── stability_function: CriticalRichardsonStabilityFunction", '\n',
              "│       ├── Riᶜ:   ", prettysummary(clo.mixing_length.stability_function.Riᶜ), '\n',
              "│       └── Prᵐᵃˣ: ", prettysummary(clo.mixing_length.stability_function.Prᵐᵃˣ), '\n',
              "└── turbulent_kinetic_energy_equation: FixedSurfaceTKEEquation", '\n',
              "    ├── Cᴰ:    ", prettysummary(clo.turbulent_kinetic_energy_equation.Cᴰ), '\n',
              "    ├── Cᵉᵇ:   ", prettysummary(clo.turbulent_kinetic_energy_equation.Cᵉᵇ), '\n',
              "    └── e₀ᵐⁱⁿ: ", prettysummary(clo.turbulent_kinetic_energy_equation.e₀ᵐⁱⁿ))
end
