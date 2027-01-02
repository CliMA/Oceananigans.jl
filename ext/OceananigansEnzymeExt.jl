module OceananigansEnzymeExt

using Oceananigans: Oceananigans
using Enzyme: Enzyme, EnzymeCore
using Enzyme.EnzymeCore: Const, Duplicated

EnzymeCore.EnzymeRules.inactive_noinl(::typeof(Base.:(==)), ::Oceananigans.AbstractGrid, ::Oceananigans.AbstractGrid) = nothing
EnzymeCore.EnzymeRules.inactive_noinl(::typeof(Oceananigans.AbstractOperations.validate_grid), x...) = nothing
EnzymeCore.EnzymeRules.inactive_noinl(::typeof(Oceananigans.AbstractOperations.metric_function), x...) = nothing
EnzymeCore.EnzymeRules.inactive_noinl(::typeof(Oceananigans.Utils.flatten_reduced_dimensions), x...) = nothing
EnzymeCore.EnzymeRules.inactive_noinl(::typeof(Oceananigans.Utils.prettytime), x...) = nothing
EnzymeCore.EnzymeRules.inactive(::typeof(Oceananigans.Grids.total_size), x...) = nothing
EnzymeCore.EnzymeRules.inactive(::typeof(Oceananigans.BoundaryConditions.periodic_size), x...) = nothing
EnzymeCore.EnzymeRules.inactive(::typeof(Oceananigans.BoundaryConditions.periodic_offset), x...) = nothing
@inline EnzymeCore.EnzymeRules.inactive_type(v::Type{Oceananigans.Utils.KernelParameters}) = true

#####
##### update_model_field_time_series!
#####

function EnzymeCore.EnzymeRules.augmented_primal(config,
                                                 func::EnzymeCore.Const{typeof(Oceananigans.Models.update_model_field_time_series!)},
                                                 ::Type{EnzymeCore.Const{Nothing}},
                                                 model,
                                                 clock)

    time = (typeof(clock) <: Const) ? Const(Oceananigans.Units.Time(clock.val.time)) : Duplicated(Oceananigans.Units.Time(clock.val.time), Oceananigans.Units.Time(clock.dval.time))

    possible_fts = Oceananigans.Models.possible_field_time_series(model.val)

    time_series_tuple = Oceananigans.OutputReaders.extract_field_time_series(possible_fts)

    fulltape = if EnzymeCore.EnzymeRules.width(config) == 1
        dpossible_fts = Oceananigans.Models.possible_field_time_series(model.dval)
        dtime_series_tuple = Oceananigans.OutputReaders.extract_field_time_series(possible_fts)

        tapes = []
        for (fts, dfts) in zip(time_series_tuple, dtime_series_tuple)
            dupft = Enzyme.Compiler.guaranteed_const(typeof(fts)) ? Const(fts) : Duplicated(fts, dfts)
            fwdfn, revfn = Enzyme.autodiff_thunk(EnzymeCore.ReverseSplitNoPrimal, Const{typeof(Oceananigans.OutputReaders.update_field_time_series!)}, Const, typeof(dupft), typeof(time))
            tape, primal, shadow = fwdfn(Const(Oceananigans.OutputReaders.update_field_time_series!), dupft, time)
            push!(tapes, tape)
        end
        tapes
    else
        ntuple(Val(EnzymeCore.EnzymeRules.width(config))) do i
            Base.@_inline_meta
            dpossible_fts = Oceananigans.Models.possible_field_time_series(model.dval[i])
            dtime_series_tuple = Oceananigans.OutputReaders.extract_field_time_series(possible_fts)

            tapes = []
            for (fts, dfts) in zip(time_series_tuple, dtime_series_tuple)
                dupft = Enzyme.Compiler.guaranteed_const(typeof(fts)) ? Const(fts) : Duplicated(fts, dfts)
                fwdfn, revfn = Enzyme.autodiff_thunk(EnzymeCore.ReverseSplitNoPrimal, Const{typeof(Oceananigans.OutputReaders.update_field_time_series!)}, Const, typeof(dupft), typeof(time))
                tape, primal, shadow = fwdfn(Const(Oceananigans.OutputReaders.update_field_time_series!), dupft, time)
                push!(tapes, tape)
            end
            tapes
        end
    end

    return EnzymeCore.EnzymeRules.AugmentedReturn{Nothing, Nothing, Any}(nothing, nothing, fulltape::Any)
end

function EnzymeCore.EnzymeRules.reverse(config,
                                        func::EnzymeCore.Const{typeof(Oceananigans.Models.update_model_field_time_series!)},
                                        ::Type{EnzymeCore.Const{Nothing}},
                                        fulltape,
                                        model,
                                        clock)

    time = (typeof(clock) <: EnzymeCore.Const) ? Const(Oceananigans.Units.Time(clock.val.time)) : Duplicated(Oceananigans.Units.Time(clock.val.time), Oceananigans.Units.Time(clock.dval.time))

    possible_fts = Oceananigans.Models.possible_field_time_series(model.val)

    time_series_tuple = Oceananigans.OutputReaders.extract_field_time_series(possible_fts)

    if EnzymeCore.EnzymeRules.width(config) == 1
        dpossible_fts = Oceananigans.Models.possible_field_time_series(model.dval)
        dtime_series_tuple = Oceananigans.OutputReaders.extract_field_time_series(dpossible_fts)

        tapes = fulltape
        i = 1
        for (fts, dfts) in zip(time_series_tuple, dtime_series_tuple)
            dupft = Enzyme.Compiler.guaranteed_const(typeof(fts)) ? Const(fts) : Duplicated(fts, dfts)
            fwdfn, revfn = Enzyme.autodiff_thunk(EnzymeCore.ReverseSplitNoPrimal, Const{typeof(Oceananigans.OutputReaders.update_field_time_series!)}, Const, typeof(dupft), typeof(time))
            revfn(Const(Oceananigans.OutputReaders.update_field_time_series!), dupft, time, tapes[i])
            i+= 1
        end
    else
        ntuple(Val(EnzymeCore.EnzymeRules.width(config))) do i
            Base.@_inline_meta

            tapes = fulltape[i]
            dpossible_fts = Oceananigans.Models.possible_field_time_series(model.dval[i])
            dtime_series_tuple = Oceananigans.OutputReaders.extract_field_time_series(dpossible_fts)

            i += 1
            for (fts, dfts) in zip(time_series_tuple, dtime_series_tuple)
                dupft = Enzyme.Compiler.guaranteed_const(typeof(fts)) ? Const(fts) : Duplicated(fts, dfts)
                fwdfn, revfn = Enzyme.autodiff_thunk(EnzymeCore.ReverseSplitNoPrimal, Const{typeof(Oceananigans.OutputReaders.update_field_time_series!)}, Const, typeof(dupft), typeof(time))
                revfn(Const(Oceananigans.OutputReaders.update_field_time_series!), dupft, time, tapes[i])
                i+=1
            end
        end
    end

  return (nothing, nothing)

end

#####
##### FFTBasedPoissonSolver
#####

# `solve!(ϕ, solver)` (the form used by NonhydrostaticModel, with b = solver.storage) computes
#
#     solver.storage ← L⁺ b / n,    ϕ ← Re(L⁺ b),
#
# where L⁺ = F⁻¹ D F is the pseudo-inverse of the screened Laplacian (∇² + m): F is the FFT/DCT
# eigenbasis, D = -1 / (λx + λy + λz - m) with the undetermined mode set to zero, and n is the
# normalization of the backward transforms, which the solver applies when it copies ϕ out.
# L⁺ is a real, symmetric linear operator that acts on the real and imaginary parts separately,
# and it does not depend on the primal values of ϕ or b. So the solve needs no tape, and its
# adjoint is the same solve applied to the incoming adjoints:
#
#     b̄ ← L⁺ (b̄_out / n + ϕ̄),    ϕ̄ ← 0,
#
# where b̄_out is the adjoint of solver.storage after the solve. FFTW has no Enzyme rules, so
# without this rule the pressure solve cannot be differentiated.

using Oceananigans.Solvers: FFTBasedPoissonSolver, apply_transforms!, backward_normalization, spectral_poisson_solve!
using Oceananigans.Architectures: architecture
using Oceananigans.Fields: interior

const FFTSolverShadow = Union{EnzymeCore.Duplicated{<:FFTBasedPoissonSolver},
                              EnzymeCore.MixedDuplicated{<:FFTBasedPoissonSolver},
                              EnzymeCore.BatchDuplicated{<:FFTBasedPoissonSolver},
                              EnzymeCore.BatchMixedDuplicated{<:FFTBasedPoissonSolver}}

shadows(x::Union{EnzymeCore.Duplicated, EnzymeCore.MixedDuplicated}) = (unref(x.dval),)
shadows(x::Union{EnzymeCore.BatchDuplicated, EnzymeCore.BatchMixedDuplicated}) = map(unref, x.dval)
shadows(::EnzymeCore.Const) = nothing
unref(x::Base.RefValue) = x[]
unref(x) = x

function EnzymeCore.EnzymeRules.augmented_primal(config,
                                                 func::EnzymeCore.Const{typeof(Oceananigans.Solvers.solve!)},
                                                 ::Type{RT},
                                                 ϕ::EnzymeCore.Annotation,
                                                 solver::FFTSolverShadow) where RT
    func.val(ϕ.val, solver.val)
    primal = EnzymeCore.EnzymeRules.needs_primal(config) ? ϕ.val : nothing
    shadow = if EnzymeCore.EnzymeRules.needs_shadow(config)
        dϕ = shadows(ϕ)
        EnzymeCore.EnzymeRules.width(config) == 1 ? dϕ[1] : dϕ
    else
        nothing
    end
    return EnzymeCore.EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

function EnzymeCore.EnzymeRules.reverse(config,
                                        func::EnzymeCore.Const{typeof(Oceananigans.Solvers.solve!)},
                                        ::Type{RT}, tape,
                                        ϕ::EnzymeCore.Annotation,
                                        solver::FFTSolverShadow) where RT
    s = solver.val
    arch = architecture(s)
    λx, λy, λz = s.eigenvalues
    normalization = backward_normalization(eltype(s.grid), s.transforms)
    dϕs = shadows(ϕ)
    for (i, ds) in enumerate(shadows(solver))
        b̄ = ds.storage
        b̄ === s.storage && continue        # runtime activity: inactive solver shadows alias the primal
        isnothing(dϕs) || (b̄ .+= normalization .* interior(dϕs[i]))
        # b̄ ← L⁺ b̄ / n, using the primal storage and buffer as scratch (they are dead after the solve)
        apply_transforms!(s.transforms.forward, b̄, s.buffer)
        spectral_poisson_solve!(s.storage, b̄, λx, λy, λz, 0, arch, s.grid)
        apply_transforms!(s.transforms.backward, s.storage, s.buffer)
        b̄ .= s.storage
    end
    isnothing(dϕs) || foreach(dϕ -> fill!(interior(dϕ), 0), dϕs)
    return (nothing, nothing)
end

# Forward mode: each lane's tangent is the same solve, ḃ ← L⁺ ḃ / n and ϕ̇ ← Re(L⁺ ḃ), done in place in
# that lane's shadow storage, so the primal storage still holds L⁺ b / n on return.

using Oceananigans.Solvers: copy_real_component!
using Oceananigans.Fields: indices
using Oceananigans.Utils: launch!

function EnzymeCore.EnzymeRules.forward(config,
                                        func::EnzymeCore.Const{typeof(Oceananigans.Solvers.solve!)},
                                        ::Type{RT},
                                        ϕ::EnzymeCore.Annotation,
                                        solver::FFTSolverShadow) where RT
    s = solver.val
    func.val(ϕ.val, s)
    arch = architecture(s)
    λx, λy, λz = s.eigenvalues
    normalization = backward_normalization(eltype(s.grid), s.transforms)
    dϕs = shadows(ϕ)
    for (i, ds) in enumerate(shadows(solver))
        ḃ = ds.storage
        ḃ === s.storage && continue        # runtime activity: inactive solver shadows alias the primal
        apply_transforms!(s.transforms.forward, ḃ, s.buffer)
        spectral_poisson_solve!(ḃ, ḃ, λx, λy, λz, 0, arch, s.grid)  # pointwise, so in place is safe
        apply_transforms!(s.transforms.backward, ḃ, s.buffer)
        isnothing(dϕs) || launch!(arch, s.grid, :xyz, copy_real_component!, dϕs[i], ḃ, indices(dϕs[i]), normalization)
    end

    needs_primal = EnzymeCore.EnzymeRules.needs_primal(config)
    needs_shadow = EnzymeCore.EnzymeRules.needs_shadow(config)
    width = EnzymeCore.EnzymeRules.width(config)
    if needs_primal && needs_shadow
        return width == 1 ? EnzymeCore.Duplicated(ϕ.val, dϕs[1]) : EnzymeCore.BatchDuplicated(ϕ.val, dϕs)
    elseif needs_shadow
        return width == 1 ? dϕs[1] : dϕs
    elseif needs_primal
        return ϕ.val
    else
        return nothing
    end
end

end
