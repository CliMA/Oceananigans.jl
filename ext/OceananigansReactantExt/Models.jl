module Models

using ..Grids: ShardedDistributed, ShardedGrid
using Oceananigans: Oceananigans
using Oceananigans.Architectures: ReactantState
using Oceananigans.DistributedComputations: Distributed
using Oceananigans.Models.HydrostaticFreeSurfaceModels: HydrostaticFreeSurfaceModel
using Oceananigans.TimeSteppers: RungeKutta3TimeStepper, SplitRungeKuttaTimeStepper, reconcile_state!
using Oceananigans.Utils: AdaptiveVerticallyImplicitDiscretization
using Reactant: ConcreteRNumber, Sharding

const ReactantHFSM{TS, E} = Union{
    HydrostaticFreeSurfaceModel{TS, E, <:ReactantState},
    HydrostaticFreeSurfaceModel{TS, E, <:Distributed{<:ReactantState}},
}

function Oceananigans.initialize!(model::ReactantHFSM)
    reconcile_state!(model)
    return nothing
end

# No-op for Reactant: the iteration == 0 check evaluates at trace time,
# causing a redundant update_state! to be compiled into every time_step!.
# Instead, first_time_step! handles initialization explicitly.
Oceananigans.TimeSteppers.maybe_prepare_first_time_step!(model::ReactantHFSM, Δt, callbacks) = nothing
Oceananigans.TimeSteppers.maybe_prepare_first_time_step!(model::ReactantHFSM{<:RungeKutta3TimeStepper}, Δt, callbacks) = nothing
Oceananigans.TimeSteppers.maybe_prepare_first_time_step!(model::ReactantHFSM{<:SplitRungeKuttaTimeStepper}, Δt, callbacks) = nothing

# Undo all the pipelining for a `ShardedDistributed` architecture
Oceananigans.Models.complete_communication_and_compute_buffer!(model, ::ShardedGrid, ::ShardedDistributed) = nothing
Oceananigans.Models.interior_tendency_kernel_parameters(::ShardedDistributed, grid) = :xyz

# A compiled step assigns a traced number to the time step of an adaptive vertically implicit discretization.
# The host number it is constructed with cannot hold one, so a model keeps the step on the device.
const HostAdaptiveDiscretization = AdaptiveVerticallyImplicitDiscretization{<:Any, <:Base.RefValue{<:AbstractFloat}}

function Oceananigans.Architectures.on_architecture(arch::Union{ReactantState, Distributed{<:ReactantState}},
                                                    td::HostAdaptiveDiscretization)
    sharding = arch isa ShardedDistributed ? Sharding.Replicated(arch.connectivity) : Sharding.NoSharding()
    return AdaptiveVerticallyImplicitDiscretization(td.cfl, Ref(ConcreteRNumber(td.Δt[]; sharding)))
end

# Outside a compiled function the new step replaces the device number, and takes its sharding
Oceananigans.Advection.set_adaptive_timestep!(Δt::Base.RefValue{<:ConcreteRNumber{FT}}, new_Δt) where FT =
    Δt[] = ConcreteRNumber(convert(FT, new_Δt); sharding = Δt[].sharding)

include("split_explicit_halo_extents.jl")

end # module
