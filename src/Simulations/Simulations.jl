module Simulations

export
    TimeStepWizard,
    conjure_time_step_wizard!,
    Simulation,
    AutomaticDifferentiation,
    run!,
    Callback,
    add_callback!,
    add_conservation_fixer!,
    TimeDerivativeCallback,
    iteration

using OrderedCollections: OrderedDict

using Oceananigans: Oceananigans, AbstractDiagnostic, AbstractOutputWriter
using Oceananigans.Advection: Advection
using Oceananigans.Diagnostics: Diagnostics
using Oceananigans.OutputWriters: OutputWriters, Checkpointer, checkpoint
using Oceananigans.TimeSteppers: TimeSteppers
using Oceananigans.Utils: Utils, IterationInterval, ordered_dict_show, SIGNATURES, TYPEDSIGNATURES

# To be extended in the `Models` module
timestepper(model) = nothing

include("callback.jl")
include("simulation.jl")
include("run.jl")
include("time_step_wizard.jl")

end # module
