module Utils

export configure_kernel, launch!, KernelParameters, kernel_time_step
export prettytime, pretty_filesize
export tupleit, parenttuple, datatuple, datatuples, named_tuple
export ordered_dict_show
export instantiate
export with_tracers
export AbstractTimeDiscretization, ExplicitTimeDiscretization, IMEXTimeDiscretization, VerticallyImplicitTimeDiscretization, AdaptiveVerticallyImplicitDiscretization
export versioninfo_with_gpu, oceananigans_versioninfo
export seconds_to_nanosecond, period_to_seconds, time_difference_in_seconds, add_time_interval
export TimeInterval, IterationInterval, WallTimeInterval, SpecifiedTimes, AndSchedule, OrSchedule, ConsecutiveIterations, PrecedingIterations, TimeOffset
export apply_regionally!, construct_regionally, @apply_regionally, MultiRegionObject
export isregional, getregion, _getregion, regions, sync_device!, @regional
export newton_div, NormalDivision, ConvertingDivision, BackendOptimizedDivision
export f32_safe_cbrt
export TabulatedFunction
export interpolator, _interpolate
export ϕ₁, ϕ₂, ϕ₃, ϕ₄, ϕ₅, ϕ₆, ϕ₇, ϕ₈

using Adapt: Adapt
using DocStringExtensions: DocStringExtensions
using KernelAbstractions: KernelAbstractions
using MuladdMacro: MuladdMacro
using Oceananigans: Oceananigans
using Oceananigans.Architectures: Architectures
using Preferences: @load_preference

# Docstring signatures that also show default argument values with DocStringExtensions v0.10, where
# `MethodSignatures` and `TypedMethodSignatures` take a `defaults` keyword. In v0.9 they are empty structs,
# so there we fall back to the plain signatures. Modules take `SIGNATURES` and `TYPEDSIGNATURES` from here,
# not from DocStringExtensions.
const SIGNATURES = if hasmethod(DocStringExtensions.MethodSignatures, Tuple{}, (:defaults,))
    DocStringExtensions.MethodSignatures(; defaults = true)
else
    DocStringExtensions.SIGNATURES
end

const TYPEDSIGNATURES = if hasmethod(DocStringExtensions.TypedMethodSignatures, Tuple{}, (:defaults,))
    DocStringExtensions.TypedMethodSignatures(; defaults = true)
else
    DocStringExtensions.TYPEDSIGNATURES
end

#####
##### Misc. small utils
#####

instantiate(T::Type) = T()
instantiate(t) = t

# Return the type `T` stripped of its type parameters, e.g. `RectilinearGrid`
# for `RectilinearGrid{Float64, Periodic, Periodic, Bounded, ...}`. Relies on
# `T` being bound to its name in the module that defines it, as every `struct`
# definition does.
unparameterized_type(T::Type) = getglobal(parentmodule(T), nameof(T))

function get_active_cells_map end

#####
##### Include utils
#####

include("time_discretizations.jl")
include("prettysummary.jl")
include("kernel_launching.jl")
include("prettytime.jl")
include("pretty_filesize.jl")
include("tuple_utils.jl")
include("ordered_dict_show.jl")
include("with_tracers.jl")
include("versioninfo.jl")
include("times_and_datetimes.jl")
include("schedules.jl")
include("user_function_arguments.jl")
include("multi_region_transformation.jl")
include("sum_of_arrays.jl")
include("newton_div.jl")
include("fused_multiply_add.jl")
include("f32_safe_cbrt.jl")
include("interpolation.jl")
include("tabulated_function.jl")
include("static_strides_offset_array.jl")
include("getvalue.jl")

end # module
