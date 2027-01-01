module Utils

using Oceananigans: Oceananigans
using Oceananigans.Architectures: ReactantState
using Oceananigans.DistributedComputations: Distributed
using Oceananigans.TimeSteppers: clock_convert
using Oceananigans.Utils: prettytime, prettysummary
using Reactant: Reactant, ConcreteIFRTNumber, ConcretePJRTNumber

# Δt takes the grid's float type and stays what it is, a plain number or a traced one. `eltype(grid)` is a traced
# type inside a compiled function when the grid's coordinates are traced, so the conversion is to the type it wraps.
@inline Oceananigans.Utils.kernel_time_step(::Union{ReactantState, Distributed{<:ReactantState}}, grid, Δt) =
    clock_convert(Reactant.unwrapped_eltype(eltype(grid)), Δt)

function Oceananigans.Utils.prettytime(concrete_number::Union{ConcretePJRTNumber,ConcreteIFRTNumber})
    number = Reactant.to_number(concrete_number)
    return prettytime(number)
end

Oceananigans.Utils.prettytime(t::Reactant.TracedRNumber) = "TracedRNumber"

function Oceananigans.Utils.prettysummary(concrete_number::ConcretePJRTNumber)
    number = Reactant.to_number(concrete_number)
    return string("ConcretePJRTNumber(", prettysummary(number), ")")
end

function Oceananigans.Utils.prettysummary(concrete_number::ConcreteIFRTNumber)
    number = Reactant.to_number(concrete_number)
    return string("ConcreteIFRTNumber(", prettysummary(number), ")")
end

end # module
