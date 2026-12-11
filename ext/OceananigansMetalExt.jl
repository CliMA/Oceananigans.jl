module OceananigansMetalExt

using AbstractFFTs: plan_fft!, plan_ifft!
using Adapt: Adapt
using Base: TwicePrecision
using Metal: Metal, MtlArray
using Oceananigans: Oceananigans, CPU, GPU
using Oceananigans.Architectures: Architectures
using Oceananigans.Grids: BoundaryTopology, Periodic
using Oceananigans.Solvers: Solvers
using Oceananigans.Utils: Utils as UT

const MetalGPU = GPU{<:Metal.MetalBackend}
MetalGPU() = GPU(Metal.MetalBackend())
Base.summary(::MetalGPU) = "MetalGPU"

Architectures.architecture(::MtlArray) = MetalGPU()
Architectures.architecture(::Type{MtlArray}) = MetalGPU()

Architectures.array_type(::MetalGPU) = MtlArray

# Metal has no Float64
Architectures.convert_to_device(::MetalGPU, args) = Adapt.adapt(Architectures.Float32Adaptor(), args)

Architectures.on_architecture(::MetalGPU, a::Number) = a
Architectures.on_architecture(::MetalGPU, a::Array) = MtlArray(a)
Architectures.on_architecture(::MetalGPU, a::Array{Float64}) = MtlArray(convert(Array{Float32}, a)) # Metal has no Float64
Architectures.on_architecture(::MetalGPU, a::BitArray) = MtlArray(a)
Architectures.on_architecture(::CPU, a::MtlArray) = Array(a)
Architectures.on_architecture(::MetalGPU, a::MtlArray) = a

# Convert StepRangeLen with ref/step::Float64 to ref/step::Float32 for Metal architecture
function Architectures.on_architecture(::MetalGPU, s::StepRangeLen{FT, Float64, Float64}) where FT
    ref = convert(TwicePrecision{Float32}, s.ref)
    step = convert(TwicePrecision{Float32}, s.step)
    len = s.len
    offset = s.offset
    return StepRangeLen{FT}(ref, step, len, offset)
end

function Solvers.plan_forward_transform(A::MtlArray, ::Union{BoundaryTopology, Periodic}, dims, planner_flag)
    length(dims) == 0 && return nothing
    return plan_fft!(A, dims)
end

function Solvers.plan_backward_transform(A::MtlArray, ::Union{BoundaryTopology, Periodic}, dims, planner_flag)
    length(dims) == 0 && return nothing
    return plan_ifft!(A, dims)
end

# `Base.cbrt(::Float32)` refines in Float64 and Metal has no `air.cbrt.f32`; `^` lowers to
# `air.pow.f32`, which zeroes subnormals. Remove after JuliaGPU/Metal.jl#952.
Metal.@device_override @inline UT.f32_safe_cbrt(x::Float32) = copysign(abs(x)^(1f0/3f0), x)

end # module
