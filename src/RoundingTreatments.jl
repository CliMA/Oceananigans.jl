"""
Round-off treatments for sums that accumulate small increments onto a large state, `c ⊕ Δ`.

In reduced precision, round-to-nearest loses any increment smaller than half a unit in the last place
(ulp) of `c`, with the same sign at every time step. A time stepper with a `rounding` treatment forms
its tracer updates as increments and adds them with [`rounded_add!`](@ref):

- `nothing`: the default, plain addition.
- [`RoundToNearest`](@ref): plain addition of the increment.
- [`Compensated`](@ref): Kahan summation, which carries the rounding error of each sum to the next one.
- [`StochasticRounding`](@ref): rounds up or down with probabilities that make the sum exact in expectation.
"""
module RoundingTreatments

export RoundToNearest, Compensated, StochasticRounding

using Oceananigans.Architectures: CPU, child_architecture
using Oceananigans.Utils: SIGNATURES

using Random123: philox

abstract type AbstractRoundingTreatment end

"""
    RoundToNearest()

IEEE round-to-nearest of the sum `c + Δ`.
"""
struct RoundToNearest <: AbstractRoundingTreatment end

"""
    Compensated()

Kahan summation of `c ⊕ Δ`: the rounding error of each sum is kept in a residual field with the shape of `c`
and added to the next increment, so that `c` plus its residual accumulates the increments to twice the working
precision. The time stepper stores and checkpoints one residual per tracer.

```jldoctest
using Oceananigans.RoundingTreatments

Compensated()

# output
Compensated()
```
"""
struct Compensated <: AbstractRoundingTreatment end

struct StochasticRounding{S} <: AbstractRoundingTreatment
    seed :: UInt32
    summation :: S
end

"""
    WidenedSum()

Stochastic rounding of a `Float32` sum computed in `Float64`: random bits are added below the 24 bits of the
`Float32` significand and the sum is truncated toward zero. Other precisions fall back to [`TwoSum`](@ref).
The default on CPUs.
"""
struct WidenedSum end

"""
    TwoSum()

Stochastic rounding of a sum in its own precision: the sum moves to the neighboring float in the direction of
its rounding error `e` with probability `|e| / gap`. The default on GPUs.
"""
struct TwoSum end

"""
$(SIGNATURES)

Stochastic rounding of `c ⊕ Δ`: the sum is rounded to one of the two floats that bracket the exact sum, the
upper one with probability equal to the distance from the lower one divided by the gap between them, so that
its expected value is the exact sum. Needs no storage.

The random numbers come from the counter-based Philox4x32-7 generator of Random123.jl, keyed by
`(seed, iteration)` with counter `(i, j, k, stage_and_field)`, so runs are reproducible across architectures
and restarts. `seed` is reduced modulo 2³².

```jldoctest
using Oceananigans.RoundingTreatments

StochasticRounding(seed = 42)

# output
StochasticRounding(seed=42)
```
"""
StochasticRounding(; seed = 0) = StochasticRounding(seed % UInt32, nothing)

"""
$(SIGNATURES)

Return `rounding` with the summation it uses on `arch`: [`WidenedSum`](@ref) on CPUs and [`TwoSum`](@ref)
elsewhere. Other treatments are returned unchanged.
"""
materialize_rounding(rounding, arch) = rounding
materialize_rounding(r::StochasticRounding{Nothing}, arch) = StochasticRounding(r.seed, default_summation(child_architecture(arch)))

default_summation(::CPU) = WidenedSum()
default_summation(arch) = TwoSum()

Base.show(io::IO, ::RoundToNearest) = print(io, "RoundToNearest()")
Base.show(io::IO, ::Compensated) = print(io, "Compensated()")
Base.show(io::IO, r::StochasticRounding{Nothing}) = print(io, "StochasticRounding(seed=", Int(r.seed), ")")
Base.show(io::IO, r::StochasticRounding) = print(io, "StochasticRounding(seed=", Int(r.seed), ", summation=", nameof(typeof(r.summation)), "())")

#####
##### Counter-based random numbers
#####

"""
$(SIGNATURES)

Return the key that, with the grid indices, determines the random numbers of one sum per grid point: for
[`StochasticRounding`](@ref), `(seed, iteration, stage_and_field)`, where the integers `stage` and `field`
distinguish the sums of one iteration. Other treatments draw no random numbers and return zero.
"""
@inline rounding_key(rounding, iteration, stage, field) = UInt32(0)
@inline rounding_key(r::StochasticRounding, iteration, stage, field) = (r.seed, iteration % UInt32, (stage % UInt32) << 16 | (field % UInt32 & 0xffff))

@inline function random_bits(i, j, k, key)
    seed, iteration, stage_and_field = key
    counter = (i % UInt32, j % UInt32, k % UInt32, stage_and_field)
    return first(philox((seed, iteration), counter, Val(7)))
end

# Uniform in [0, 1) with 24 random bits, exactly representable in Float32
@inline uniform_random(i, j, k, key) = Float32(random_bits(i, j, k, key) >> 8) * Float32(2)^-24

#####
##### Rounded sums
#####

"""
$(SIGNATURES)

Return `a + b` rounded according to `rounding`. `i, j, k` and `key` (from [`rounding_key`](@ref)) seed the
random number of [`StochasticRounding`](@ref).
"""
@inline rounded_add(::Union{Nothing, RoundToNearest}, a, b, i, j, k, key) = a + b

# 29 random bits below the Float32 significand, then truncation toward zero, round up with the right probability
@inline function rounded_add(r::StochasticRounding{WidenedSum}, a::Float32, b, i, j, k, key)
    s = Float64(a) + Float64(b)
    perturbation = UInt64(random_bits(i, j, k, key) >> 3)
    truncated = (reinterpret(UInt64, s) + perturbation) & 0xffff_ffff_e000_0000
    return Float32(reinterpret(Float64, truncated))
end

# TwoSum (Knuth): s + e == a + b exactly. Reassociating these operations (fast-math) would give e = 0.
@inline function rounding_error(a, b, s)
    z = s - a
    return (a - (s - z)) + (b - z)
end

@inline function rounded_add(r::StochasticRounding, a, b, i, j, k, key)
    s = a + b
    e = rounding_error(a, b, s)

    neighbor = ifelse(e > 0, nextfloat(s), prevfloat(s))
    gap = abs(neighbor - s)
    ξ = convert(typeof(s), uniform_random(i, j, k, key))

    return ifelse(ξ * gap < abs(e), neighbor, s)
end

"""
$(SIGNATURES)

Return `a + b` rounded according to `rounding`, as [`rounded_add`](@ref). [`Compensated`](@ref) adds
`residual[i, j, k]` to `b` and replaces it with the rounding error of the sum.
"""
@inline rounded_add!(residual, rounding, a, b, i, j, k, key) = rounded_add(rounding, a, b, i, j, k, key)

@inline function rounded_add!(residual, ::Compensated, a, b, i, j, k, key)
    @inbounds begin
        y = b + residual[i, j, k]
        s = a + y
        residual[i, j, k] = rounding_error(a, y, s)
    end
    return s
end

end # module
