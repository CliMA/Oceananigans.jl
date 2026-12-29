using Oceananigans: prognostic_state, restore_prognostic_state!
using Oceananigans.Grids: grid, unwrapped_eltype

struct ZeroField{T, N} <: AbstractField{Nothing, Nothing, Nothing, Nothing, T, N} end
struct OneField{T, N} <: AbstractField{Nothing, Nothing, Nothing, Nothing, T, N} end

# The plain number type: inside a Reactant-compiled function `eltype(grid)` is a traced number type,
# and `zero(T)` of one inside a kernel is a call into the tracer, which kernel compilation rejects.
ZeroField(T=Int) = ZeroField{unwrapped_eltype(T), 3}() # default 3D, integer 0
OneField(T=Int) = OneField{unwrapped_eltype(T), 3}() # default 3D, integer 1

@inline Base.getindex(::ZeroField{T, N}, ind...) where {N, T} = zero(T)
@inline Base.getindex(::OneField{T, N}, ind...) where {N, T} = one(T)

struct ConstantField{T, N} <: AbstractField{Nothing, Nothing, Nothing, Nothing, T, N}
    constant :: T
    ConstantField{N}(constant::T) where {T, N} = new{T, N}(constant)
end

# Default 3-dimensional field
ConstantField(constant) = ConstantField{3}(constant)

@inline Base.getindex(f::ConstantField, ind...) = f.constant

const CF = Union{ConstantField, ZeroField, OneField}

Grids.grid(::CF) = nothing

# A constant field has no grid, so it broadcasts as the number it holds
Base.Broadcast.broadcastable(field::CF) = field[1, 1, 1]

BoundaryConditions.fill_halo_regions!(::ZeroField, args...; kw...) = nothing
BoundaryConditions.fill_halo_regions!(::ConstantField, args...; kw...) = nothing

Oceananigans.prognostic_state(f::Union{ZeroField, OneField, ConstantField}) = nothing
Oceananigans.restore_prognostic_state!(restored::Union{ZeroField, OneField, ConstantField}, from) = restored
Oceananigans.restore_prognostic_state!(restored::Union{ZeroField, OneField, ConstantField}, ::Nothing) = restored
