"""
$(TYPEDSIGNATURES)

Wrap a `VectorInvariant` `scheme` so that `U_dot_∇u` and `U_dot_∇v` only compute the Bernoulli head.
The horizontal and vertical advection terms are computed in separate kernels,
which lowers the register use of the momentum tendency kernels.
"""
struct PartialVectorInvariant{N, FT, TD, S} <: AbstractAdvectionScheme{N, FT, TD}
    scheme :: S
end

PartialVectorInvariant(scheme::VectorInvariant{N, FT, TD}) where {N, FT, TD} = PartialVectorInvariant{N, FT, TD, typeof(scheme)}(scheme)

Adapt.adapt_structure(to, advection::PartialVectorInvariant) = PartialVectorInvariant(Adapt.adapt(to, advection.scheme))
Architectures.on_architecture(to, advection::PartialVectorInvariant) = PartialVectorInvariant(on_architecture(to, advection.scheme))

Base.summary(advection::PartialVectorInvariant) = string("PartialVectorInvariant(", summary(advection.scheme), ")")

TimeSteppers.time_discretization(advection::PartialVectorInvariant) = TimeSteppers.time_discretization(advection.scheme)
@inline vertical_scheme(advection::PartialVectorInvariant) = vertical_scheme(advection.scheme)

@inline U_dot_∇u(i, j, k, grid, advection::PartialVectorInvariant, U) = bernoulli_head_U(i, j, k, grid, advection.scheme, U.u, U.v)
@inline U_dot_∇v(i, j, k, grid, advection::PartialVectorInvariant, U) = bernoulli_head_V(i, j, k, grid, advection.scheme, U.u, U.v)

@inline U_dot_∇u_hydrostatic_metric(i, j, k, grid::HCGOrIBG, ::PartialVectorInvariant, U, V) = zero(grid)
@inline U_dot_∇v_hydrostatic_metric(i, j, k, grid::HCGOrIBG, ::PartialVectorInvariant, U, V) = zero(grid)

# The shallow water model computes vector-invariant advection term by term
@inline horizontal_advection_U(i, j, k, grid, advection::PartialVectorInvariant, u, v) = horizontal_advection_U(i, j, k, grid, advection.scheme, u, v)
@inline horizontal_advection_V(i, j, k, grid, advection::PartialVectorInvariant, u, v) = horizontal_advection_V(i, j, k, grid, advection.scheme, u, v)
@inline bernoulli_head_U(i, j, k, grid, advection::PartialVectorInvariant, u, v) = bernoulli_head_U(i, j, k, grid, advection.scheme, u, v)
@inline bernoulli_head_V(i, j, k, grid, advection::PartialVectorInvariant, u, v) = bernoulli_head_V(i, j, k, grid, advection.scheme, u, v)

"""
$(TYPEDSIGNATURES)

Return `advection` wrapped in `PartialVectorInvariant` on architectures whose momentum tendency
kernels run faster when vector-invariant advection is computed in separate kernels, and `advection` otherwise.
"""
partial_momentum_advection(advection, arch) = advection
