# Vector-invariant momentum advection in three kernels: horizontal, + vertical, + Bernoulli head with the other terms

"""
$(TYPEDSIGNATURES)

A `VectorInvariant` `scheme` whose horizontal and vertical advection terms are already summed in
`partial_tendency`, so that `U_dot_∇u` and `U_dot_∇v` only add the Bernoulli head.
"""
struct PartialVectorInvariant{S, G}
    scheme :: S
    partial_tendency :: G
end

Adapt.adapt_structure(to, advection::PartialVectorInvariant) =
    PartialVectorInvariant(Adapt.adapt(to, advection.scheme), Adapt.adapt(to, advection.partial_tendency))

@inline Advection.U_dot_∇u(i, j, k, grid, advection::PartialVectorInvariant, U) =
    @inbounds advection.partial_tendency[i, j, k] + bernoulli_head_U(i, j, k, grid, advection.scheme, U.u, U.v)

@inline Advection.U_dot_∇v(i, j, k, grid, advection::PartialVectorInvariant, U) =
    @inbounds advection.partial_tendency[i, j, k] + bernoulli_head_V(i, j, k, grid, advection.scheme, U.u, U.v)

for grid_type in (:Any, :HCGOrIBG)
    @eval begin
        @inline Advection.U_dot_∇u_hydrostatic_metric(i, j, k, grid::$grid_type, advection::PartialVectorInvariant, U, V) =
            Advection.U_dot_∇u_hydrostatic_metric(i, j, k, grid, advection.scheme, U, V)

        @inline Advection.U_dot_∇v_hydrostatic_metric(i, j, k, grid::$grid_type, advection::PartialVectorInvariant, U, V) =
            Advection.U_dot_∇v_hydrostatic_metric(i, j, k, grid, advection.scheme, U, V)
    end
end

"""
$(TYPEDSIGNATURES)

Return `true` if vector-invariant momentum advection is computed in separate kernels on `arch`,
which lowers the register use of the momentum tendency kernels.
"""
split_momentum_advection(arch) = false

"""
$(TYPEDSIGNATURES)

Write the horizontal and vertical advection terms of vector-invariant `advection` to `Gⁿ.u` and
`Gⁿ.v`, and return the advection schemes the `u` and `v` tendency kernels should use.
Other advection schemes are left to the tendency kernels.
"""
compute_partial_momentum_advection!(Gⁿ, grid, kernel_parameters, advection, velocities) = (u = advection, v = advection)

function compute_partial_momentum_advection!(Gⁿ, grid, kernel_parameters, advection::VectorInvariant, velocities)
    arch = architecture(grid)

    launch!(arch, grid, kernel_parameters, _horizontal_advection_U!, Gⁿ.u, grid, advection, velocities)
    launch!(arch, grid, kernel_parameters, _add_vertical_advection_U!, Gⁿ.u, grid, advection, velocities)
    launch!(arch, grid, kernel_parameters, _horizontal_advection_V!, Gⁿ.v, grid, advection, velocities)
    launch!(arch, grid, kernel_parameters, _add_vertical_advection_V!, Gⁿ.v, grid, advection, velocities)

    return (u = PartialVectorInvariant(advection, Gⁿ.u), v = PartialVectorInvariant(advection, Gⁿ.v))
end

@kernel function _horizontal_advection_U!(Gu, grid, advection, velocities)
    i, j, k = @index(Global, NTuple)
    @inbounds Gu[i, j, k] = horizontal_advection_U(i, j, k, grid, advection, velocities.u, velocities.v)
end

@kernel function _add_vertical_advection_U!(Gu, grid, advection, velocities)
    i, j, k = @index(Global, NTuple)
    @inbounds Gu[i, j, k] = Gu[i, j, k] + vertical_advection_U(i, j, k, grid, advection, velocities)
end

@kernel function _horizontal_advection_V!(Gv, grid, advection, velocities)
    i, j, k = @index(Global, NTuple)
    @inbounds Gv[i, j, k] = horizontal_advection_V(i, j, k, grid, advection, velocities.u, velocities.v)
end

@kernel function _add_vertical_advection_V!(Gv, grid, advection, velocities)
    i, j, k = @index(Global, NTuple)
    @inbounds Gv[i, j, k] = Gv[i, j, k] + vertical_advection_V(i, j, k, grid, advection, velocities)
end
