using Oceananigans.Grids: inactive_node, new_data

struct PolarValue{D, S}
    data :: D
    side :: S
end

# Output files of older versions hold the side as a `Symbol` (up to v0.121.0) or a `Val` (v0.121.1)
polar_side(side::Union{South, North}) = side
polar_side(side) = side in (:north, Val(:north)) ? North() : South()

Adapt.adapt_structure(to, pv::PolarValue) = PolarValue(Adapt.adapt(to, pv.data), polar_side(pv.side))

const PolarValueBoundaryCondition{V} = BoundaryCondition{<:Value, <:PolarValue}
const PolarNormalFlowBoundaryCondition{V}  = BoundaryCondition{<:NormalFlow, <:PolarValue}

function PolarValueBoundaryCondition(grid, side, LZ)
    FT   = eltype(grid)
    loc  = (Nothing, Nothing, LZ)
    data = new_data(FT, grid, loc)
    return ValueBoundaryCondition(PolarValue(data, side))
end

function PolarNormalFlowBoundaryCondition(grid, side, LZ)
    FT   = eltype(grid)
    loc  = (Nothing, Nothing, LZ)
    data = new_data(FT, grid, loc)
    return NormalFlowBoundaryCondition(PolarValue(data, side))
end

const PolarBoundaryCondition = Union{PolarValueBoundaryCondition, PolarNormalFlowBoundaryCondition}

maybe_polar_boundary_condition(grid, side, ::Nothing, ℓz::LZ) where LZ = nothing
maybe_polar_boundary_condition(grid, side, ::Center,  ℓz::LZ) where LZ = PolarValueBoundaryCondition(grid, side, LZ)
maybe_polar_boundary_condition(grid, side, ::Face,    ℓz::LZ) where LZ = PolarNormalFlowBoundaryCondition(grid, side, LZ)

# Just a column
@inline getbc(pv::PolarValue, i, k, args...) = @inbounds pv.data[1, 1, k]

@kernel function _average_pole_value!(data, c, j, grid, loc)
    i′, j′, k = @index(Global, NTuple)
    c̄ = zero(grid)
    n = 0
    @inbounds for i in 1:grid.Nx
        inactive = inactive_node(i, j, k, grid, loc...)
        c̄ += ifelse(inactive, zero(c̄), c[i, j, k])
        n += ifelse(inactive, 0, 1)
    end
    @inbounds data[i′, j′, k] = ifelse(n == 0, zero(c̄), c̄ / n)
end

# The row next to the pole whose zonal mean gives the pole value. The first row of a field at `Face`
# is the south pole itself, so the row after it is used.
pole_row(::North, grid, ℓy) = grid.Ny
pole_row(::South, grid, ::Center) = 1
pole_row(::South, grid, ::Face) = 2

function update_pole_value!(bc::PolarValue, c, grid, loc)
    j = pole_row(polar_side(bc.side), grid, loc[2])
    Nz = size(c, 3)
    Oz = OffsetArrays.offsets(c)[3]
    params = KernelParameters(1:1, 1:1, 1+Oz:Nz+Oz)
    launch!(architecture(bc.data), grid, params, _average_pole_value!, bc.data, c, j, grid, loc)
    return nothing
end

# The pole value is refreshed before every fill, also when normal-flow halos are skipped
@inline fills_halo(::PolarValueBoundaryCondition, fill_normal_flow_bcs) = true
@inline fills_halo(::PolarNormalFlowBoundaryCondition, fill_normal_flow_bcs) = true
@inline prepare_halo_fill!(bc::PolarBoundaryCondition, c, grid, loc) = update_pole_value!(bc.condition, c, grid, loc)
