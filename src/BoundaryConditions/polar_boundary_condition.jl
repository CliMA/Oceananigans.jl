using Oceananigans.Grids: inactive_node, new_data

# The condition at a pole of a `LatitudeLongitudeGrid`. With `shift = Nx ÷ 2` the halo rows hold the rows across
# the pole, half a turn away. Otherwise (`shift = nothing`) the boundary takes the zonal mean in `data`.
struct PolarValue{D, S, H}
    data :: D
    side :: S
    shift :: H
end

PolarValue(data, side) = PolarValue(data, side, nothing)

Adapt.adapt_structure(to, pv::PolarValue) = PolarValue(Adapt.adapt(to, pv.data), nothing, pv.shift)

const PolarValueBoundaryCondition{V} = BoundaryCondition{<:Value, <:PolarValue}
const PolarNormalFlowBoundaryCondition{V}  = BoundaryCondition{<:NormalFlow, <:PolarValue}

function PolarValueBoundaryCondition(grid, side, LZ, shift=nothing)
    FT   = eltype(grid)
    loc  = (Nothing, Nothing, LZ)
    data = isnothing(shift) ? new_data(FT, grid, loc) : nothing
    return ValueBoundaryCondition(PolarValue(data, side, shift))
end

function PolarNormalFlowBoundaryCondition(grid, side, LZ, shift=nothing)
    FT   = eltype(grid)
    loc  = (Nothing, Nothing, LZ)
    data = isnothing(shift) ? new_data(FT, grid, loc) : nothing
    return NormalFlowBoundaryCondition(PolarValue(data, side, shift))
end

const PolarBoundaryCondition = Union{PolarValueBoundaryCondition, PolarNormalFlowBoundaryCondition}

maybe_polar_boundary_condition(grid, side, ℓx, ::Nothing, ℓz::LZ) where LZ = nothing
maybe_polar_boundary_condition(grid, side, ℓx, ::Center,  ℓz::LZ) where LZ = PolarValueBoundaryCondition(grid, side, LZ, polar_shift(grid, ℓx))
maybe_polar_boundary_condition(grid, side, ℓx, ::Face,    ℓz::LZ) where LZ = PolarNormalFlowBoundaryCondition(grid, side, LZ, polar_shift(grid, ℓx))

# Half a turn in cells, where every meridian continues along a grid meridian across the pole
polar_shift(grid, ::Nothing) = nothing
function polar_shift(grid, ℓx)
    full_circle = topology(grid, 1) === Grids.Periodic && grid.Lx ≈ 360
    uniform = grid.Δλᶠᵃᵃ isa Number
    deep_enough = grid.Ny > grid.Hy
    return full_circle && uniform && iseven(grid.Nx) && deep_enough ? grid.Nx ÷ 2 : nothing
end

const AcrossPole = PolarValue{<:Any, <:Any, <:Integer}
const AcrossPoleValueBC = BoundaryCondition{<:Value, <:AcrossPole}
const AcrossPoleNormalFlowBC = BoundaryCondition{<:NormalFlow, <:AcrossPole}

# The unit vectors of longitude and latitude both reverse across a pole
@inline across_pole_sign(c, loc) = one(eltype(c))
@inline across_pole_sign(c, ::Tuple{<:Face, <:Center, <:Any}) = -one(eltype(c))
@inline across_pole_sign(c, ::Tuple{<:Center, <:Face, <:Any}) = -one(eltype(c))

@inline opposite_index(i, grid, bc) = ifelse(i > bc.condition.shift, i - bc.condition.shift, i + bc.condition.shift)

@inline function _fill_south_halo!(i, k, grid, c, bc::AcrossPoleValueBC, loc, args...)
    i′ = opposite_index(i, grid, bc)
    σ = across_pole_sign(c, loc)
    for h in 1:grid.Hy
        @inbounds c[i, 1 - h, k] = σ * c[i′, h, k]
    end
    return nothing
end

@inline function _fill_north_halo!(i, k, grid, c, bc::AcrossPoleValueBC, loc, args...)
    i′ = opposite_index(i, grid, bc)
    σ = across_pole_sign(c, loc)
    for h in 1:grid.Hy
        @inbounds c[i, grid.Ny + h, k] = σ * c[i′, grid.Ny + 1 - h, k]
    end
    return nothing
end

# The face at the pole takes the mean of its two neighbors on the great circle through the pole
@inline function _fill_south_halo!(i, k, grid, c, bc::AcrossPoleNormalFlowBC, loc, args...)
    i′ = opposite_index(i, grid, bc)
    σ = across_pole_sign(c, loc)
    @inbounds c[i, 1, k] = (c[i, 2, k] + σ * c[i′, 2, k]) / 2
    for h in 1:grid.Hy
        @inbounds c[i, 1 - h, k] = σ * c[i′, 1 + h, k]
    end
    return nothing
end

@inline function _fill_north_halo!(i, k, grid, c, bc::AcrossPoleNormalFlowBC, loc, args...)
    i′ = opposite_index(i, grid, bc)
    σ = across_pole_sign(c, loc)
    @inbounds c[i, grid.Ny + 1, k] = (c[i, grid.Ny, k] + σ * c[i′, grid.Ny, k]) / 2
    for h in 1:lastindex(c, 2)-grid.Ny-1 # a sharded field at y faces stores one halo row fewer
        @inbounds c[i, grid.Ny + 1 + h, k] = σ * c[i′, grid.Ny + 1 - h, k]
    end
    return nothing
end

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

update_pole_value!(::AcrossPole, c, grid, loc) = nothing

function update_pole_value!(bc::PolarValue, c, grid, loc)
    j = bc.side == :north ? grid.Ny : 1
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
