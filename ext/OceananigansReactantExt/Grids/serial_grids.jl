
OceananigansReactantExt.deconcretize(z::StaticVerticalDiscretization) =
    StaticVerticalDiscretization(
        deconcretize(z.cᵃᵃᶠ),
        deconcretize(z.cᵃᵃᶜ),
        deconcretize(z.Δᵃᵃᶠ),
        deconcretize(z.Δᵃᵃᶜ),
        deconcretize(z.Δ⁻¹ᵃᵃᶠ),
        deconcretize(z.Δ⁻¹ᵃᵃᶜ)
    )

# TODO: handle MutableVerticalDiscretization in grid constructors
OceananigansReactantExt.deconcretize(z::MutableVerticalDiscretization) = z
OceananigansReactantExt.deconcretize(gfb::GridFittedVerticalBoundaries) =
    GridFittedVerticalBoundaries(deconcretize(gfb.bottom_height),
                                 deconcretize(gfb.top_height),
                                 gfb.immersed_condition,
                                 deconcretize(gfb.bottom_cell_index),
                                 deconcretize(gfb.top_cell_index))

const ReactantHeightBacking = Union{
    Reactant.AnyTracedRArray,
    AnyConcreteReactantArray,
}
const ReactantHeightArray = Union{
    ReactantHeightBacking,
    OffsetArray{<:Any, <:Any, <:ReactantHeightBacking},
    StaticStridesOffsetArray{<:Any, <:Any, <:Any, <:Any, <:ReactantHeightBacking},
}
const ReactantGridFittedVerticalBoundaries = Union{
    GridFittedVerticalBoundaries{<:ReactantHeightArray},
    GridFittedVerticalBoundaries{<:Any, <:ReactantHeightArray},
}

# Preserve materialized heights when adapting for Reactant so `bottom_height` and
# `top_height` read the 2D array directly instead of gathering `z.cᵃᵃᶠ[bottom_cell_index]`.
function _adapt_grid_fitted_vertical_boundaries(to, ib::GridFittedVerticalBoundaries)
    return GridFittedVerticalBoundaries(Adapt.adapt(to, ib.bottom_height),
                                        Adapt.adapt(to, ib.top_height),
                                        Adapt.adapt(to, ib.immersed_condition),
                                        Adapt.adapt(to, ib.bottom_cell_index),
                                        Adapt.adapt(to, ib.top_cell_index))
end

Adapt.adapt_structure(to, ib::ReactantGridFittedVerticalBoundaries) =
    _adapt_grid_fitted_vertical_boundaries(to, ib)

Adapt.adapt_structure(to::Reactant.ConcreteRArrayAdaptor, ib::GridFittedVerticalBoundaries) =
    _adapt_grid_fitted_vertical_boundaries(to, ib)

Adapt.adapt_structure(to::Reactant.ConcreteRArrayAdaptor, ib::ReactantGridFittedVerticalBoundaries) =
    _adapt_grid_fitted_vertical_boundaries(to, ib)

const CPUImmersedBoundaryGrid{FT, TX, TY, TZ, G, I, M, S} =
    ImmersedBoundaryGrid{FT, TX, TY, TZ, G, I, M, S, <:CPU}

function constant_with_arch(cpu_grid::AbstractUnderlyingGrid, arch)
    GridType = unparameterized_type(typeof(cpu_grid))
    other_names = propertynames(cpu_grid)[2:end] # exclude architecture
    other_properties = Tuple(getproperty(cpu_grid, name) for name in other_names)
    TX, TY, TZ = Oceananigans.Grids.topology(cpu_grid)
    return GridType{TX, TY, TZ}(arch, other_properties...)
end

function constant_with_arch(cpu_ibg::CPUImmersedBoundaryGrid, arch)
    underlying_grid = constant_with_arch(cpu_ibg.underlying_grid, arch)
    TX, TY, TZ = Oceananigans.Grids.topology(cpu_ibg)
    return ImmersedBoundaryGrid{TX, TY, TZ}(underlying_grid,
                                            cpu_ibg.immersed_boundary,
                                            constant_with_arch(cpu_ibg.interior_active_cells, arch),
                                            constant_with_arch(cpu_ibg.active_z_columns, arch))
end

constant_with_arch(::Nothing, arch) = nothing
constant_with_arch(map::SubArray, arch) = SubArray(StructureOfArrays(parent(map)), parentindices(map))
