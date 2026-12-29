using Adapt
using Oceananigans.Fields: AbstractField, default_indices, instantiated_location
using Oceananigans.Grids: AbstractGrid, rnode, xnode, ynode, znode, λnode, φnode
using Oceananigans.Operators: Operators, Ax, Ay, Az, RNode, XNode, YNode, ZNode, volume, Δr, Δx, Δy, Δz, Δλ, Δφ, ΛNode,
                              ΦNode

const GridMetric = Union{XNode, YNode, ZNode, ΛNode, ΦNode, RNode,
                         typeof(Δx),
                         typeof(Δy),
                         typeof(Δz),
                         typeof(Δr),
                         typeof(Δλ),
                         typeof(Δφ),
                         typeof(Ax),
                         typeof(Ay),
                         typeof(Az),
                         typeof(volume)} # Do we want it to be `volume` or just `V` like in the Operators module?

metric_function(loc, ::XNode) = xnode
metric_function(loc, ::YNode) = ynode
metric_function(loc, ::ZNode) = znode
metric_function(loc, ::ΛNode) = λnode
metric_function(loc, ::ΦNode) = φnode
metric_function(loc, ::RNode) = rnode

"""
$(TYPEDSIGNATURES)

Return the function associated with `metric::GridMetric` at `loc`ation.
"""
function metric_function(loc, metric)
    code = Tuple(interpolation_code(ℓ) for ℓ in loc)
    if metric isa typeof(volume)
        metric_function_symbol = Symbol(:V, code...)
    else
        metric_function_symbol = Symbol(metric, code...)
    end
    return getglobal(Operators, metric_function_symbol)
end

"""
$(TYPEDSIGNATURES)

Return a `KernelFunctionOperation` of `metric` that participates
in a `BinaryOperation` at `loc`ation of the `grid`.

Example
=======

```jldoctest
julia> using Oceananigans

julia> using Oceananigans.AbstractOperations: Ax, grid_metric_operation

julia> Axᶠᶜᶜ = grid_metric_operation((Face, Center, Center), Ax, RectilinearGrid(size=(2, 2, 3), extent=(1, 2, 3)))
KernelFunctionOperation at (Face, Center, Center)
├── grid: 2×2×3 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 2×2×3 halo
├── kernel_function: Axᶠᶜᶜ (generic function with 2 methods)
└── arguments: ()
```

```jldoctest
julia> using Oceananigans

julia> c = CenterField(RectilinearGrid(size=(1, 1, 1), extent=(1, 2, 3)));

julia> using Oceananigans.Operators: Δz

julia> c_dz = c * Δz; # returns BinaryOperation between Field and GridMetric

julia> set!(c, 1);

julia> c_dz[1, 1, 1]
3.0
```
"""
grid_metric_operation(loc::Tuple{LX, LY, LZ}, metric, grid) where {LX<:Location, LY<:Location, LZ<:Location} =
    KernelFunctionOperation{LX, LY, LZ}(metric_function(loc, metric), grid)

# Instantiated location if location types are passed as values
grid_metric_operation(Loc::Tuple, metric, grid) = grid_metric_operation((Loc[1](), Loc[2](), Loc[3]()), metric, grid)

const NodeMetric = Union{XNode, YNode, ZNode, ΛNode, ΦNode, RNode}

function grid_metric_operation(loc::Tuple{LX, LY, LZ}, metric::NodeMetric, grid) where {LX<:Location, LY<:Location, LZ<:Location}
    ℓx, ℓy, ℓz = loc
    ξnode = metric_function(loc, metric)
    return KernelFunctionOperation{LX, LY, LZ}(ξnode, grid, ℓx, ℓy, ℓz)
end

#####
##### Spacings
#####

# Docstrings for xspacings, yspacings, λspacings, φspacings live in
# src/Grids/nodes_and_spacings.jl and for zspacings, rspacings in
# src/Grids/vertical_discretization.jl so that @autodocs picks them up
# from the Oceananigans.Grids module where these functions are exported.

for (spacings, Δ) in ((:xspacings, :Δx), (:yspacings, :Δy), (:zspacings, :Δz),
                      (:λspacings, :Δλ), (:φspacings, :Δφ), (:rspacings, :Δr))
    @eval begin
        function Grids.$spacings(grid, ℓx, ℓy, ℓz)
            LX, LY, LZ = map(typeof, (ℓx, ℓy, ℓz))
            return KernelFunctionOperation{LX, LY, LZ}($Δ, grid, ℓx, ℓy, ℓz)
        end

        @inline Grids.$spacings(field::AbstractField) = Grids.$spacings(field.grid, instantiated_location(field)...)

        # Some defaults for e.g. easy CFL computations.
        @inline Grids.$spacings(grid::AbstractGrid) = Grids.$spacings(grid, Center(), Center(), Center())
    end
end
