using Oceananigans: prognostic_state, restore_prognostic_state!
using Oceananigans.Architectures: CPU, convert_to_device, on_architecture
using Oceananigans.BoundaryConditions: AbstractBoundaryConditionClassification, BoundaryCondition, LeftBoundary, MCBC,
                                       NFBC, RightBoundary, Zipper, construct_boundary_conditions_kernels,
                                       halo_fill_args, validate_boundary_condition_architecture,
                                       validate_boundary_condition_topology
using Oceananigans.Grids: default_indices, halo_size, index_range_contains, interior_parent_indices, offset_data,
                          parent_index_range, validate_indices
using Oceananigans.Utils: @apply_regionally, getregion

using Base: @propagate_inbounds
using GPUArraysCore: @allowscalar
using KernelAbstractions: @index, @kernel
using LinearAlgebra: LinearAlgebra
using ReactantCore: ReactantCore
using Statistics: Statistics

#####
##### The bees knees
#####

# Holds a grid by reference, so that fields do not each store a copy of it and can share one reference.
mutable struct GridReference{G}
    const grid :: G
end

@inline grid_reference(grid) = GridReference(grid)
@inline grid_reference(reference::GridReference) = reference

@inline dereference_grid(grid) = grid
@inline dereference_grid(reference::GridReference) = reference.grid

# So that JLD2 can load fields that were saved with the grid itself.
Base.convert(::Type{GridReference{G}}, grid::G) where G <: AbstractGrid = GridReference(grid)

struct Field{LX, LY, LZ, O, G, I, D, T, B, S, F} <: AbstractField{LX, LY, LZ, G, T, 3}
    grid :: GridReference{G} # `field.grid` returns the grid itself
    data :: D
    boundary_conditions :: B
    indices :: I
    operand :: O
    status :: S
    communication_buffers :: F

    # Inner constructor that does not validate _anything_! `grid` can be a grid or a `GridReference`.
    Base.@constprop :aggressive function Field{LX, LY, LZ}(grid, data::D, bcs::B, indices::I, op::O, status::S, buffers::F) where {LX, LY, LZ, D, B, O, S, I, F}
        reference = grid_reference(grid)
        grid = dereference_grid(reference)
        G = typeof(grid)
        T = eltype(data)
        @apply_regionally local_bcs = construct_boundary_conditions_kernels(bcs, data, grid, (LX(), LY(), LZ()), indices) # Adding the kernels to the bcs
        return new{LX, LY, LZ, O, G, I, D, T, typeof(local_bcs), S, F}(reference, data, local_bcs, indices, op, status, buffers)
    end
end

Base.@constprop :aggressive @inline Base.getproperty(f::Field, name::Symbol) =
    name === :grid ? dereference_grid(getfield(f, :grid)) : getfield(f, name)

# What is left of a `Field` that reaches a kernel with its location, because it is reduced or because it is a
# boundary condition windowed to a plane. It is immutable, as the arguments of a GPU kernel have to be.
struct KernelField{LX, LY, LZ, I, D, T} <: AbstractField{LX, LY, LZ, Nothing, T, 3}
    grid :: Nothing # as for any adapted field
    data :: D
    indices :: I

    KernelField{LX, LY, LZ}(data::D, indices::I=nothing) where {LX, LY, LZ, D, I} =
        new{LX, LY, LZ, I, D, eltype(data)}(nothing, data, indices)
end

Adapt.adapt_structure(to, f::KernelField{LX, LY, LZ}) where {LX, LY, LZ} =
    KernelField{LX, LY, LZ}(adapt(to, f.data), f.indices)
Adapt.parent_type(::Type{<:KernelField{LX, LY, LZ, I, D}}) where {LX, LY, LZ, I, D} = D

@propagate_inbounds Base.getindex(f::KernelField, inds...) = getindex(f.data, inds...)
@propagate_inbounds Base.setindex!(f::KernelField, val, i, j, k) = setindex!(f.data, val, i, j, k)
@propagate_inbounds Base.lastindex(f::KernelField) = lastindex(f.data)
@propagate_inbounds Base.lastindex(f::KernelField, dim) = lastindex(f.data, dim)
@inline Base.parent(f::KernelField) = parent(f.data)

#####
##### Constructor utilities
#####

function validate_field_data(loc, data, grid, indices)
    Fx, Fy, Fz = total_size(grid, loc, indices)

    if size(data) != (Fx, Fy, Fz)
        LX, LY, LZ = loc
        e = "Cannot construct field at ($LX, $LY, $LZ) with size(data)=$(size(data)). " *
            "`data` must have size ($Fx, $Fy, $Fz)."
        throw(ArgumentError(e))
    end

    return nothing
end

const ValidFaceBCS = Union{NFBC, Nothing, Missing, MCBC}

validate_boundary_condition_location(bc, ::Center, side)            = nothing  # anything goes for centers
validate_boundary_condition_location(::Nothing, ::Nothing, side)    = nothing  # its nothing or nothing
validate_boundary_condition_location(::ValidFaceBCS, ::Face, side)  = nothing  # only open, connected or nothing on faces
validate_boundary_condition_location(bc, loc, side)                 =  throw(ArgumentError("Cannot specify $side boundary condition $bc on a field at $(loc)!")) # everything else is wrong!
validate_boundary_condition_location(bc::Zipper, loc::Center, side) = side == :north ? nothing : throw(ArgumentError("Cannot specify $side boundary condition $bc on a field at $(loc) (north only)!"))
validate_boundary_condition_location(bc::Zipper, loc::Face, side)   = side == :north ? nothing : throw(ArgumentError("Cannot specify $side boundary condition $bc on a field at $(loc) (north only)!"))

validate_boundary_conditions(loc, grid, ::Missing) = nothing
validate_boundary_conditions(loc, grid, ::Nothing) = nothing

function validate_boundary_conditions(loc, grid, bcs)
    sides = (:east, :west, :north, :south, :bottom, :top)
    directions = (1, 1, 2, 2, 3, 3)

    for (side, dir) in zip(sides, directions)
        topo = topology(grid, dir)()
        ℓ = loc[dir]
        bc = getproperty(bcs, side)

        # Check that boundary condition jives with the grid topology
        validate_boundary_condition_topology(bc, topo, side)

        # Check that boundary condition is valid given field location
        topo isa BoundaryTopology && validate_boundary_condition_location(bc, ℓ, side)

        # Check that boundary condition arrays, if used, are on the right architecture
        validate_boundary_condition_architecture(bc, architecture(grid), side)
    end

    return nothing
end


#####
##### Some basic constructors
#####

# Common outer constructor for all field flavors that performs input validation
Base.@constprop :aggressive function Field(loc::Tuple{<:LX, <:LY, <:LZ}, grid::AbstractGrid, data, bcs, indices, op=nothing, status=nothing) where {LX, LY, LZ}
    @apply_regionally indices = validate_indices(indices, loc, grid)
    @apply_regionally validate_field_data(loc, data, grid, indices)
    @apply_regionally validate_boundary_conditions(loc, grid, bcs)
    buffers = communication_buffers(grid, data, bcs)
    return Field{LX, LY, LZ}(grid, data, bcs, indices, op, status, buffers)
end

# Allocator for buffers used in fields that require ``communication''
# Extended in the `DistributedComputations` and the `MultiRegion` module
communication_buffers(grid, data, bcs) = nothing

"""
    Field{LX, LY, LZ}(grid::AbstractGrid,
                      ::Type{T}=eltype(grid); kw...) where {LX, LY, LZ, T}

Construct a `Field` on `grid` with data type `T` at the location `(LX, LY, LZ)`.
Each of `(LX, LY, LZ)` is either `Center` or `Face` and determines the field's
location in `(x, y, z)` respectively.

Keyword arguments
=================

- `data :: AbstractOffsetArray`: An offset array with the fields data. If nothing is provided the
  field is filled with zeros.
- `boundary_conditions`: If nothing is provided, then field is created using the default
  boundary conditions via [`FieldBoundaryConditions`](@ref).
- `indices`: Used to prescribe where a reduced field lives on. For example, at which `k` index
  does a two-dimensional ``x``-``y`` field lives on. Default: `(:, :, :)`.

Example
=======

A field at location `(Face, Face, Center)`.

```jldoctest fields
julia> using Oceananigans

julia> grid = RectilinearGrid(size=(2, 3, 4), extent=(1, 1, 1));

julia> ω = Field{Face, Face, Center}(grid)
2×3×4 Field{Face, Face, Center} on RectilinearGrid on CPU
├── grid: 2×3×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 2×3×3 halo
├── boundary conditions: FieldBoundaryConditions
│   └── west: Periodic, east: Periodic, south: Periodic, north: Periodic, bottom: ZeroFlux, top: ZeroFlux, immersed: Nothing
└── data: 6×9×10 StaticStridesOffsetArray(::Array{Float64, 3}, -1:4, -2:6, -2:7) with eltype Float64 with indices -1:4×-2:6×-2:7
    └── max=0.0, min=0.0, mean=0.0
```

Now, using `indices` we can create a two dimensional ``x``-``y`` field at location
`(Face, Face, Center)` to compute, e.g., the vertical vorticity ``∂v/∂x - ∂u/∂y``
at the fluid's surface ``z = 0``, which for `Center` corresponds to `k = Nz`.

```jldoctest fields
julia> u = XFaceField(grid); v = YFaceField(grid);

julia> set!(u, (x, y, z) -> x * y); set!(v, (x, y, z) -> x^2 * y);

julia> ωₛ = Field(∂x(v) - ∂y(u), indices=(:, :, grid.Nz))
2×3×1 Field{Face, Face, Center} on RectilinearGrid on CPU
├── grid: 2×3×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 2×3×3 halo
├── boundary conditions: FieldBoundaryConditions
│   └── west: Periodic, east: Periodic, south: Periodic, north: Periodic, bottom: Nothing, top: Nothing, immersed: Nothing
├── indices: (:, :, 4:4)
├── operand: BinaryOperation at (Face, Face, Center)
├── status: time=0.0
└── data: 6×9×1 StaticStridesOffsetArray(::Array{Float64, 3}, -1:4, -2:6, 4:4) with eltype Float64 with indices -1:4×-2:6×4:4
    └── max=0.166667, min=-0.25, mean=-0.0208333
```
"""
Base.@constprop :aggressive function Field{LX, LY, LZ}(grid::AbstractGrid,
                                                       ::Type{T}=eltype(grid);
                                                       kw...) where {LX, LY, LZ, T}

    return Field((LX(), LY(), LZ()), grid, T; kw...)
end

Base.@constprop :aggressive function Field(loc::Tuple, # These are instantiated locations, e.g. (Center(), Face(), nothing)
                                           grid::AbstractGrid,
                                           ::Type{T} = eltype(grid);
                                           indices = default_indices(3),
                                           data = new_data(T, grid, loc, validate_indices(indices, loc, grid)),
                                           boundary_conditions = FieldBoundaryConditions(grid, loc, validate_indices(indices, loc, grid)),
                                           operand = nothing,
                                           status = nothing) where T

    return Field(loc, grid, data, boundary_conditions, indices, operand, status)
end

Field(z::ZeroField; kw...) = z
Field(f::Field; indices=f.indices) = view(f, indices...) # hmm...

"""
$(SIGNATURES)

Return a `Field{Center, Center, Center}` on `grid`.
Additional keyword arguments are passed to the `Field` constructor.
"""
CenterField(grid::AbstractGrid, ::Type{T}=eltype(grid); kw...) where T = Field((Center(), Center(), Center()), grid, T; kw...)

"""
$(SIGNATURES)

Return a `Field{Face, Center, Center}` on `grid`.
Additional keyword arguments are passed to the `Field` constructor.
"""
XFaceField(grid::AbstractGrid, ::Type{T}=eltype(grid); kw...) where T = Field((Face(), Center(), Center()), grid, T; kw...)

"""
$(SIGNATURES)

Return a `Field{Center, Face, Center}` on `grid`.
Additional keyword arguments are passed to the `Field` constructor.
"""
YFaceField(grid::AbstractGrid, ::Type{T}=eltype(grid); kw...) where T = Field((Center(), Face(), Center()), grid, T; kw...)

"""
$(SIGNATURES)

Return a `Field{Center, Center, Face}` on `grid`.
Additional keyword arguments are passed to the `Field` constructor.
"""
ZFaceField(grid::AbstractGrid, ::Type{T}=eltype(grid); kw...) where T = Field((Center(), Center(), Face()), grid, T; kw...)

#####
##### Field utils
#####

# Canonical `similar` for Field (doesn't transfer boundary conditions)
function Base.similar(f::Field, grid::AbstractGrid=f.grid)
    loc = instantiated_location(f)
    return Field(loc,
                 grid,
                 new_data(eltype(grid), grid, loc, f.indices),
                 FieldBoundaryConditions(grid, loc, f.indices),
                 f.indices,
                 f.operand,
                 deepcopy(f.status))
end

"""
$(TYPEDSIGNATURES)

Return a `StaticStridesOffsetArray` of `parent(data)`.

If `indices` is not (:, :, :), a `view` of `parent(data)` with `indices`.

If `indices === (:, :, :)`, return a `StaticStridesOffsetArray` of `parent(data)`.
"""
function offset_windowed_data(data, data_indices, loc, grid, view_indices)
    halo = halo_size(grid)
    TX, TY, TZ = topology(grid)
    𝓉x = instantiate(TX)
    𝓉y = instantiate(TY)
    𝓉z = instantiate(TZ)

    topo = (𝓉x, 𝓉y, 𝓉z)
    parent_indices = parent_index_range.(data_indices, view_indices, loc, topo, halo)
    windowed_parent = view(parent(data), parent_indices...)

    sz = size(grid)
    return offset_data(windowed_parent, loc, topo, sz, halo, view_indices)
end

convert_colon_indices(view_indices, field_indices) = view_indices
convert_colon_indices(::Colon, field_indices) = field_indices
"""
$(TYPEDSIGNATURES)

Returns a `Field` with `indices`, whose `data` is
a view into `f`, offset to preserve index meaning.

Example
=======

```@meta
DocTestSetup = quote
   using Random
   Random.seed!(1234)
end
```

```jldoctest
julia> using Oceananigans

julia> grid = RectilinearGrid(size=(2, 3, 4), x=(0, 1), y=(0, 1), z=(0, 1));

julia> c = CenterField(grid);

julia> set!(c, rand(size(c)...))
2×3×4 Field{Center, Center, Center} on RectilinearGrid on CPU
├── grid: 2×3×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 2×3×3 halo
├── boundary conditions: FieldBoundaryConditions
│   └── west: Periodic, east: Periodic, south: Periodic, north: Periodic, bottom: ZeroFlux, top: ZeroFlux, immersed: Nothing
└── data: 6×9×10 StaticStridesOffsetArray(::Array{Float64, 3}, -1:4, -2:6, -2:7) with eltype Float64 with indices -1:4×-2:6×-2:7
    └── max=0.972136, min=0.0149088, mean=0.626341

julia> v = view(c, :, 2:3, 1:2)
2×2×2 Field{Center, Center, Center} on RectilinearGrid on CPU
├── grid: 2×3×4 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 2×3×3 halo
├── boundary conditions: FieldBoundaryConditions
│   └── west: Periodic, east: Periodic, south: Nothing, north: Nothing, bottom: Nothing, top: Nothing, immersed: Nothing
├── indices: (:, 2:3, 1:2)
└── data: 6×2×2 StaticStridesOffsetArray(view(::Array{Float64, 3}, :, 5:6, 4:5), -1:4, 2:3, 1:2) with eltype Float64 with indices -1:4×2:3×1:2
    └── max=0.972136, min=0.0149088, mean=0.59198

julia> size(v)
(2, 2, 2)

julia> v[2, 2, 2] == c[2, 2, 2]
true
```
"""
function Base.view(f::Field, i, j, k)
    grid = f.grid
    loc = instantiated_location(f)

    # Validate indices (convert Int to UnitRange, error for invalid indices)
    view_indices = validate_indices((i, j, k), loc, f.grid)

    if view_indices == f.indices # nothing to "view" here
        return f # we want the whole field after all.
    end

    # Check that the indices actually work here
    @apply_regionally valid_view_indices = map(index_range_contains, f.indices, view_indices)

    all(getregion(valid_view_indices, 1)) ||
        throw(ArgumentError("view indices $((i, j, k)) do not intersect field indices $(f.indices)"))

    @apply_regionally begin
        view_indices = map(convert_colon_indices, view_indices, f.indices)

        # Choice: offset array of view of offset array, or offset array of view?
        #     -> the first retains a reference to the original f.data (a StaticStridesOffsetArray)
        #     -> the second loses it, so we'd have to "re-offset" the underlying data to access.
        #     -> we choose the second here, opting to "reduce indirection" at the cost of "index recomputation".
        #
        # StaticStridesOffsetArray around a view of parent with appropriate indices:
        windowed_data = offset_windowed_data(f.data, f.indices, loc, grid, view_indices)

        boundary_conditions = FieldBoundaryConditions(view_indices, f.boundary_conditions)
    end
    # "Sliced" Fields created here share data with their parent.
    # Therefore we set status=nothing so we don't conflate computation
    # of the sliced field with computation of the parent field.
    status = nothing

    return Field(loc,
                 grid,
                 windowed_data,
                 boundary_conditions,
                 view_indices,
                 f.operand,
                 status)
end

const WindowedData = StaticStridesOffsetArray{<:Any, <:Any, <:Any, <:Any, <:SubArray}
const WindowedField = Field{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:WindowedData}

# Conveniences
Base.view(f::Field, I::Vararg{Colon}) = f
Base.view(f::Field, i) = view(f, i, :, :)
Base.view(f::Field, i, j) = view(f, i, j, :)

Oceananigans.boundary_conditions(not_field) = nothing

@inline Oceananigans.boundary_conditions(f::Field) = f.boundary_conditions
@inline Oceananigans.boundary_conditions(w::WindowedField) = FieldBoundaryConditions(w.indices, w.boundary_conditions)

immersed_boundary_condition(f::Field) = f.boundary_conditions.immersed
data(field::Field) = field.data
data(field::KernelField) = field.data

instantiate(T::Type) = T()
instantiate(t) = t

# Heuristic for tuples
instantiate(T::Tuple{<:Type}) = (T[1]())
instantiate(T::Tuple{<:Type, <:Type}) = (T[1](), T[2]())
instantiate(T::Tuple{<:Type, <:Type, <:Type}) = (T[1](), T[2](), T[3]())
instantiate(T::Tuple{<:Type, <:Type, <:Type, <:Type}) = (T[1](), T[2](), T[3](), T[4]())
instantiate(T::NTuple{N, <:Type}) where N = map(instantiate, T)

"""Return indices that create a `view` over the interior of a Field."""
interior_view_indices(field_indices, interior_indices)   = Colon()
interior_view_indices(::Colon,       interior_indices)   = interior_indices

function interior(a::AbstractOffsetArray,
                  Loc::Tuple,
                  Topo::Tuple,
                  sz::NTuple{N, Int},
                  halo_sz::NTuple{N, Int},
                  ind::Tuple=default_indices(3)) where N

    ℓx, ℓy, ℓz = instantiate(Loc)
    𝓉x, 𝓉y, 𝓉z = instantiate(Topo)
    Nx, Ny, Nz = sz
    Hx, Hy, Hz = halo_sz
    i = interior_parent_indices(ℓx, 𝓉x, Nx, Hx)
    j = interior_parent_indices(ℓy, 𝓉y, Ny, Hy)
    k = interior_parent_indices(ℓz, 𝓉z, Nz, Hz)

    iv = @inbounds interior_view_indices(ind[1], i)
    jv = @inbounds interior_view_indices(ind[2], j)
    kv = @inbounds interior_view_indices(ind[3], k)

    return view(parent(a), iv, jv, kv)
end

"""
$(TYPEDSIGNATURES)

Return a view of `f` that excludes halo points.
"""
interior(f::Field) = interior(f.data, location(f), f.grid, f.indices)
interior(a::AbstractOffsetArray, loc, grid, indices) = interior(a, loc, topology(grid), size(grid), halo_size(grid), indices)
interior(f::Field, I...) = view(interior(f), I...)

ReactantCore.materialize_traced_array(f::Field) =
    ReactantCore.materialize_traced_array(interior(f))

# Don't use axes(f) to checkbounds; use axes(f.data)
Base.checkbounds(f::Field, I...) = Base.checkbounds(f.data, I...)
Base.checkbounds(f::KernelField, I...) = Base.checkbounds(f.data, I...)

@propagate_inbounds Base.getindex(f::Field, inds...) = getindex(f.data, inds...)
@propagate_inbounds Base.getindex(f::Field, i::Int)  = parent(f)[i]
@propagate_inbounds Base.setindex!(f::Field, val, i, j, k) = setindex!(f.data, val, i, j, k)
@propagate_inbounds Base.lastindex(f::Field) = lastindex(f.data)
@propagate_inbounds Base.lastindex(f::Field, dim) = lastindex(f.data, dim)

@inline Base.fill!(f::Field, val) = fill!(parent(f), val)
@inline Base.parent(f::Field) = parent(f.data)
Adapt.adapt_structure(to, f::Field) = Adapt.adapt(to, f.data)
Adapt.parent_type(::Type{<:Field{LX, LY, LZ, O, G, I, D}}) where {LX, LY, LZ, O, G, I, D} = D

Grids.total_size(f::Field) = total_size(f.grid, location(f), f.indices)
@inline Base.size(f::Field)  = size(f.grid, location(f), f.indices)

Base.:(==)(f::Field, a::AbstractArray) = interior(f) == a
Base.:(==)(a::AbstractArray, f::Field) = a == interior(f)

function Base.:(==)(a::Field, b::Field)
    if architecture(a) == architecture(b)
        return interior(a) == interior(b)
    elseif architecture(a) isa CPU && architecture(b) isa GPU
        b_cpu = on_architecture(CPU(), b)
        return a == b_cpu
    elseif architecture(b) isa CPU && architecture(a) isa GPU
        a_cpu = on_architecture(CPU(), a)
        return a_cpu == b
    else
        throw(ArgumentError("Unable to assess the equality of \n $(summary(a)) \n \n versus \n \n $(summary(b))"))
    end
end

#####
##### Move Fields between architectures
#####

Architectures.on_architecture(arch, field::Field{LX, LY, LZ}) where {LX, LY, LZ} =
    Field{LX, LY, LZ}(on_architecture(arch, field.grid),
                      on_architecture(arch, field.data),
                      on_architecture(arch, field.boundary_conditions),
                      on_architecture(arch, field.indices),
                      on_architecture(arch, field.operand),
                      on_architecture(arch, field.status),
                      on_architecture(arch, field.communication_buffers))

#####
##### Interface for field computations
#####

"""
    compute!(field)

Computes `field.data` from `field.operand`.
"""
compute!(field, time=nothing) = field # fallback

compute!(collection::Union{Tuple, NamedTuple}) = map(compute!, collection)

"""
    @compute(exprs...)

Call `compute!` on fields after defining them.
"""
macro compute(def)
    expr = Expr(:block)
    field = def.args[1]
    push!(expr.args, :($(esc(def))))
    push!(expr.args, :(compute!($(esc(field)))))
    return expr
end

# Computation "status" for avoiding unnecessary recomputation
mutable struct FieldStatus{T}
    time :: T
end

FieldStatus() = FieldStatus(0.0)
Adapt.adapt_structure(to, status::FieldStatus) = (; time = status.time)

set_status!(status, time) = nothing
set_status!(status::FieldStatus, time::Nothing) = nothing
set_status!(status::FieldStatus, time) = status.time = time

"""
    FixedTime(time)

Represents a fixed compute time.
"""
struct FixedTime{T}
    time :: T
end

"""
$(TYPEDSIGNATURES)

Computes `field.data` at `time`. Falls back to compute!(field).
"""
compute_at!(field, time) = compute!(field)

"""
$(TYPEDSIGNATURES)

Computes `field.data` if `time != field.status.time`.
"""
function compute_at!(field::Field, time)
    if !(field.status isa FieldStatus) # then always compute:
        compute!(field, time)

    # Otherwise, compute only on initialization or if field.status.time is not current,
    elseif time == zero(time) || time != field.status.time
        compute!(field, time)
    end

    return field
end

# This edge case occurs if `fetch_output` is called with `model::Nothing`.
# We do the safe thing here and always compute.
compute_at!(field::Field, ::Nothing) = compute!(field, nothing)

#####
##### Fields that are reduced along one or more dimensions
#####

const FieldOrKernelField{LX, LY, LZ} = Union{Field{LX, LY, LZ}, KernelField{LX, LY, LZ}}

const XReducedField = FieldOrKernelField{Nothing}
const YReducedField = FieldOrKernelField{<:Any, Nothing}
const ZReducedField = FieldOrKernelField{<:Any, <:Any, Nothing}

const YZReducedField = FieldOrKernelField{<:Any, Nothing, Nothing}
const XZReducedField = FieldOrKernelField{Nothing, <:Any, Nothing}
const XYReducedField = FieldOrKernelField{Nothing, Nothing, <:Any}

const XYZReducedField = FieldOrKernelField{Nothing, Nothing, Nothing}

const ReducedField = Union{XReducedField,
                           YReducedField,
                           ZReducedField,
                           YZReducedField,
                           XZReducedField,
                           XYReducedField,
                           XYZReducedField}

@propagate_inbounds Base.getindex(r::XReducedField, i, j, k) = getindex(r.data, 1, j, k)
@propagate_inbounds Base.getindex(r::YReducedField, i, j, k) = getindex(r.data, i, 1, k)
@propagate_inbounds Base.getindex(r::ZReducedField, i, j, k) = getindex(r.data, i, j, 1)

@propagate_inbounds Base.setindex!(r::XReducedField, v, i, j, k) = setindex!(r.data, v, 1, j, k)
@propagate_inbounds Base.setindex!(r::YReducedField, v, i, j, k) = setindex!(r.data, v, i, 1, k)
@propagate_inbounds Base.setindex!(r::ZReducedField, v, i, j, k) = setindex!(r.data, v, i, j, 1)

@propagate_inbounds Base.getindex(r::YZReducedField, i, j, k) = getindex(r.data, i, 1, 1)
@propagate_inbounds Base.getindex(r::XZReducedField, i, j, k) = getindex(r.data, 1, j, 1)
@propagate_inbounds Base.getindex(r::XYReducedField, i, j, k) = getindex(r.data, 1, 1, k)

@propagate_inbounds Base.setindex!(r::YZReducedField, v, i, j, k) = setindex!(r.data, v, i, 1, 1)
@propagate_inbounds Base.setindex!(r::XZReducedField, v, i, j, k) = setindex!(r.data, v, 1, j, 1)
@propagate_inbounds Base.setindex!(r::XYReducedField, v, i, j, k) = setindex!(r.data, v, 1, 1, k)

@propagate_inbounds Base.getindex(r::XYZReducedField, i, j, k) = getindex(r.data, 1, 1, 1)
@propagate_inbounds Base.setindex!(r::XYZReducedField, v, i, j, k) = setindex!(r.data, v, 1, 1, 1)

# Boundary conditions reduced in one direction --- drop boundary-normal index
@inline BoundaryConditions.getbc(condition::XReducedField, j::Integer, k::Integer, grid::AbstractGrid, args...) = @inbounds condition[1, j, k]
@inline BoundaryConditions.getbc(condition::YReducedField, i::Integer, k::Integer, grid::AbstractGrid, args...) = @inbounds condition[i, 1, k]
@inline BoundaryConditions.getbc(condition::ZReducedField, i::Integer, j::Integer, grid::AbstractGrid, args...) = @inbounds condition[i, j, 1]

# Boundary conditions reduced in two directions --- the surviving index sits in the same slot on both admissible boundaries
@inline BoundaryConditions.getbc(condition::XYReducedField, ::Integer, k::Integer, grid::AbstractGrid, args...) = @inbounds condition[1, 1, k]
@inline BoundaryConditions.getbc(condition::YZReducedField, i::Integer, ::Integer, grid::AbstractGrid, args...) = @inbounds condition[i, 1, 1]

# A field reduced in x and z has its y index first on x boundaries and second on z boundaries.
# Regularized boundary conditions wrap it in an `XZReducedCondition` that knows its boundary;
# otherwise we guess the boundary from the grid, as for a `FieldTimeSeries` reduced in x and z.
@inline function BoundaryConditions.getbc(condition::XZReducedField, i₁::Integer, i₂::Integer, grid::AbstractGrid, args...)
    Nz = size(grid, 3)
    j = ifelse(Nz == 1, i₁, i₂)
    return @inbounds condition[1, j, 1]
end

@inline BoundaryConditions.xz_reduced_getbc(condition::XZReducedField, j, grid, args...) = @inbounds condition[1, j, 1]

# 0D boundary conditions --- easy case
@inline BoundaryConditions.getbc(condition::XYZReducedField, ::Integer, ::Integer, ::AbstractGrid, args...) = @inbounds condition[1, 1, 1]

#####
##### Fields windowed to a single plane act as boundary conditions on the parallel boundary
#####

# A field windowed with `indices` stores its data offset to the window (for example the k-axis of
# `Field(op, indices=(:, :, Nz))` is `Nz:Nz`), so the boundary-normal index of a boundary condition
# is the window's own slot rather than 1 (which is what reduced fields and plain 2D arrays use).
# The locations are restricted to `Face`/`Center` so these do not overlap with the reduced fields above.
const FaceOrCenter = Union{Face, Center}
const PlaneFieldAlong{I} = Union{Field{<:FaceOrCenter, <:FaceOrCenter, <:FaceOrCenter, <:Any, <:Any, I},
                                 KernelField{<:FaceOrCenter, <:FaceOrCenter, <:FaceOrCenter, I}}
const XPlaneField = PlaneFieldAlong{<:Tuple{<:AbstractRange, Colon, Colon}}
const YPlaneField = PlaneFieldAlong{<:Tuple{Colon, <:AbstractRange, Colon}}
const ZPlaneField = PlaneFieldAlong{<:Tuple{Colon, Colon, <:AbstractRange}}

const PlaneField = Union{XPlaneField, YPlaneField, ZPlaneField}

@inline BoundaryConditions.getbc(condition::XPlaneField, j::Integer, k::Integer, grid::AbstractGrid, args...) = @inbounds condition[first(condition.indices[1]), j, k]
@inline BoundaryConditions.getbc(condition::YPlaneField, i::Integer, k::Integer, grid::AbstractGrid, args...) = @inbounds condition[i, first(condition.indices[2]), k]
@inline BoundaryConditions.getbc(condition::ZPlaneField, i::Integer, j::Integer, grid::AbstractGrid, args...) = @inbounds condition[i, j, first(condition.indices[3])]

function Adapt.adapt_structure(to, bc::BoundaryCondition{<:AbstractBoundaryConditionClassification, <:PlaneField})
    plane_field = bc.condition
    LX, LY, LZ = location(plane_field)
    condition = KernelField{LX, LY, LZ}(adapt(to, plane_field.data), plane_field.indices)
    return BoundaryCondition(adapt(to, bc.classification), condition)
end

# A `Field` used as a boundary condition on dimension `dim` is indexed directly with the tangential
# indices of the boundary (`getbc(condition, j, k, grid)` for the west and east boundaries, and so on),
# so it must span the whole boundary: it may not be windowed along the tangential dimensions. Along
# the boundary-normal dimension `dim` it may be reduced, windowed to a single plane (the `getbc`
# methods above read it there), or neither, in which case it is windowed to its plane on (`Face`) or
# adjacent to (`Center`) the boundary.
function BoundaryConditions.regularize_boundary_condition(condition::Field, grid, loc, dim, side, args...)
    indices = condition.indices
    tangential_dims = filter(!=(dim), (1, 2, 3))

    all(indices[d] isa Colon for d in tangential_dims) ||
        throw(ArgumentError("A Field used as a boundary condition on dimension $dim must span the whole boundary, " *
                            "so it may not be windowed along dimensions $tangential_dims, but has indices $indices."))

    location(condition)[dim] === Nothing || indices[dim] isa Colon || length(indices[dim]) == 1 ||
        throw(ArgumentError("A Field used as a boundary condition on dimension $dim must be reduced along dimension $dim, " *
                            "or windowed along it to a single plane if at all, but has location $(location(condition)) " *
                            "and indices $indices."))

    windowed = window_to_boundary(condition, dim, side)

    return xz_reduced_boundary_condition(windowed, Val(dim))
end

xz_reduced_boundary_condition(condition, dim) = condition
xz_reduced_boundary_condition(condition::XZReducedField, dim) = BoundaryConditions.xz_reduced_condition(condition, dim)

xz_reduced_boundary_condition(condition::XYZReducedField, dim) = condition

boundary_plane(::Type{LeftBoundary},  condition, dim) = 1
boundary_plane(::Type{RightBoundary}, condition, dim) = size(condition, dim)

function window_to_boundary(condition, dim, side)
    windowed = !(condition.indices[dim] isa Colon)
    reduced = location(condition)[dim] === Nothing
    (windowed || reduced) && return condition
    window = ntuple(d -> d == dim ? boundary_plane(side, condition, dim) : Colon(), 3)
    return view(condition, window...)
end

# Preserve location when adapting fields reduced on one or more dimensions
function Adapt.adapt_structure(to, reduced_field::ReducedField)
    LX, LY, LZ = location(reduced_field)
    return KernelField{LX, LY, LZ}(adapt(to, reduced_field.data))
end

#####
##### Field reductions
#####

const XReducedAbstractField = AbstractField{Nothing}
const YReducedAbstractField = AbstractField{<:Any, Nothing}
const ZReducedAbstractField = AbstractField{<:Any, <:Any, Nothing}

const YZReducedAbstractField = AbstractField{<:Any, Nothing, Nothing}
const XZReducedAbstractField = AbstractField{Nothing, <:Any, Nothing}
const XYReducedAbstractField = AbstractField{Nothing, Nothing, <:Any}

const XYZReducedAbstractField = AbstractField{Nothing, Nothing, Nothing}

const ReducedAbstractField = Union{XReducedAbstractField,
                                   YReducedAbstractField,
                                   ZReducedAbstractField,
                                   YZReducedAbstractField,
                                   XZReducedAbstractField,
                                   XYReducedAbstractField,
                                   XYZReducedAbstractField}

"""
$(SIGNATURES)

Store the dot product of `a` and `b` in the one-element array `r`, which lives on the same
architecture as `a` and `b`, and return `r`. Unlike `LinearAlgebra.dot`, `dot!` does not copy
the result to the host, so on a GPU it does not make the host wait for the device.
"""
dot!(r, a::AbstractField, b::AbstractField; condition = nothing) = local_dot!(r, a, b; condition)

# The dot product over the cells of `a` and `b` that live on this rank; distributed fields
# extend `dot!` to reduce it across ranks
function local_dot!(r, a::AbstractField, b::AbstractField; condition = nothing)
    fill!(r, 0)
    Base.mapreducedim!(identity, +, r, reduction_operand(dot_operand(a, b, condition)))
    return r
end

# The lazy operand whose sum is the dot product of `a` and `b` under `condition`: the product of
# `a` and `b`, each conditioned as by `condition_operand`. `AbstractOperations` extends it to
# condition the product once for fields at the same location.
dot_operand(a, b, condition) = condition_operand(a, condition, 0) * condition_operand(b, condition, 0)

function LinearAlgebra.dot(a::AbstractField, b::AbstractField; condition = nothing)
    r = dot!(zeros(a.grid, 1), a, b; condition)
    return @allowscalar r[1]
end

function LinearAlgebra.norm(a::AbstractField; condition = nothing)
    r = zeros(a.grid, 1)
    Base.mapreducedim!(x -> x * x, +, r, reduction_operand(condition_operand(a, condition, zero(eltype(a)))))
    return @allowscalar sqrt(r[1])
end

# TODO: in-place allocations with function mappings need to be fixed in Julia Base...
const SumReduction     = typeof(Base.sum!)
const MeanReduction    = typeof(Statistics.mean!)
const ProdReduction    = typeof(Base.prod!)
const MaximumReduction = typeof(Base.maximum!)
const MinimumReduction = typeof(Base.minimum!)
const AllReduction     = typeof(Base.all!)
const AnyReduction     = typeof(Base.any!)

# Neutral element the in-place reduction starts from (it runs with `init=false`)
reduction_init(::SumReduction,  T) = zero(T)
reduction_init(::ProdReduction, T) = one(T)
reduction_init(::AllReduction,  T) = true
reduction_init(::AnyReduction,  T) = false

initialize_reduced_field!(reduction, f, r::ReducedAbstractField, c) = fill!(interior(r), reduction_init(reduction, eltype(r)))

# `maximum` and `minimum` start from `f` of the operand's first slice along the reduced dimensions
function initialize_reduced_field!(::Union{MaximumReduction, MinimumReduction}, f::F, r::ReducedAbstractField, c) where F
    R, A = interior(r), interior(c)
    return map!(f, R, view(A, first_slice(axes(R), axes(A))...))
end

# Axes of the first slice of `A` along the dimensions reduced in `R`, keeping the axis types
@inline first_slice(::Tuple{}, ::Tuple{}) = ()
@inline first_slice(R::Tuple, A::Tuple) = (length(R[1]) == 1 ? first_index(A[1]) : A[1], first_slice(Base.tail(R), Base.tail(A))...)

first_index(::Base.OneTo) = Base.OneTo(1)
first_index(ax::AbstractUnitRange) = first(ax):first(ax)

filltype(f, c) = eltype(c)
filltype(::Union{AllReduction, AnyReduction}, grid) = Bool

const PossibleLocs = Union{<:Nothing, <:Face, <:Center}

function reduced_location(loc::Tuple; dims)
    if dims isa Colon
        return (Nothing, Nothing, Nothing)
    else
        return Tuple(i ∈ dims ? Nothing : loc[i] for i in 1:3)
    end
end

function reduced_location(loc::Tuple{<:PossibleLocs, <:PossibleLocs, <:PossibleLocs}; dims)
    if dims isa Colon
        return (nothing, nothing, nothing)
    else
        return Tuple(i ∈ dims ? nothing : loc[i] for i in 1:3)
    end
end

function reduced_dimension(loc)
    dims = ()
    for i in 1:3
        loc[i] == Nothing ? dims = (dims..., i) : dims
    end
    return dims
end

get_neutral_mask(::AllReduction) = true
get_neutral_mask(::AnyReduction) = false
get_neutral_mask(::Union{SumReduction, MeanReduction}) = 0
get_neutral_mask(::ProdReduction)    = 1

get_neutral_mask(::MinimumReduction) = +Inf
get_neutral_mask(::MaximumReduction) = -Inf

"""
$(TYPEDSIGNATURES)

Wrap `f(op)` in `ConditionedOperand` with `condition` and `mask`. `f` defaults to `identity`.

If `f isa identity` and `isnothing(condition)` then `op` is returned without wrapping.

Otherwise return `ConditionedOperand`, even when `isnothing(condition)` but `!(f isa identity)`.
"""
@inline condition_operand(op::AbstractField, condition, mask) = condition_operand(nothing, op, condition, mask)

# Do NOT condition if condition=nothing or for identity functions
# All non-trivial conditioning is found in AbstractOperations/conditional_operations.jl
const Identity = typeof(Base.identity)
@inline condition_operand(::Identity, operand, ::Nothing, mask) = operand
@inline condition_operand(::Nothing,  operand, ::Nothing, mask) = operand

# Reductions get a field's interior: a 1-based array of the field's own size, which generic
# reduction code (e.g. GPUArrays') can view, reshape and adapt, unlike the field itself
@inline reduction_operand(c::Field) = interior(c)
@inline reduction_operand(c) = c

# Operations drop the indices of their fields when adapted for a kernel, which changes their
# size, so a windowed operation is reduced through a view of its window, which keeps it
@inline reduction_operand(c::AbstractField) = windowed_reduction_operand(c, indices(c))
@inline windowed_reduction_operand(c, ::Tuple{Colon, Colon, Colon}) = c
@inline windowed_reduction_operand(c, ::Tuple) = view(c, axes(c)...)
@inline windowed_reduction_operand(c, indices) = c

# The mask stands in for the values of `f` where a condition doesn't hold, so it takes their type
@inline function mapped_eltype(f, a)
    T = Base.promote_op(f, eltype(a))
    return isconcretetype(T) ? T : eltype(a)
end

# The neutral masks of `maximum` and `minimum` are infinite, which integers and `Bool`s represent
# by their extreme values
@inline convert_mask(::Type{T}, mask) where T = convert(T, mask)
@inline convert_mask(::Type{T}, mask::AbstractFloat) where T <: Integer =
    isinf(mask) ? (mask > 0 ? typemax(T) : typemin(T)) : convert(T, mask)

@inline conditional_length(c::AbstractField) = length(c)
@inline conditional_length(c::AbstractField, ::Colon) = conditional_length(c)
@inline conditional_length(c::AbstractField, dims::Int) = size(c, dims)
@inline conditional_length(c::AbstractField, dims::Tuple) = prod(size(c, d) for d in dims)

# Allocating and in-place reductions
for reduction in (:sum, :maximum, :minimum, :all, :any, :prod)

    reduction! = Symbol(reduction, '!')

    @eval begin

        # In-place
        function Base.$(reduction!)(f::Function,
                                    r::ReducedAbstractField,
                                    a::AbstractField;
                                    condition = nothing,
                                    mask = get_neutral_mask(Base.$(reduction!)),
                                    kwargs...)
            mask = convert_mask(mapped_eltype(f, a), mask)
            operand = condition_operand(f, a, condition, mask)

            return Base.$(reduction!)(identity,
                                      interior(r),
                                      reduction_operand(operand);
                                      kwargs...)
        end

        function Base.$(reduction!)(r::ReducedAbstractField,
                                    a::AbstractField;
                                    condition = nothing,
                                    mask = get_neutral_mask(Base.$(reduction!)),
                                    kwargs...)


            mask = convert_mask(eltype(a), mask)
            return Base.$(reduction!)(identity,
                                      interior(r),
                                      reduction_operand(condition_operand(a, condition, mask));
                                      kwargs...)
        end

        # Allocating
        function Base.$(reduction)(f::Function,
                                   c::AbstractField;
                                   condition = nothing,
                                   mask = get_neutral_mask(Base.$(reduction!)),
                                   dims = :)

            mask = convert_mask(mapped_eltype(f, c), mask)
            conditioned_c = condition_operand(f, c, condition, mask)
            T = filltype(Base.$(reduction!), c)
            loc = reduced_location(instantiated_location(c); dims)
            r = Field(loc, c.grid, T; indices=indices(c))
            initialize_reduced_field!(Base.$(reduction!), identity, r, conditioned_c)
            Base.$(reduction!)(identity, interior(r), reduction_operand(conditioned_c), init=false)

            if dims isa Colon
                # Cartesian indexing: with Reactant on Julia 1.13, linear indexing
                # into a view returns a one-element array rather than a number
                return @allowscalar interior(r)[1, 1, 1]
            else
                return r
            end
        end

        Base.$(reduction)(c::AbstractField; kwargs...) = Base.$(reduction)(identity, c; kwargs...)
    end
end

# Improve me! We can should both the extrema in one single reduction instead of two
Base.extrema(c::AbstractField; kwargs...) = (minimum(c; kwargs...), maximum(c; kwargs...))
Base.extrema(f, c::AbstractField; kwargs...) = (minimum(f, c; kwargs...), maximum(f, c; kwargs...))

# Index reductions: locate extrema over `interior(c)`, returning indices in the field's own
# axes so that `c[argmax(c)] == maximum(c)` — which for default fields coincide with positional
# interior (and `nodes`) indices. The generic fallbacks scalar-index on the GPU and are blind
# to immersed boundaries.
# The search is fused: a lazy broadcast of (value, linear index) pairs is folded in place
# on the CPU, or consumed by `mapreducedim!` on the GPU — which GPUArrays dispatches on
# the one-element destination — so neither the operand nor the pairs are materialized.
function locate_extremum(better, f, c::AbstractField, condition, mask)
    mask = convert_mask(mapped_eltype(f, c), mask)
    operand = condition_operand(f, c, condition, mask)

    # Ties resolve to the smaller linear index, matching Base
    tiebreak((x, i), (y, j)) = better(x, y) ? (y, j) :
                               isequal(x, y) ? (x, min(i, j)) : (x, i)

    # Everything is 1-based from here: a windowed interior is a 1-based view and a
    # `ConditionalOperation` has 1-based axes, so no offset axes enter the search
    values = search_values(c, operand)

    value, i = fold_pairs(architecture(c), tiebreak, values, (mask, 1))
    positional = CartesianIndices(size(values))[i]

    # Shift into the field's own axes so that `c[argmax(c)] == maximum(c)` holds for
    # windowed fields too; for default fields the shift vanishes
    return value, CartesianIndex(Tuple(positional) .+ first.(axes(c)) .- 1)
end

# Dispatch detects when `condition_operand` passed `c` through; `operand === c` can be false for windowed fields
@inline search_values(c::C, operand::C) where C = interior(c)
@inline search_values(c, operand) = operand

function fold_pairs(::Architectures.CPU, tiebreak, values, init)
    result = init
    linear = 0
    @inbounds for I in CartesianIndices(size(values))
        linear += 1
        result = tiebreak(result, (values[I], linear))
    end
    return result
end

function fold_pairs(arch, tiebreak, values, init)
    pairs = Broadcast.instantiate(Broadcast.broadcasted(tuple, values, LinearIndices(size(values))))
    result = on_architecture(arch, fill(init, 1, 1, 1))
    Base.mapreducedim!(identity, tiebreak, result, pairs)
    return first(Array(result))
end

Base.findmax(f, c::AbstractField; condition = nothing, mask = -Inf) = locate_extremum(Base.isless,    f, c, condition, mask)
Base.findmin(f, c::AbstractField; condition = nothing, mask = Inf)  = locate_extremum(Base.isgreater, f, c, condition, mask)
Base.findmax(c::AbstractField; kwargs...) = findmax(identity, c; kwargs...)
Base.findmin(c::AbstractField; kwargs...) = findmin(identity, c; kwargs...)
Base.argmax(c::AbstractField; kwargs...) = last(findmax(c; kwargs...))
Base.argmin(c::AbstractField; kwargs...) = last(findmin(c; kwargs...))

function Statistics._mean(f, c::AbstractField, ::Colon; condition = nothing, mask = 0)
    mask = convert_mask(mapped_eltype(f, c), mask)
    operator = condition_operand(f, c, condition, mask)
    return sum(operator) / conditional_length(operator)
end

function Statistics._mean(f, c::AbstractField, dims; condition = nothing, mask = 0)
    mask = convert_mask(mapped_eltype(f, c), mask)
    operand = condition_operand(f, c, condition, mask)
    r = sum(operand; dims)
    L = conditional_length(operand, dims)
    if L isa Field
        parent(r) ./= parent(L)
    else
        parent(r) ./= L
    end
    return r
end

Statistics.mean(f::Function, c::AbstractField; condition = nothing, dims=:) = Statistics._mean(f, c, dims; condition)
Statistics.mean(c::AbstractField; condition = nothing, dims=:) = Statistics._mean(identity, c, dims; condition)

function Statistics.mean!(f::Function, r::ReducedAbstractField, a::AbstractField; condition = nothing, mask = 0)
    mask = convert_mask(mapped_eltype(f, a), mask)
    sum!(f, r, a; condition, mask, init=true)
    dims = reduced_dimension(location(r))
    L = conditional_length(condition_operand(f, a, condition, mask), dims)
    if L isa Field
        parent(r) ./= parent(L)
    else
        parent(r) ./= L
    end
    return r
end

Statistics.mean!(r::ReducedAbstractField, a::AbstractArray; kwargs...) = Statistics.mean!(identity, r, a; kwargs...)

#####
##### fill_halo_regions!
#####

function BoundaryConditions.fill_halo_regions!(field::Field, positional_args...; kwargs...)

    arch = architecture(field.grid)
    args = (field.data,
            field.boundary_conditions,
            field.indices,
            instantiated_location(field),
            field.grid,
            halo_fill_args(field.boundary_conditions, positional_args)...)

    # Manually convert args... to be
    # passed to the fill_halo_regions! function.
    GC.@preserve args begin
        converted_args = convert_to_device(arch, args)
        fill_halo_regions!(converted_args...; kwargs...)
    end

    return nothing
end

#####
##### nodes
#####

Grids.xnodes(f::Field; kwargs...) = xnodes(f.grid, instantiated_location(f)...; indices=indices(f)[1], kwargs...)
Grids.ynodes(f::Field; kwargs...) = ynodes(f.grid, instantiated_location(f)...; indices=indices(f)[2], kwargs...)
Grids.znodes(f::Field; kwargs...) = znodes(f.grid, instantiated_location(f)...; indices=indices(f)[3], kwargs...)
Grids.rnodes(f::Field; kwargs...) = rnodes(f.grid, instantiated_location(f)...; indices=indices(f)[3], kwargs...)
Grids.nodes(f::Field; kwargs...) = nodes(f.grid, instantiated_location(f)...; indices=indices(f), kwargs...)

#####
##### Checkpointing
#####

# Save a host copy of the underlying data (halos included) so that on restore we can
# `copyto!` straight into the existing device array. Serializing the device array directly
# makes JLD2 reconstruct a *new* device array on read, doubling GPU memory at pickup and
# OOMing for large fields. `parent` keeps the same indexing as `restored`'s parent below.
function Oceananigans.prognostic_state(field::Field)
    return (; data = on_architecture(CPU(), parent(field)),
              boundary_conditions = prognostic_state(field.boundary_conditions))
end

function Oceananigans.restore_prognostic_state!(restored::Field, from)
    # `from.data` is a host-side copy of the parent data; restore region-by-region when needed.
    @apply_regionally copyto!(parent(restored), from.data)
    haskey(from, :boundary_conditions) && restore_prognostic_state!(restored.boundary_conditions, from.boundary_conditions)
    return restored
end

Oceananigans.restore_prognostic_state!(::Field, ::Nothing) = nothing
