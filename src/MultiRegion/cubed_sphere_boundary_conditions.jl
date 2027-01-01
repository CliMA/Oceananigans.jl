using Oceananigans.BoundaryConditions
using Oceananigans.BoundaryConditions: fill_halo_size, fill_halo_offset, fill_halo_event!, get_boundary_kernels
using Oceananigans.Fields: reduced_dimensions
using Oceananigans.MultiRegion: number_of_regions
using Oceananigans.Utils: launch!

function BoundaryConditions.fill_halo_regions!(field::CubedSphereField{<:Center, <:Center}, args...; kwargs...)
    grid = field.grid

    multiregion_field = Reference(field.data.regional_objects)
    regions = Iterate(1:6)

    @apply_regionally fill_cubed_sphere_field_horizontal_halo_event!(grid, field, multiregion_field, regions,
        grid.connectivity.connections, WestAndEast(),
        _fill_cubed_sphere_center_center_field_east_west_halo_regions!)
    @apply_regionally fill_cubed_sphere_field_horizontal_halo_event!(grid, field, multiregion_field, regions,
        grid.connectivity.connections, SouthAndNorth(),
        _fill_cubed_sphere_center_center_field_north_south_halo_regions!)
    apply_regionally!(fill_cubed_sphere_field_vertical_halo_event!, grid, field, args...; kwargs...)

    return nothing
end

@inline function fill_cubed_sphere_field_horizontal_halo_event!(grid, field, multiregion_field, region, connections,
                                                                side, _fill_halo_kernel!, extra_args...)
    sz = fill_halo_size(field.data, side, field.indices, TwoSided{Connected, Connected}, instantiated_location(field), grid)
    of = fill_halo_offset(sz, side, field.indices)
    kernel_parameters = KernelParameters(sz, of)
    reduced_dims = reduced_dimensions(field)

    return launch!(grid.architecture, grid, kernel_parameters, _fill_halo_kernel!, field, multiregion_field, region,
                   connections, grid.Nx, grid.Hx, extra_args...; reduced_dimensions = reduced_dims)
end

@kernel function _fill_cubed_sphere_center_center_field_east_west_halo_regions!(field, multiregion_field, region,
                                                                                connections, Nc, Hc)
    j, k = @index(Global, NTuple)

    region_W = connections.west.from_rank
    region_E = connections.east.from_rank

    for i in 1:Hc
        if isodd(region)
            @inbounds begin
                field[Nc+i, j, k] = multiregion_field[region_E][i, j, k]
                field[i-Hc, j, k] = multiregion_field[region_W][Nc+1-j, Nc+i-Hc, k]
            end
        elseif iseven(region)
            @inbounds begin
                field[Nc+i, j, k] = multiregion_field[region_E][Nc+1-j, i, k]
                field[i-Hc, j, k] = multiregion_field[region_W][Nc+i-Hc, j, k]
            end
        end
    end
end

@kernel function _fill_cubed_sphere_center_center_field_north_south_halo_regions!(field, multiregion_field, region,
                                                                                  connections, Nc, Hc)
    i, k = @index(Global, NTuple)
    region_N = connections.north.from_rank
    region_S = connections.south.from_rank

    for j in 1:Hc
        if isodd(region)
            @inbounds begin
                field[i, Nc+j, k] = multiregion_field[region_N][j, Nc+1-i, k]
                field[i, j-Hc, k] = multiregion_field[region_S][i, Nc+j-Hc, k]
            end
        elseif iseven(region)
            @inbounds begin
                field[i, Nc+j, k] = multiregion_field[region_N][i, j, k]
                field[i, j-Hc, k] = multiregion_field[region_S][Nc+j-Hc, Nc+1-i, k]
            end
        end
    end
end

@inline function fill_cubed_sphere_field_vertical_halo_event!(grid, field, args...; kwargs...)
    loc = instantiated_location(field)
    kernels!, bcs = get_boundary_kernels(field.boundary_conditions, field.data, grid, loc, field.indices)
    kernel! = kernels!.bottom_and_top
    bc = bcs.bottom_and_top

    fill_halo_event!(field.data, kernel!, bc, loc, grid, args...; kwargs...)
end

function BoundaryConditions.fill_halo_regions!(field::CubedSphereField{<:Face, <:Face}, args...; signed = false, kwargs...)
    grid = field.grid
    rotation_sign = signed ? -1 : 1

    multiregion_field = Reference(field.data.regional_objects)
    regions = Iterate(1:6)

    @apply_regionally fill_cubed_sphere_field_horizontal_halo_event!(grid, field, multiregion_field, regions,
        grid.connectivity.connections, WestAndEast(),
        _fill_cubed_sphere_face_face_field_east_west_halo_regions!, rotation_sign)
    @apply_regionally fill_cubed_sphere_field_horizontal_halo_event!(grid, field, multiregion_field, regions,
        grid.connectivity.connections, SouthAndNorth(),
        _fill_cubed_sphere_face_face_field_north_south_halo_regions!, rotation_sign)
    apply_regionally!(fill_cubed_sphere_field_vertical_halo_event!, grid, field, args...; kwargs...)

    return nothing
end

@kernel function _fill_cubed_sphere_face_face_field_east_west_halo_regions!(field, multiregion_field, region,
                                                                            connections, Nc, Hc, rotation_sign)
    j, k = @index(Global, NTuple)

    region_W = connections.west.from_rank
    region_E = connections.east.from_rank
    region_S = connections.south.from_rank
    region_N = connections.north.from_rank

    # Shear stress σ₁₂ changes sign under a quarter turn and keeps its sign under a half turn.
    for i in 1:Hc
        if isodd(region)
            @inbounds begin
                field[Nc+i, j, k]    = multiregion_field[region_E][i, j, k]
                field[Nc+i, Nc+1, k] = multiregion_field[region_N][i, 1, k]
                field[i-Hc, j+1, k]  = multiregion_field[region_W][Nc+1-j, Nc+i-Hc, k] * rotation_sign
                field[i-Hc, 1, k]    = multiregion_field[region_S][1, Nc+i-Hc, k] * rotation_sign
            end
        elseif iseven(region)
            @inbounds begin
                field[Nc+i, j+1, k] = multiregion_field[region_E][Nc+1-j, i, k] * rotation_sign
                (Hc > 1 && i > 1) && (field[Nc+i, 1, k] = multiregion_field[region_S][Nc+2-i, 1, k])
                field[i-Hc, j, k] = multiregion_field[region_W][Nc+i-Hc, j, k]
                field[i-Hc, Nc+1, k] = multiregion_field[region_N][1, Hc+2-i, k] * rotation_sign
            end
        end
    end
end

@kernel function _fill_cubed_sphere_face_face_field_north_south_halo_regions!(field, multiregion_field, region,
                                                                              connections, Nc, Hc, rotation_sign)
    i, k = @index(Global, NTuple)

    region_W = connections.west.from_rank
    region_E = connections.east.from_rank
    region_S = connections.south.from_rank
    region_N = connections.north.from_rank

    for j in 1:Hc
        if isodd(region)
            @inbounds begin
                field[i+1, Nc+j, k] = multiregion_field[region_N][j, Nc+1-i, k] * rotation_sign
                (Hc > 1 && j > 1) && (field[1, Nc+j, k] = multiregion_field[region_W][1, Nc+2-j, k])
                field[i, j-Hc, k] = multiregion_field[region_S][i, Nc+j-Hc, k]
                field[Nc+1, j-Hc, k] = multiregion_field[region_E][Hc+2-j, 1, k] * rotation_sign
            end
        elseif iseven(region)
            @inbounds begin
                field[i, Nc+j, k] = multiregion_field[region_N][i, j, k]
                field[Nc+1, Nc+j, k] = multiregion_field[region_E][1, j, k]
                field[i+1, j-Hc, k] = multiregion_field[region_S][Nc+j-Hc, Nc+1-i, k] * rotation_sign
                field[1, j-Hc, k] = multiregion_field[region_W][Nc+j-Hc, 1, k] * rotation_sign
            end
        end
    end
end

BoundaryConditions.fill_halo_regions!(fields::Tuple{CubedSphereField, CubedSphereField}, args...; signed=true, kwargs...) =
    fill_halo_regions!(fields..., args...; signed, kwargs...)

# A plain tuple of two fields is a pair that trades places across rotated panel edges, such as the components of a vector.
# The fields of a `NamedTuple` (tracers, closure fields) are such a pair only if they are staggered like one;
# otherwise they are scalars, and each is filled by itself, as in a `NamedTuple` of any other length.
const CubedSphereVector = Tuple{CubedSphereField{<:Face, <:Center}, CubedSphereField{<:Center, <:Face}}

fill_named_pair!(fields::CubedSphereVector, args...; kwargs...) = fill_halo_regions!(fields, args...; kwargs...)
fill_named_pair!(fields, args...; kwargs...) = foreach(field -> fill_halo_regions!(field, args...; kwargs...), fields)

BoundaryConditions.fill_halo_regions!(fields::NamedTuple{<:Any, <:Tuple{CubedSphereField, CubedSphereField}}, args::Vararg{Any, N}; kwargs...) where N =
    fill_named_pair!(values(fields), args...; kwargs...)

function BoundaryConditions.fill_halo_regions!(field_1::CubedSphereField{<:Center, <:Center},
                                               field_2::CubedSphereField{<:Center, <:Center}, args...; signed=true, kwargs...)
    grid = field_1.grid

    rotation_sign = signed ? -1 : 1

    multiregion_field_1 = Reference(field_1.data.regional_objects)
    multiregion_field_2 = Reference(field_2.data.regional_objects)
    regions = Iterate(1:6)

    @apply_regionally fill_cubed_sphere_field_pairs_horizontal_halo_event!(grid, field_1, multiregion_field_1, field_2,
        multiregion_field_2, regions, grid.connectivity.connections, rotation_sign, WestAndEast(),
        _fill_cubed_sphere_center_center_center_center_field_pairs_east_west_halo_regions!)
    @apply_regionally fill_cubed_sphere_field_pairs_horizontal_halo_event!(grid, field_1, multiregion_field_1, field_2,
        multiregion_field_2, regions, grid.connectivity.connections, rotation_sign, SouthAndNorth(),
        _fill_cubed_sphere_center_center_center_center_field_pairs_north_south_halo_regions!)
    apply_regionally!(fill_cubed_sphere_field_pair_vertical_halo_event!, grid, field_1, field_2, args...; kwargs...)

    return nothing
end

@inline function fill_cubed_sphere_field_pairs_horizontal_halo_event!(grid, field_1, multiregion_field_1, field_2,
                                                                      multiregion_field_2, region, connections, rotation_sign,
                                                                      side, _fill_halo_kernel!)

    sz = fill_halo_size(field_1.data, side, field_1.indices, TwoSided{Connected, Connected}, instantiated_location(field_1), grid)
    of = fill_halo_offset(sz, side, field_1.indices)
    kernel_parameters = KernelParameters(sz, of)
    reduced_dims = reduced_dimensions(field_1)

    return launch!(grid.architecture, grid, kernel_parameters, _fill_halo_kernel!, field_1, multiregion_field_1,
                   field_2, multiregion_field_2, region, connections, grid.Nx, grid.Hx, rotation_sign;
                   reduced_dimensions = reduced_dims)
end

@kernel function _fill_cubed_sphere_center_center_center_center_field_pairs_east_west_halo_regions!(
field_1, multiregion_field_1, field_2, multiregion_field_2, region, connections, Nc, Hc, rotation_sign)
    j, k = @index(Global, NTuple)

    region_W = connections.west.from_rank
    region_E = connections.east.from_rank

    for i in 1:Hc
        if isodd(region)
            @inbounds begin
                field_1[Nc+i, j, k] = multiregion_field_1[region_E][i, j, k]
                field_2[Nc+i, j, k] = multiregion_field_2[region_E][i, j, k]
                field_1[i-Hc, j, k] = multiregion_field_2[region_W][Nc+1-j, Nc+i-Hc, k]
                field_2[i-Hc, j, k] = multiregion_field_1[region_W][Nc+1-j, Nc+i-Hc, k] * rotation_sign
            end
        elseif iseven(region)
            @inbounds begin
                field_1[Nc+i, j, k] = multiregion_field_2[region_E][Nc+1-j, i, k]
                field_2[Nc+i, j, k] = multiregion_field_1[region_E][Nc+1-j, i, k] * rotation_sign
                field_1[i-Hc, j, k] = multiregion_field_1[region_W][Nc+i-Hc, j, k]
                field_2[i-Hc, j, k] = multiregion_field_2[region_W][Nc+i-Hc, j, k]
            end
        end
    end
end

@kernel function _fill_cubed_sphere_center_center_center_center_field_pairs_north_south_halo_regions!(
field_1, multiregion_field_1, field_2, multiregion_field_2, region, connections, Nc, Hc, rotation_sign)
    i, k = @index(Global, NTuple)
    region_N = connections.north.from_rank
    region_S = connections.south.from_rank

    for j in 1:Hc
        if isodd(region)
            @inbounds begin
                field_1[i, Nc+j, k] = multiregion_field_2[region_N][j, Nc+1-i, k] * rotation_sign
                field_2[i, Nc+j, k] = multiregion_field_1[region_N][j, Nc+1-i, k]
                field_1[i, j-Hc, k] = multiregion_field_1[region_S][i, Nc+j-Hc, k]
                field_2[i, j-Hc, k] = multiregion_field_2[region_S][i, Nc+j-Hc, k]
            end
        elseif iseven(region)
            @inbounds begin
                field_1[i, Nc+j, k] = multiregion_field_1[region_N][i, j, k]
                field_2[i, Nc+j, k] = multiregion_field_2[region_N][i, j, k]
                field_1[i, j-Hc, k] = multiregion_field_2[region_S][Nc+j-Hc, Nc+1-i, k] * rotation_sign
                field_2[i, j-Hc, k] = multiregion_field_1[region_S][Nc+j-Hc, Nc+1-i, k]
            end
        end
    end
end

@inline function fill_cubed_sphere_field_pair_vertical_halo_event!(grid, field_1, field_2, args...; kwargs...)
    fill_cubed_sphere_field_vertical_halo_event!(grid, field_1, args...; kwargs...)
    fill_cubed_sphere_field_vertical_halo_event!(grid, field_2, args...; kwargs...)
    return nothing
end

function BoundaryConditions.fill_halo_regions!(field_1::CubedSphereField{<:Face, <:Center},
                                               field_2::CubedSphereField{<:Center, <:Face}, args...; signed = true, kwargs...)
    grid = field_1.grid

    rotation_sign = signed ? -1 : 1

    multiregion_field_1 = Reference(field_1.data.regional_objects)
    multiregion_field_2 = Reference(field_2.data.regional_objects)
    regions = Iterate(1:6)

    @apply_regionally fill_cubed_sphere_field_pairs_horizontal_halo_event!(grid, field_1, multiregion_field_1, field_2,
        multiregion_field_2, regions, grid.connectivity.connections, rotation_sign, WestAndEast(),
        _fill_cubed_sphere_face_center_center_face_field_pairs_east_west_halo_regions!)
    @apply_regionally fill_cubed_sphere_field_pairs_horizontal_halo_event!(grid, field_1, multiregion_field_1, field_2,
        multiregion_field_2, regions, grid.connectivity.connections, rotation_sign, SouthAndNorth(),
        _fill_cubed_sphere_face_center_center_face_field_pairs_north_south_halo_regions!)

    # Extend both velocity halos near corners for the vorticity stencil at ζ[0, 1, k] and ζ[1, 0, k].
    if grid.Hx > 1
        @apply_regionally fill_cubed_sphere_field_pairs_corner_halo_event!(grid, field_1, field_2, rotation_sign,
            _fill_cubed_sphere_face_center_field_corner_halo_regions!)
        @apply_regionally fill_cubed_sphere_field_pairs_corner_halo_event!(grid, field_1, field_2, rotation_sign,
            _fill_cubed_sphere_center_face_field_corner_halo_regions!)
    end

    apply_regionally!(fill_cubed_sphere_field_pair_vertical_halo_event!, grid, field_1, field_2, args...; kwargs...)

    return nothing
end

@inline vertical_offset(::Tuple{<:Any, <:Any, <:Colon}) = 0
@inline vertical_offset(indices) = first(indices[3]) - 1

@inline function fill_cubed_sphere_field_pairs_corner_halo_event!(grid, field_1, field_2, rotation_sign, _fill_halo_kernel!)
    Nz = size(field_1, 3)
    of = vertical_offset(field_1.indices)
    kernel_parameters = KernelParameters(Nz, of)
    reduced_dims = reduced_dimensions(field_1)

    return launch!(grid.architecture, grid, kernel_parameters, _fill_halo_kernel!, field_1, field_2, grid.Nx, grid.Hx,
                   rotation_sign; reduced_dimensions = reduced_dims)
end

@kernel function _fill_cubed_sphere_face_center_center_face_field_pairs_east_west_halo_regions!(
field_1, multiregion_field_1, field_2, multiregion_field_2, region, connections, Nc, Hc, rotation_sign)
    j, k = @index(Global, NTuple)

    region_W = connections.west.from_rank
    region_E = connections.east.from_rank
    region_S = connections.south.from_rank
    region_N = connections.north.from_rank

    for i in 1:Hc
        if isodd(region)
            @inbounds begin
                field_1[Nc+i, j, k] = multiregion_field_1[region_E][i, j, k]
                field_1[i-Hc, j, k] = multiregion_field_2[region_W][Nc+1-j, Nc+i-Hc, k]
                field_2[Nc+i, j, k] = multiregion_field_2[region_E][i, j, k]
                field_2[Nc+i, Nc+1, k] = multiregion_field_2[region_N][i, 1, k]
                field_2[i-Hc, j+1, k] = multiregion_field_1[region_W][Nc+1-j, Nc+i-Hc, k] * rotation_sign
                field_2[i-Hc, 1, k] = multiregion_field_1[region_S][1, Nc+i-Hc, k] * rotation_sign
            end
        elseif iseven(region)
            @inbounds begin
                field_1[Nc+i, j, k] = multiregion_field_2[region_E][Nc+1-j, i, k]
                field_1[i-Hc, j, k] = multiregion_field_1[region_W][Nc+i-Hc, j, k]
                field_2[Nc+i, j+1, k] = multiregion_field_1[region_E][Nc+1-j, i, k] * rotation_sign
                field_2[Nc+i, 1, k] = multiregion_field_2[region_S][Nc+1-i, 1, k] * rotation_sign
                field_2[i-Hc, j, k] = multiregion_field_2[region_W][Nc+i-Hc, j, k]
                field_2[i-Hc, Nc+1, k] = multiregion_field_1[region_N][1, Hc+1-i, k]
            end
        end
    end
end

@kernel function _fill_cubed_sphere_face_center_center_face_field_pairs_north_south_halo_regions!(
field_1, multiregion_field_1, field_2, multiregion_field_2, region, connections, Nc, Hc, rotation_sign)
    i, k = @index(Global, NTuple)

    region_W = connections.west.from_rank
    region_E = connections.east.from_rank
    region_S = connections.south.from_rank
    region_N = connections.north.from_rank

    for j in 1:Hc
        if isodd(region)
            @inbounds begin
                field_1[i+1, Nc+j, k] = multiregion_field_2[region_N][j, Nc+1-i, k] * rotation_sign
                field_1[1, Nc+j, k] = multiregion_field_1[region_W][1, Nc+1-j, k] * rotation_sign
                field_1[i, j-Hc, k] = multiregion_field_1[region_S][i, Nc+j-Hc, k]
                field_1[Nc+1, j-Hc, k] = multiregion_field_2[region_E][Hc+1-j, 1, k]
                field_2[i, Nc+j, k] = multiregion_field_1[region_N][j, Nc+1-i, k]
                field_2[i, j-Hc, k] = multiregion_field_2[region_S][i, Nc+j-Hc, k]
            end
        elseif iseven(region)
            @inbounds begin
                field_1[i, Nc+j, k] = multiregion_field_1[region_N][i, j, k]
                field_1[Nc+1, Nc+j, k] = multiregion_field_1[region_E][1, j, k]
                field_1[i+1, j-Hc, k] = multiregion_field_2[region_S][Nc+j-Hc, Nc+1-i, k] * rotation_sign
                field_1[1, j-Hc, k] = multiregion_field_2[region_W][Nc+j-Hc, 1, k] * rotation_sign
                field_2[i, Nc+j, k] = multiregion_field_2[region_N][i, j, k]
                field_2[i, j-Hc, k] = multiregion_field_1[region_S][Nc+j-Hc, Nc+1-i, k]
            end
        end
    end
end

@kernel function _fill_cubed_sphere_face_center_field_corner_halo_regions!(field_1, field_2, Nc, Hc, rotation_sign)
    k = @index(Global, Linear)

    for i in 1:Hc
        @inbounds begin
            field_1[i-Hc, 0, k] = field_2[1, i-Hc, k]
            (i > 1) && (field_1[i-Hc, Nc+1, k] = field_2[1, Nc+Hc+2-i, k] * rotation_sign)
            (i > 1) && (field_1[Nc+i, 0, k] = field_2[Nc, 2-i, k] * rotation_sign)
            (i > 1) && (field_1[Nc+i, Nc+1, k] = field_2[Nc, Nc+i, k])
        end
    end
end

@kernel function _fill_cubed_sphere_center_face_field_corner_halo_regions!(field_1, field_2, Nc, Hc, rotation_sign)
    k = @index(Global, Linear)

    for j in 1:Hc
        @inbounds begin
            field_2[0, j-Hc, k] = field_1[j-Hc, 1, k]
            (j > 1) && (field_2[0, Nc+j, k] = field_1[2-j, Nc, k] * rotation_sign)
            (j > 1) && (field_2[Nc+1, j-Hc, k] = field_1[Nc+Hc+2-j, 1, k] * rotation_sign)
            (j > 1) && (field_2[Nc+1, Nc+j, k] = field_1[Nc+j, Nc, k])
        end
    end
end

function BoundaryConditions.fill_halo_regions!(field_1::CubedSphereField{<:Face, <:Face},
                                               field_2::CubedSphereField{<:Face, <:Face}, args...; signed = true, kwargs...)
    grid = field_1.grid

    rotation_sign = signed ? -1 : 1

    multiregion_field_1 = Reference(field_1.data.regional_objects)
    multiregion_field_2 = Reference(field_2.data.regional_objects)
    regions = Iterate(1:6)

    @apply_regionally fill_cubed_sphere_field_pairs_horizontal_halo_event!(grid, field_1, multiregion_field_1, field_2,
        multiregion_field_2, regions, grid.connectivity.connections, rotation_sign, WestAndEast(),
        _fill_cubed_sphere_face_face_face_face_field_pairs_east_west_halo_regions!)
    @apply_regionally fill_cubed_sphere_field_pairs_horizontal_halo_event!(grid, field_1, multiregion_field_1, field_2,
        multiregion_field_2, regions, grid.connectivity.connections, rotation_sign, SouthAndNorth(),
        _fill_cubed_sphere_face_face_face_face_field_pairs_north_south_halo_regions!)
    apply_regionally!(fill_cubed_sphere_field_pair_vertical_halo_event!, grid, field_1, field_2, args...; kwargs...)

    return nothing
end

@kernel function _fill_cubed_sphere_face_face_face_face_field_pairs_east_west_halo_regions!(
field_1, multiregion_field_1, field_2, multiregion_field_2, region, connections, Nc, Hc, rotation_sign)
    j, k = @index(Global, NTuple)

    region_W = connections.west.from_rank
    region_E = connections.east.from_rank
    region_S = connections.south.from_rank
    region_N = connections.north.from_rank

    for i in 1:Hc
        if isodd(region)
            @inbounds begin
                field_1[Nc+i, j, k]    = multiregion_field_1[region_E][i, j, k]
                field_2[Nc+i, j, k]    = multiregion_field_2[region_E][i, j, k]
                field_1[Nc+i, Nc+1, k] = multiregion_field_1[region_N][i, 1, k]
                field_2[Nc+i, Nc+1, k] = multiregion_field_2[region_N][i, 1, k]
                field_1[i-Hc, j+1, k] = multiregion_field_2[region_W][Nc+1-j, Nc+i-Hc, k]
                field_2[i-Hc, j+1, k] = multiregion_field_1[region_W][Nc+1-j, Nc+i-Hc, k] * rotation_sign
                field_1[i-Hc, 1, k]   = multiregion_field_2[region_S][1, Nc+i-Hc, k]
                field_2[i-Hc, 1, k]   = multiregion_field_1[region_S][1, Nc+i-Hc, k] * rotation_sign
            end
        elseif iseven(region)
            @inbounds begin
                field_1[Nc+i, j+1, k] = multiregion_field_2[region_E][Nc+1-j, i, k]
                field_2[Nc+i, j+1, k] = multiregion_field_1[region_E][Nc+1-j, i, k] * rotation_sign
                (Hc > 1 && i > 1) && (field_1[Nc+i, 1, k] = multiregion_field_1[region_S][Nc+2-i, 1, k] * rotation_sign)
                (Hc > 1 && i > 1) && (field_2[Nc+i, 1, k] = multiregion_field_2[region_S][Nc+2-i, 1, k] * rotation_sign)
                field_1[i-Hc, j, k] = multiregion_field_1[region_W][Nc+i-Hc, j, k]
                field_2[i-Hc, j, k] = multiregion_field_2[region_W][Nc+i-Hc, j, k]
                field_1[i-Hc, Nc+1, k] = multiregion_field_2[region_N][1, Hc+2-i, k] * rotation_sign
                field_2[i-Hc, Nc+1, k] = multiregion_field_1[region_N][1, Hc+2-i, k]
            end
        end
    end
end

@kernel function _fill_cubed_sphere_face_face_face_face_field_pairs_north_south_halo_regions!(
field_1, multiregion_field_1, field_2, multiregion_field_2, region, connections, Nc, Hc, rotation_sign)
    i, k = @index(Global, NTuple)

    region_W = connections.west.from_rank
    region_E = connections.east.from_rank
    region_S = connections.south.from_rank
    region_N = connections.north.from_rank

    for j in 1:Hc
        if isodd(region)
            @inbounds begin
                field_1[i+1, Nc+j, k] = multiregion_field_2[region_N][j, Nc+1-i, k] * rotation_sign
                field_2[i+1, Nc+j, k] = multiregion_field_1[region_N][j, Nc+1-i, k]
                (Hc > 1 && j > 1) && (field_1[1, Nc+j, k] = multiregion_field_1[region_W][1, Nc+2-j, k] * rotation_sign)
                (Hc > 1 && j > 1) && (field_2[1, Nc+j, k] = multiregion_field_2[region_W][1, Nc+2-j, k] * rotation_sign)
                field_1[i, j-Hc, k] = multiregion_field_1[region_S][i, Nc+j-Hc, k]
                field_2[i, j-Hc, k] = multiregion_field_2[region_S][i, Nc+j-Hc, k]
                field_1[Nc+1, j-Hc, k] = multiregion_field_2[region_E][Hc+2-j, 1, k]
                field_2[Nc+1, j-Hc, k] = multiregion_field_1[region_E][Hc+2-j, 1, k] * rotation_sign
            end
        elseif iseven(region)
            @inbounds begin
                field_1[i, Nc+j, k] = multiregion_field_1[region_N][i, j, k]
                field_2[i, Nc+j, k] = multiregion_field_2[region_N][i, j, k]
                field_1[Nc+1, Nc+j, k] = multiregion_field_1[region_E][1, j, k]
                field_2[Nc+1, Nc+j, k] = multiregion_field_2[region_E][1, j, k]
                field_1[i+1, j-Hc, k] = multiregion_field_2[region_S][Nc+j-Hc, Nc+1-i, k] * rotation_sign
                field_2[i+1, j-Hc, k] = multiregion_field_1[region_S][Nc+j-Hc, Nc+1-i, k]
                field_1[1, j-Hc, k] = multiregion_field_2[region_W][Nc+j-Hc, 1, k] * rotation_sign
                field_2[1, j-Hc, k] = multiregion_field_1[region_W][Nc+j-Hc, 1, k]
            end
        end
    end
end
