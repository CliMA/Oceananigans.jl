using Oceananigans.Grids: cpu_face_constructor_x, cpu_face_constructor_y, cpu_face_constructor_z, default_indices

const EqualYPartition = YPartition{<:Number}

Base.length(p::YPartition)       = length(p.div)
Base.length(p::EqualYPartition)  = p.div

Base.summary(p::EqualYPartition) = "Equal partitioning in Y with ($(p.div) regions)"
Base.summary(p::YPartition)      = "YPartition with [$(["$(p.div[i]) " for i in 1:length(p)]...)]"

function partition_size(p::EqualYPartition, grid)
    Nx, Ny, Nz = size(grid)
    @assert mod(Ny, p.div) == 0
    return Tuple((Nx, Ny ÷ p.div, Nz) for i in 1:length(p))
end

function partition_size(p::YPartition, grid)
    Nx, Ny, Nz = size(grid)
    @assert sum(p.div) == Ny
    return Tuple((Nx, p.div[i], Nz) for i in 1:length(p))
end

function partition_extent(p::YPartition, grid)
    x = cpu_face_constructor_x(grid)
    y = cpu_face_constructor_y(grid)
    z = cpu_face_constructor_z(grid)

    divided_y = divide_direction(y, p)
    return Tuple((x, y = yi, z = z) for yi in divided_y)
end

function partition_topology(p::YPartition, grid)
    TX, TY, TZ = topology(grid)

    return Tuple((TX, insert_connected_topology(TY, length(p), i), TZ) for i in 1:length(p))
end

divide_direction(x::Tuple, p::EqualYPartition) =
    Tuple((x[1] + (i-1)*(x[2] - x[1])/length(p), x[1] + i*(x[2] - x[1])/length(p)) for i in 1:length(p))

function divide_direction(x::AbstractArray, p::EqualYPartition)
    nelem = (length(x)-1)÷length(p)
    return Tuple(x[1+(i-1)*nelem:1+i*nelem] for i in 1:length(p))
end

partition(a::Field, p::EqualYPartition, args...) = partition(a.data, p, args...)

function partition(a::AbstractArray, ::EqualYPartition, local_size, region, arch)
    idxs = default_indices(length(size(a)))
    offsets = (OffsetArrays.offsets(a)[1], Tuple(0 for i in 1:length(idxs)-1)...)
    return on_architecture(arch, StaticStridesOffsetArray(a[local_size[1]*(region-1)+1+offsets[1]:local_size[1]*region-offsets[1], idxs[2:end]...], offsets...))
end

function partition(a::AbstractOffsetArray, ::EqualYPartition, local_size, region, arch)
    idxs    = default_indices(length(size(a)))
    offsets = (0, OffsetArrays.offsets(a)[2], Tuple(0 for i in 1:length(idxs)-2)...)
    return on_architecture(arch, StaticStridesOffsetArray(a[idxs[1], local_size[2]*(region-1)+1+offsets[2]:local_size[2]*region-offsets[2], idxs[3:end]...], offsets...))
end

####
#### Global reconstruction utils
####

function reconstruct_size(mrg, p::YPartition)
    Nx = mrg.region_grids[1].Nx
    Ny = sum([grid.Ny for grid in mrg.region_grids.regional_objects])
    Nz = mrg.region_grids[1].Nz
    return (Nx, Ny, Nz)
end

function reconstruct_extent(mrg, p::YPartition)
    x = cpu_face_constructor_x(mrg.region_grids.regional_objects[1])
    z = cpu_face_constructor_z(mrg.region_grids.regional_objects[1])

    if cpu_face_constructor_y(mrg.region_grids.regional_objects[1]) isa Tuple
        y = (cpu_face_constructor_y(mrg.region_grids.regional_objects[1])[1],
             cpu_face_constructor_y(mrg.region_grids.regional_objects[length(p)])[end])
    else
        y = [cpu_face_constructor_y(mrg.region_grids.regional_objects[1])...]
        for (idx, grid) in enumerate(mrg.region_grids.regional_objects[2:end])
            y = [y..., cpu_face_constructor_y(grid)[2:end]...]
        end
    end
    return (; x, y, z)
end

function compact_data!(global_field, global_grid, data::MultiRegionObject, p::EqualYPartition)
    Ny = size(global_grid)[2]
    n = Ny / length(p)

    for r = 1:length(p)
        init = Int(n * (r - 1) + 1)
        fin  = Int(n * r)
        interior(global_field)[:, init:fin, :] .= data[r][:, 1:fin-init+1, :]
    end

    fill_halo_regions!(global_field)

    return nothing
end
