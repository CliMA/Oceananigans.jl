module YinYangHalos

#####
##### Yin-Yang halo fills on Reactant
#####
##### A tracing compiler cannot tell that one panel's donors are disjoint from the other's receivers, so writing
##### the receivers of one panel serializes the gathers of the other. Here both panels are interpolated into
##### scratch buffers before either is written, and halos are written as four rectangular strips, which lower
##### to slices instead of scatters. CPUs and GPUs write the receivers directly (see `src/MultiRegion`).
#####

using KernelAbstractions: KernelAbstractions as KA, @index, @kernel

using Oceananigans.Architectures: ReactantState, architecture, device
using Oceananigans: instantiated_location
using Oceananigans.Grids: halo_size
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.MultiRegion: MultiRegion, BufferedReceivers, FlatReceivers, HaloStrips, halo_strips,
                                immersed_peripheral_receiver, immersed_vector_receiver, interpolate_donor,
                                launch_yin_yang_interpolation!, maskable_receiver_index,
                                rotated_component
using Oceananigans.Utils: KernelParameters, getregion, launch!

using ..Architectures: ShardedDistributed

MultiRegion.receiver_buffering(::Union{ReactantState, ShardedDistributed}) = BufferedReceivers()

function MultiRegion.interpolate_receivers!(::BufferedReceivers, field, loc, table, levels, write_mode)
    grid = field.grid
    buffers = ntuple(2) do r
        donor = 3 - r
        data = getregion(field.data, r)
        ks = levels(data, field)
        panel = getregion(grid, r)
        buf = KA.allocate(device(architecture(panel)), eltype(data), (length(table), length(ks)))
        launch_yin_yang_interpolation!(panel, ks, table, _compute_yin_yang_scalar!,
                                       buf, first(ks), getregion(field.data, donor),
                                       getregion(grid, donor), loc, table)
        return buf
    end

    for r in 1:2
        data = getregion(field.data, r)
        panel = getregion(grid, r)
        write_yin_yang_receivers!(write_mode, panel, data, buffers[r], levels(data, field), nothing, loc, table)
    end
    return nothing
end


function write_yin_yang_receivers!(::HaloStrips, panel, data, buf, ks, mask_grid, loc, table)
    Nx, Ny, _ = size(panel)
    Hx, Hy, _ = halo_size(panel)
    k₀ = first(ks)
    n₀ = 0
    for (is, js) in halo_strips((Nx, Ny), (Hx, Hy))
        nx = length(is)
        ny = length(js)
        if nx > 0 && ny > 0
            launch!(architecture(panel), panel, KernelParameters(is, js, ks), _write_yin_yang_halo_strip!,
                    data, buf, n₀, first(is), first(js), nx, k₀)
            mask_yin_yang_halo_strip!(panel, data, is, js, ks, mask_grid, loc)
        end
        n₀ += nx * ny
    end
    return nothing
end

mask_yin_yang_halo_strip!(panel, data, is, js, ks, mask_grid, loc) = nothing

function mask_yin_yang_halo_strip!(panel, data, is, js, ks, mask_grid::ImmersedBoundaryGrid, loc)
    is′ = maskable_receiver_index(first(is), loc[1], mask_grid.Hx):last(is)
    js′ = maskable_receiver_index(first(js), loc[2], mask_grid.Hy):last(js)
    (isempty(is′) || isempty(js′)) && return nothing
    launch!(architecture(panel), panel, KernelParameters(is′, js′, ks), _mask_yin_yang_halo_strip!,
            data, mask_grid, loc)
    return nothing
end

function write_yin_yang_receivers!(::FlatReceivers, panel, data, buf, ks, mask_grid, loc, table)
    launch_yin_yang_interpolation!(panel, ks, table, _write_yin_yang_flat!,
                                   data, buf, first(ks), mask_grid, loc, table)
    return nothing
end

@kernel function _compute_yin_yang_scalar!(buf, k₀, donor, donor_grid, loc, table)
    n, k = @index(Global, NTuple)
    @inbounds buf[n, k - k₀ + 1] = interpolate_donor(donor, donor_grid, loc, table, n, k)
end

@kernel function _write_yin_yang_halo_strip!(c, buf, n₀, i₀, j₀, nx, k₀)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        n = n₀ + (i - i₀ + 1) + (j - j₀) * nx
        c[i, j, k] = buf[n, k - k₀ + 1]
    end
end

@kernel function _mask_yin_yang_halo_strip!(c, grid, loc)
    i, j, k = @index(Global, NTuple)
    @inbounds c[i, j, k] = ifelse(immersed_peripheral_receiver(i, j, k, grid, loc...), zero(c[i, j, k]), c[i, j, k])
end

@kernel function _write_yin_yang_flat!(c, buf, k₀, mask_grid, loc, table)
    n, k = @index(Global, NTuple)
    @inbounds begin
        i = table.receivers.i[n]
        j = table.receivers.j[n]
        value = buf[n, k - k₀ + 1]
        c[i, j, k] = ifelse(immersed_vector_receiver(i, j, k, mask_grid, loc), zero(value), value)
    end
end


function MultiRegion.interpolate_receivers!(::BufferedReceivers, (u, v)::Tuple, (uu, uv, vu, vv), levels, write_mode)
    grid = u.grid
    buffers = ntuple(2) do r
        uʳ, vʳ = getregion(u.data, r), getregion(v.data, r)
        uᵈ, vᵈ = getregion(u.data, 3 - r), getregion(v.data, 3 - r)
        panel = getregion(grid, r)
        ks_u, ks_v = levels(uʳ, u), levels(vʳ, v)
        u_buf = compute_yin_yang_vector_buffer(panel, uʳ, uᵈ, vᵈ, ks_u, (uu, uv), Val(1))
        v_buf = compute_yin_yang_vector_buffer(panel, vʳ, uᵈ, vᵈ, ks_v, (vu, vv), Val(2))
        return (u_buf, v_buf)
    end

    loc_u, loc_v = instantiated_location(u), instantiated_location(v)
    for r in 1:2
        uʳ, vʳ = getregion(u.data, r), getregion(v.data, r)
        panel = getregion(grid, r)
        u_buf, v_buf = buffers[r]
        isnothing(u_buf) || write_yin_yang_receivers!(write_mode, panel, uʳ, u_buf, levels(uʳ, u), panel, loc_u, uu)
        isnothing(v_buf) || write_yin_yang_receivers!(write_mode, panel, vʳ, v_buf, levels(vʳ, v), panel, loc_v, vv)
    end
    return nothing
end

function compute_yin_yang_vector_buffer(panel, data, uᵈ, vᵈ, ks, tables, component)
    u_table = tables[1]
    length(u_table) == 0 && return nothing
    buf = KA.allocate(device(architecture(panel)), eltype(data), (length(u_table), length(ks)))
    launch_yin_yang_interpolation!(panel, ks, u_table, _compute_yin_yang_vector_component!,
                                   buf, first(ks), uᵈ, vᵈ, tables, component)
    return buf
end


@kernel function _compute_yin_yang_vector_component!(buf, k₀, uᵈ, vᵈ, tables, component)
    n, k = @index(Global, NTuple)
    @inbounds begin
        u_table, v_table = tables
        ũ = interpolate_donor(uᵈ, u_table, n, k)
        ṽ = interpolate_donor(vᵈ, v_table, n, k)
        buf[n, k - k₀ + 1] = rotated_component(component, ũ, ṽ, u_table.rotation.cosψ[n], u_table.rotation.sinψ[n])
    end
end


end # module
