using KernelAbstractions: @index, @kernel, get_backend

using Oceananigans.Architectures: Architectures, on_architecture
using Oceananigans.BoundaryConditions: FieldBoundaryConditions
using Oceananigans.Fields: Fields, communication_buffers
using Oceananigans.Grids: halo_size

# One `HaloBuffer` for every rank a field sends to (`send`) and receives from (`recv`)
struct CommunicationBuffers{S, R, CS}
     send :: S
     recv :: R
    state :: CS
end

# Buffers are never needed in kernels and stay where they are
Adapt.adapt_structure(to, buff::CommunicationBuffers) = nothing
Architectures.on_architecture(arch, buff::CommunicationBuffers) = buff

# The message exchanged with `rank`: its `data` holds the `regions` back to back, each the cells `irange, jrange` of a
# field (parent indices, over the whole vertical) multiplied by `sign` when sent, with the part of `data` that holds them
struct HaloBuffer{D, P, Q}
        rank :: Int
        data :: D
     regions :: Vector{P}
    requests :: Q
end

message_requests(data) = MPI.UnsafeMultiRequest(1)

function HaloBuffer(arch, rank, ranges, FT, Nz)
    lengths = [length(irange) * length(jrange) * Nz for (; irange, jrange) in ranges]
    offsets = cumsum(lengths) .- lengths
    data = communication_buffer_array(arch, FT, sum(lengths))

    regions = map(ranges, lengths, offsets) do (; irange, jrange, sign), n, offset
        return (; irange, jrange, sign, data = reshape(view(data, offset+1:offset+n), length(irange), length(jrange), Nz))
    end

    return HaloBuffer(rank, data, regions, message_requests(data))
end

Fields.communication_buffers(grid::DistributedGrid, data, ::Union{Nothing, Missing}, loc, indices) = nothing

function Fields.communication_buffers(grid::DistributedGrid, data, bcs::FieldBoundaryConditions, loc, indices)
    arch = architecture(grid)
    local_rank = arch.local_rank
    FT = eltype(data)
    Nz = size(parent(data), 3)

    parent_x, parent_y = parent_and_send_indices(arch.connectivity, local_rank, halo_size(grid), loc, indices).parent
    i₀ = first(parent_x) - 1
    j₀ = first(parent_y) - 1
    fold_sign = something(zipper_sign(bcs.north), 1)

    # The parent ranges of the cells `(i + shift[1], j + shift[2])`, or `(shift[1] - i, shift[2] - j)` when `mirrored`, for
    # `(i, j)` in `region_indices`, in the order of `region_indices`
    function parent_ranges(region_indices, mirrored = false, shift = (0, 0))
        σ = mirrored ? -1 : 1
        irange = σ * first(region_indices[1]) + shift[1] - i₀ : σ : σ * last(region_indices[1]) + shift[1] - i₀
        jrange = σ * first(region_indices[2]) + shift[2] - j₀ : σ : σ * last(region_indices[2]) + shift[2] - j₀
        return (; irange, jrange, sign = mirrored ? fold_sign : 1)
    end

    ranks = 0:length(arch.connectivity.ranges)-1
    received = [rank => [parent_ranges(region.indices) for region in recv_regions(grid, local_rank, rank, loc, indices)] for rank in ranks]
    sent = [rank => [parent_ranges(region.indices, region.mirrored, region.shift) for region in recv_regions(grid, rank, local_rank, loc, indices)] for rank in ranks]

    recv = [HaloBuffer(arch, rank, ranges, FT, Nz) for (rank, ranges) in received if !isempty(ranges)]
    send = [HaloBuffer(arch, rank, ranges, FT, Nz) for (rank, ranges) in sent if !isempty(ranges)]

    return CommunicationBuffers(send, recv, communication_state(arch))
end

#####
##### Packing, unpacking and completing the messages of a fill
#####

function fill_send_buffers!(c::AbstractOffsetArray, send)
    for buffer in send, region in buffer.regions
        region.data .= region.sign .* view(parent(c), region.irange, region.jrange, :)
    end
    return nothing
end

@kernel function _copy_from_buffer!(c, recv)
    I = @index(Global, Cartesian)
    @inbounds c[I] = recv[I]
end

copy_from_buffer!(c, recv) = isempty(c) ? nothing : _copy_from_buffer!(get_backend(recv))(c, recv; ndrange = size(c))

function recv_from_buffers!(c::AbstractOffsetArray, recv)
    for buffer in recv, region in buffer.regions
        copy_from_buffer!(view(parent(c), region.irange, region.jrange, :), region.data)
    end
    return nothing
end

# The requests completed by the progress worker are already null, so `Waitall` only completes those posted by the main thread
function wait_for_messages!(buffers::CommunicationBuffers)
    while buffers.state.pending_messages[] != 0
        rethrow_progress_worker_failure()
        yield()
    end
    waitall_requests!((map(buffer -> buffer.requests, buffers.send)..., map(buffer -> buffer.requests, buffers.recv)...))
    return nothing
end

waitall_requests!(requests::Tuple) = foreach(waitall_requests!, requests)
waitall_requests!(requests::MPI.UnsafeMultiRequest) = MPI.Waitall(requests)
