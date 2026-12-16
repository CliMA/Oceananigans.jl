using KernelAbstractions: @index, @kernel, get_backend

using Oceananigans.Architectures: Architectures, on_architecture
using Oceananigans.BoundaryConditions: FieldBoundaryConditions
using Oceananigans.Fields: Fields, communication_buffers
using Oceananigans.Grids: halo_size

"""
    CommunicationBuffers(send, recv, state)

The halo communication of a distributed field: one `HaloBuffer` for every rank it sends to (`send`) and for every rank
it receives from (`recv`).
"""
struct CommunicationBuffers{S, R, CS}
     send :: S
     recv :: R
    state :: CS
end

# Buffers are never needed in kernels and stay where they are
Adapt.adapt_structure(to, buff::CommunicationBuffers) = nothing
Architectures.on_architecture(arch, buff::CommunicationBuffers) = buff

"""
    HaloBuffer(rank, data, pieces, requests)

The message exchanged with `rank`. Its `data` holds the `pieces` back to back: the cells `irange, jrange` of a field
(parent indices, over the whole vertical), multiplied by `sign` when sent, with the part of `data` that holds them.
"""
struct HaloBuffer{D, P}
        rank :: Int
        data :: D
      pieces :: Vector{P}
    requests :: MPI.UnsafeMultiRequest
end

function HaloBuffer(arch, rank, blocks, FT, Nz)
    lengths = [length(irange) * length(jrange) * Nz for (; irange, jrange) in blocks]
    offsets = cumsum(lengths) .- lengths
    data = communication_buffer_array(arch, FT, sum(lengths))

    pieces = map(blocks, lengths, offsets) do (; irange, jrange, sign), n, offset
        return (; irange, jrange, sign, data = reshape(view(data, offset+1:offset+n), length(irange), length(jrange), Nz))
    end

    return HaloBuffer(rank, data, pieces, MPI.UnsafeMultiRequest(1))
end

Fields.communication_buffers(grid::DistributedGrid, data, ::Nothing, loc) = nothing
Fields.communication_buffers(grid::DistributedGrid, data, ::Missing, loc) = nothing

function Fields.communication_buffers(grid::DistributedGrid, data, bcs::FieldBoundaryConditions, loc)
    arch = architecture(grid)
    local_rank = arch.local_rank
    FT = eltype(data)
    Nz = size(parent(data), 3)

    parent_x, parent_y = halo_geometry(arch.connectivity, local_rank, halo_size(grid), loc).parent
    i₀ = first(parent_x) - 1
    j₀ = first(parent_y) - 1
    fold_sign = something(zipper_sign(bcs.north), 1)

    # The parent indices of the image (orientation * i + ox, orientation * j + oy) of the `cells`, in the order of the cells
    function image_block(cells, orientation = 1, ox = 0, oy = 0)
        irange = orientation * first(cells[1]) + ox - i₀ : orientation : orientation * last(cells[1]) + ox - i₀
        jrange = orientation * first(cells[2]) + oy - j₀ : orientation : orientation * last(cells[2]) + oy - j₀
        return (; irange, jrange, sign = orientation == 1 ? 1 : fold_sign)
    end

    ranks = 0:length(arch.connectivity.ranges)-1
    received = [rank => [image_block(overlap.cells) for overlap in halo_overlaps(grid, local_rank, rank, loc)] for rank in ranks]
    sent = [rank => [image_block(overlap...) for overlap in halo_overlaps(grid, rank, local_rank, loc)] for rank in ranks]

    recv = [HaloBuffer(arch, rank, blocks, FT, Nz) for (rank, blocks) in received if !isempty(blocks)]
    send = [HaloBuffer(arch, rank, blocks, FT, Nz) for (rank, blocks) in sent if !isempty(blocks)]

    return CommunicationBuffers(send, recv, communication_state(arch))
end

#####
##### Packing, unpacking and completing the messages of a fill
#####

function fill_send_buffers!(c::AbstractOffsetArray, send)
    for buffer in send, piece in buffer.pieces
        piece.data .= piece.sign .* view(parent(c), piece.irange, piece.jrange, :)
    end
    return nothing
end

@kernel function _copy_from_buffer!(c, recv)
    I = @index(Global, Cartesian)
    @inbounds c[I] = recv[I]
end

copy_from_buffer!(c, recv) = isempty(c) ? nothing : _copy_from_buffer!(get_backend(recv))(c, recv; ndrange = size(c))

function recv_from_buffers!(c::AbstractOffsetArray, recv)
    for buffer in recv, piece in buffer.pieces
        copy_from_buffer!(view(parent(c), piece.irange, piece.jrange, :), piece.data)
    end
    return nothing
end

# The requests completed by the progress worker are already null, so `Waitall` only completes those posted by the main thread
function wait_for_messages!(buffers::CommunicationBuffers)
    while buffers.state.pending_messages[] != 0
        rethrow_progress_worker_failure()
        yield()
    end
    foreach(buffer -> MPI.Waitall(buffer.requests), buffers.send)
    foreach(buffer -> MPI.Waitall(buffer.requests), buffers.recv)
    return nothing
end
