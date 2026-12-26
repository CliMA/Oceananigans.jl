using Oceananigans.Architectures: on_architecture
using Oceananigans.Fields: Field

#####
##### Host-staged communication, for MPI libraries that are not GPU-aware
#####

stages_communication_through_host(arch) = false

# NCCL communicators move device buffers themselves.
function stages_communication_through_host(arch::Distributed)
    staging = parse(Bool, get(ENV, "OCEANANIGANS_HOST_STAGED_COMMUNICATION", string(!MPI.has_cuda())))
    return staging && child_architecture(arch) isa GPU && arch.communicator isa MPI.Comm
end

function host_mapped_zeros end

function communication_buffer_array(arch, FT, dims...)
    stages_communication_through_host(arch) && return host_mapped_zeros(child_architecture(arch), FT, dims...)
    return on_architecture(arch, zeros(FT, dims...))
end

all_reduce(op, val, arch::Distributed) = MPI.Allreduce(val, op, arch.communicator)
all_reduce(op, val, arch) = val

function all_reduce(op, val::GPUArraysCore.AbstractGPUArray, arch::Distributed)
    stages_communication_through_host(arch) || return MPI.Allreduce(val, op, arch.communicator)
    return on_architecture(child_architecture(arch), MPI.Allreduce(Array(val), op, arch.communicator))
end

# MPI reads device buffers outside the device's stream, so the device must finish first.
synchronize_before_reduction!(arch::Distributed) = sync_device!(arch)

all_reduce!(op, val, arch::Distributed) = MPI.Allreduce!(val, op, arch.communicator)
all_reduce!(op, val, arch) = val

function all_reduce!(op, val::GPUArraysCore.AbstractGPUArray, arch::Distributed)
    stages_communication_through_host(arch) || return MPI.Allreduce!(val, op, arch.communicator)
    return copyto!(val, MPI.Allreduce!(Array(val), op, arch.communicator))
end

# MPI Barrier
barrier(arch) = nothing
barrier(arch::Distributed) = barrier(arch.communicator)

"""
$(TYPEDSIGNATURES)

Return a 3-Tuple of vectors, where each vector contains the value of
`local_size[d]` for every rank in dimension `d` of `arch`.
"""
concatenate_local_sizes(local_size, arch::Distributed) =
    Tuple(concatenate_local_sizes(local_size, arch, d) for d in 1:length(local_size))

concatenate_local_sizes(sz, arch, dim) = concatenate_local_sizes(sz[dim], arch, dim)

function concatenate_local_sizes(n::Number, arch::Distributed, dim)
    R = arch.ranks[dim]
    r = arch.local_index[dim]
    N = zeros(Int, R)

    r1, r2 = arch.local_index[[1, 2, 3] .!= dim]

    if r1 == 1 && r2 == 1
        N[r] = n
    end

    MPI.Allreduce!(N, +, arch.communicator)

    return N
end

"""
$(TYPEDSIGNATURES)

Return the local component of the global `coordinate`, which has
local length `n` and is distributed on `arch`itecture
in the x-, y-, or z- `dim`ension.
"""
function partition_coordinate(c::AbstractVector, n, arch, dim)
    nl = concatenate_local_sizes(n, arch, dim)
    r  = arch.local_index[dim]

    start_idx = sum(nl[1:r-1]) + 1 # sum of all previous rank's dimension + 1
    end_idx   = if r == ranks(arch)[dim]
        length(c)
    else
        sum(nl[1:r]) + 1
    end

    return c[start_idx:end_idx]
end

"""
    PartitionedInterval(interval, N, offset)

The part of a regular coordinate that starts `offset` cells into the whole coordinate, which spans `interval` with `N`
cells.
"""
struct PartitionedInterval{C}
    interval :: C
    N :: Int
    offset :: Int
end

function partition_coordinate(c::Tuple, n, arch, dim)
    nl = concatenate_local_sizes(n, arch, dim)
    r  = arch.local_index[dim]
    return PartitionedInterval(c, sum(nl), sum(nl[1:r-1]))
end

"""
    PartitionedFaces(faces, N, offset, topology)

The part of a coordinate with explicit `faces` (a vector or a function of the face index) that starts `offset` cells
into the whole coordinate, which has `N` cells and `topology`.
"""
struct PartitionedFaces{C, T}
    faces :: C
    N :: Int
    offset :: Int
    topology :: T
end

"""
$(TYPEDSIGNATURES)

Return the local component of the grid `coordinate` with global `topology`, which has local length `n` and is
distributed on `arch`itecture in the x-, y-, or z- `dim`ension.
"""
partition_coordinate(c, n, arch, dim, topology) = partition_coordinate(c, n, arch, dim)

function partition_coordinate(c::Union{AbstractVector, Function, CallableDiscretization}, n, arch, dim, topology)
    nl = concatenate_local_sizes(n, arch, dim)
    r  = arch.local_index[dim]
    return PartitionedFaces(c, sum(nl), sum(nl[1:r-1]), topology)
end

"""
$(TYPEDSIGNATURES)

Builds a linear global coordinate vector along dimension `dim` given a local coordinate
vector `c_local`, the local sizes `n`, and the architecture `arch`. Since we use a global
reduction, only ranks at position 1 in the other two directions fill the 1D array.
"""
function assemble_coordinate(c_local::AbstractVector, n, arch, dim)
    nl = concatenate_local_sizes(n, arch, dim)
    R  = arch.ranks[dim]
    r  = arch.local_index[dim]
    r2 = [arch.local_index[i] for i in filter(x -> x != dim, (1, 2, 3))]

    c_global = zeros(eltype(c_local), sum(nl)+1)

    if r2[1] == 1 && r2[2] == 1
        c_global[1 + sum(nl[1:r-1]) : sum(nl[1:r])] .= c_local[1:end-1]
        r == R && (c_global[end] = c_local[end])
    end

    MPI.Allreduce!(c_global, +, arch.communicator)

    return c_global
end

# Simple case, just take the first and the last core
function assemble_coordinate(c_local::Tuple, n, arch, dim)
    c_global = zeros(Float64, 2)

    rank = arch.local_index
    R    = arch.ranks[dim]
    r    = rank[dim]
    r2   = [rank[i] for i in filter(x -> x != dim, (1, 2, 3))]

    if rank[1] == 1 && rank[2] == 1 && rank[3] == 1
        c_global[1] = c_local[1]
    elseif r == R && r2[1] == 1 && r2[1] == 1
        c_global[2] = c_local[2]
    end

    MPI.Allreduce!(c_global, +, arch.communicator)

    return tuple(c_global...)
end

# TODO: make partition and construct_global_array work for 3D distribution.

"""
$(TYPEDSIGNATURES)

Partition the globally-sized `A` into local arrays with the same size as `b`.
"""
partition(A, b::Field) = partition(A, architecture(b), size(b))
partition(F::Field, b::Field) = partition(interior(F), b)
partition(f::Function, arch, n) = f
partition(A::AbstractArray, arch::AbstractSerialArchitecture, local_size) = A

"""
$(TYPEDSIGNATURES)

Partition the globally-sized `A` into local arrays with `local_size` on `arch`itecture.
"""
function partition(A::AbstractArray, arch::Distributed, local_size)
    A = on_architecture(CPU(), A)

    ri, rj, rk = arch.local_index
    dims = length(size(A))

    # Vectors with the local size for every rank
    nxs, nys, nzs = concatenate_local_sizes(local_size, arch)

    # The local size
    nx = nxs[ri]
    ny = nys[rj]
    nz = nzs[1]
    # @assert (nx, ny, nz) == local_size

    up_to = nxs[1:ri-1]
    including = nxs[1:ri]
    i₁ = sum(up_to) + 1
    i₂ = sum(including)

    up_to = nys[1:rj-1]
    including = nys[1:rj]
    j₁ = sum(up_to) + 1
    j₂ = sum(including)

    ii = UnitRange(i₁, i₂)
    jj = UnitRange(j₁, j₂)
    kk = 1:nz # no partitioning in z

    # TODO: undo this toxic assumption that all 2D arrays span x, y.
    if dims == 2
        a = zeros(eltype(A), nx, ny)
        a .= A[ii, jj]
    else
        a = zeros(eltype(A), nx, ny, nz)
        a .= A[ii, jj, 1:nz]
    end

    return on_architecture(child_architecture(arch), a)
end

"""
$(TYPEDSIGNATURES)

Construct global array from local arrays (2D of size `(nx, ny)` or 3D of size (`nx, ny, nz`)).
Useful for boundary arrays, forcings, and initial conditions.
"""
construct_global_array(c_local::AbstractArray, arch, n) = c_local
construct_global_array(c_local::Function, arch,  N)     = c_local

# TODO: This does not work for 3D parallelizations
function construct_global_array(c_local::AbstractArray, arch::Distributed, n)
    c_local = on_architecture(CPU(), c_local)

    ri, rj, rk = arch.local_index

    dims = length(size(c_local))

    nx, ny, nz = concatenate_local_sizes(n, arch)

    Nx = sum(nx)
    Ny = sum(ny)
    Nz = nz[1]

    if dims == 2
        c_global = zeros(eltype(c_local), Nx, Ny)

        c_global[1 + sum(nx[1:ri-1]) : sum(nx[1:ri]),
                 1 + sum(ny[1:rj-1]) : sum(ny[1:rj])] .= c_local[1:nx[ri], 1:ny[rj]]

        MPI.Allreduce!(c_global, +, arch.communicator)
    else
        c_global = zeros(eltype(c_local), Nx, Ny, Nz)

        c_global[1 + sum(nx[1:ri-1]) : sum(nx[1:ri]),
                 1 + sum(ny[1:rj-1]) : sum(ny[1:rj]),
                 1:Nz] .= c_local[1:nx[ri], 1:ny[rj], 1:Nz]

        MPI.Allreduce!(c_global, +, arch.communicator)
    end

    return on_architecture(child_architecture(arch), c_global)
end
