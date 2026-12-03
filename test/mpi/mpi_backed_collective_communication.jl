using MPI
MPI.Init(threadlevel=:multiple)

using Random
Random.seed!(1234)

include(joinpath(@__DIR__, "..", "setup", "dependencies_for_runtests.jl"))

# Runs the tests shared by the NCCL and RCCL extensions on CPUs, with a stand-in collective library
# whose sends and receives are MPI.Isend and MPI.Irecv! completed at the end of each group. MPI matches
# messages between a pair of ranks with equal tags in posting order, which is the ordering NCCL and
# RCCL give sends and receives inside a group, so this checks the shared logic without GPUs.

using Oceananigans.DistributedComputations: DistributedComputations as DC, CollectiveCommunicationLibrary,
                                            CollectiveCommunicator, CollectiveDistributed

struct MPIBackedLibrary <: CollectiveCommunicationLibrary end

Base.summary(::MPIBackedLibrary) = "MPIBacked"

struct MPIBackedCommunicator
    mpi :: MPI.Comm
    requests :: Vector{MPI.Request}
    buffers :: Vector{Array}
end

const open_group = Ref{Union{Nothing, Vector{MPIBackedCommunicator}}}(nothing)

DC.library_loaded(::MPIBackedLibrary) = true

# MPI needs no unique identifier, so bypass the broadcast and use the MPI communicator directly.
DC.collective_communicator_from_mpi(::MPIBackedLibrary, mpi) =
    MPI.Comm_size(mpi) == 1 ? nothing : MPIBackedCommunicator(mpi, MPI.Request[], Array[])

DC.synchronize_collective_device(::MPIBackedLibrary) = nothing
DC.communication_stream(::MPIBackedLibrary) = :communication
DC.current_stream(::MPIBackedLibrary) = :compute
DC.record_stream_event(::MPIBackedLibrary, stream) = stream
DC.wait_for_stream_event!(::MPIBackedLibrary, event, stream) = nothing

function DC.collective_group_start(::MPIBackedLibrary)
    isnothing(open_group[]) || error("nested group")
    open_group[] = MPIBackedCommunicator[]
    return nothing
end

function DC.collective_group_end(::MPIBackedLibrary)
    for communicator in unique(open_group[])
        MPI.Waitall(communicator.requests)
        empty!(communicator.requests)
        empty!(communicator.buffers)
    end
    open_group[] = nothing
    return nothing
end

# The element types that NCCL and RCCL support and that Oceananigans sends.
const library_element_types = (UInt8, Int32, Int64, Float32, Float64)

function enqueue!(communicator, pointer, count, T, peer, send)
    T in library_element_types || error("$T is not a collective library data type")
    isnothing(open_group[]) && error("send or receive outside a group")
    buffer = unsafe_wrap(Array, Ptr{T}(pointer), count)
    request = send ? MPI.Isend(buffer, communicator.mpi; dest=peer) :
                     MPI.Irecv!(buffer, communicator.mpi; source=peer)
    push!(communicator.requests, request)
    push!(communicator.buffers, buffer)
    push!(open_group[], communicator)
    return nothing
end

DC.collective_send!(::MPIBackedLibrary, communicator, pointer, count, T, peer, stream) =
    enqueue!(communicator, pointer, count, T, peer, true)

DC.collective_recv!(::MPIBackedLibrary, communicator, pointer, count, T, peer, stream) =
    enqueue!(communicator, pointer, count, T, peer, false)

collective_library_name = "MPIBacked"
collective_distributed(; partition) = CollectiveDistributed(MPIBackedLibrary(), CPU(); partition)
synchronize_test_device() = nothing

@testset "MPI-backed collective communicator" begin
    arch = collective_distributed(; partition=Partition(2, 2, 1))
    @test arch.communicator isa CollectiveCommunicator
    @test summary(arch.communicator) == "MPIBackedCommunicator"
end

include(joinpath(@__DIR__, "collective_communication.jl"))
