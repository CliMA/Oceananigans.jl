module OceananigansAMDGPUExt

using AMDGPU: AMDGPU, ROCArray, ROCBackend
using AMDGPU.rocSPARSE: ROCSparseMatrixCSC
using AbstractFFTs: plan_fft!, plan_ifft!
using KernelAbstractions: KernelAbstractions, __dynamic_checkbounds, __iterspace
using SparseArrays: SparseMatrixCSC

using Oceananigans.Advection: Advection as AD, WENOVectorInvariant
using Oceananigans.Architectures: Architectures as AC
using Oceananigans.BoundaryConditions: BoundaryConditions as BC
using Oceananigans.DistributedComputations: DistributedComputations as DC, Distributed
using Oceananigans.Fields: Fields as FD, Field
using Oceananigans.Grids: Grids as GD
using Oceananigans.MultiRegion: MultiRegion as MR
using Oceananigans.Solvers: Solvers as SO
using Oceananigans.Utils: Utils as UT, apply_regionally!, linear_expand, __linear_ndrange, MappedCompilerMetadata

const GPUVar = Union{ROCArray, Ptr}

function __init__()
    if AMDGPU.functional()
        @debug "ROCm-enabled GPU(s) detected:"
        for (gpu, dev) in enumerate(AMDGPU.devices())
            @debug "$dev: $(AMDGPU.HIP.name(dev))"
        end
    end
end

const ROCGPU = AC.GPU{ROCBackend}
ROCGPU() = AC.GPU(AMDGPU.ROCBackend())

AD.partial_momentum_advection(advection::WENOVectorInvariant, ::ROCGPU) = AD.PartialVectorInvariant(advection)

Base.summary(::ROCGPU) = "ROCGPU"
AC.device!(::ROCGPU, i) = AMDGPU.device_id!(i + 1) # AMD devices are numbered 1..ndevices

AC.architecture(::ROCArray) = ROCGPU()
AC.architecture(::Type{ROCArray}) = ROCGPU()
AC.architecture(::ROCSparseMatrixCSC) = ROCGPU()
AC.array_type(::AC.GPU{ROCBackend}) = ROCArray

AC.on_architecture(::ROCGPU, a::Number) = a
AC.on_architecture(::AC.CPU, a::ROCArray) = Array(a)
AC.on_architecture(::ROCGPU, a::Array) = ROCArray(a)
AC.on_architecture(::ROCGPU, a::ROCArray) = a
AC.on_architecture(::ROCGPU, a::BitArray) = ROCArray(a)
AC.on_architecture(::ROCGPU, a::StepRangeLen) = a
AC.on_architecture(arch::Distributed, a::ROCArray) = AC.on_architecture(AC.child_architecture(arch), a)

DC.host_mapped_zeros(::ROCGPU, FT, dims...) = fill!(ROCArray{FT, length(dims), AMDGPU.Mem.HostBuffer}(undef, dims), zero(FT))

@inline AC.sparse_matrix_constructors(::AC.GPU{ROCBackend}, A::SparseMatrixCSC) = (ROCArray(A.colptr), ROCArray(A.rowval), ROCArray(A.nzval),  (A.m, A.n))
@inline AC.sparse_matrix_constructors(::AC.CPU, A::ROCSparseMatrixCSC) = (A.dims[1], A.dims[2], Int64.(Array(A.colPtr)), Int64.(Array(A.rowVal)), Array(A.nzVal))
@inline AC.sparse_matrix_constructors(::AC.GPU{ROCBackend}, A::ROCSparseMatrixCSC) = (A.colPtr, A.rowVal, A.nzVal,  A.dims)

@inline AC.sparse_matrix(::AC.GPU{ROCBackend}, constr::Tuple) = ROCSparseMatrixCSC(constr...)

@inline AC.on_architecture(::AC.CPU, A::ROCSparseMatrixCSC)     = SparseMatrixCSC(AC.sparse_matrix_constructors(AC.CPU(), A)...)
@inline AC.on_architecture(::AC.GPU{ROCBackend}, A::SparseMatrixCSC) = ROCSparseMatrixCSC(AC.sparse_matrix_constructors(AC.GPU(), A)...)
@inline AC.on_architecture(::AC.GPU{ROCBackend}, A::ROCSparseMatrixCSC) = A

function AC.unified_array(::ROCGPU, a::AbstractArray)
    error("unified_array is not implemented for ROCGPU.")
end

## GPU to GPU copy of contiguous data
@inline function AC.device_copy_to!(dst::ROCArray, src::ROCArray; async::Bool = false)
    if async == true
        @warn "Asynchronous copy is not supported for ROCArray. Falling back to synchronous copy."
    end
    copyto!(dst, src)
    return dst
end

@inline convert_to_device(::ROCGPU, args) = AMDGPU.rocconvert(args)
@inline convert_to_device(::ROCGPU, args::Tuple) = map(AMDGPU.rocconvert, args)

BC.validate_boundary_condition_architecture(::ROCArray, ::AC.GPU, bc, side) = nothing

BC.validate_boundary_condition_architecture(::ROCArray, ::AC.CPU, bc, side) =
    throw(ArgumentError("$side $bc must use `Array` rather than `ROCArray` on CPU architectures!"))

function SO.plan_forward_transform(A::ROCArray, ::Union{GD.BoundaryTopology, GD.Periodic}, dims, planner_flag)
    length(dims) == 0 && return nothing
    return plan_fft!(A, dims)
end

FD.set!(v::Field, a::ROCArray) = FD.set_to_array!(v, a)
FD.set!(v::DC.DistributedField, a::ROCArray) = FD.set_to_array!(v, a)
FD.set!(v::MR.MultiRegionField, a::ROCArray) = apply_regionally!(FD.set!, v, a)

function SO.plan_backward_transform(A::ROCArray, ::Union{GD.BoundaryTopology, GD.Periodic}, dims, planner_flag)
    length(dims) == 0 && return nothing
    return plan_ifft!(A, dims)
end

AMDGPU.Device.@device_override @inline function KernelAbstractions.__validindex(ctx::MappedCompilerMetadata)
    if __dynamic_checkbounds(ctx)
        index = @inbounds linear_expand(__iterspace(ctx), AMDGPU.Device.blockIdx().x, AMDGPU.Device.threadIdx().x)
        return index ≤ __linear_ndrange(ctx)
    else
        return true
    end
end

@inline UT.sync_device!(::ROCGPU)     = AMDGPU.synchronize()
@inline UT.sync_device!(::ROCBackend) = AMDGPU.synchronize()

end # module
