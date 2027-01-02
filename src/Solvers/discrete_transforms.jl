using Oceananigans.Architectures: child_architecture, ReactantState

# Architectures whose FFT libraries provide no real-to-real transforms, so DCTs are built from FFTs [Makhoul80](@citet)
const FFTBasedDCTArchitecture = Union{GPU, ReactantState}

abstract type AbstractTransformDirection end

struct Forward <: AbstractTransformDirection end
struct Backward <: AbstractTransformDirection end

struct DiscreteTransform{P, D, G, Δ, Ω, N, T, Σ}
               plan :: P
               grid :: G
          direction :: D
               dims :: Δ
           topology :: Ω
      normalization :: N
    twiddle_factors :: T # # https://en.wikipedia.org/wiki/Twiddle_factor
     transpose_dims :: Σ
end

# Includes support for distributed architectures
Architectures.architecture(transform::DiscreteTransform) = child_architecture(architecture(transform.grid))

#####
##### Normalization factors
#####

normalization_factor(arch, topo, direction, N) = 1
normalization_factor(arch, topo, ::Backward, N) = 1 / N

"""
$(TYPEDSIGNATURES)

`FFTW.REDFT01` needs to be normalized by 1/2N.
See: http://www.fftw.org/fftw3_doc/1d-Real_002deven-DFTs-_0028DCTs_0029.html#g_t1d-Real_002deven-DFTs-_0028DCTs_0029
"""
normalization_factor(::CPU, ::BoundaryTopology, ::Backward, N) = 1 / 2N

#####
##### Twiddle factors
#####

twiddle_factors(arch, grid, dim) = nothing

"""
$(TYPEDSIGNATURES)

Twiddle factors are needed to perform DCTs with FFTs. See equations (19a) and (22) of [Makhoul80](@citet)
for the forward and backward twiddle factors respectively.

References
==========
* Makhoul, J. (1980). "A fast cosine transform in one and two dimensions." IEEE Transactions on
  Acoustics, Speech, and Signal Processing, 28, 27-34.
"""
function twiddle_factors(arch::FFTBasedDCTArchitecture, grid, dims)
    # We only perform 1D DCTs.
    length(dims) > 1 && return nothing
    dim = dims[1]

    topo = topology(grid)
    topo[dim] <: BoundaryTopology || return nothing

    Ns = size(grid)
    N = Ns[dim]

    inds⁺ = reshape(0:N-1, reshaped_size(N, dim)...)
    inds⁻ = reshape(0:-1:-(N-1), reshaped_size(N, dim)...)

    # Match the grid's precision: not all backends can store ComplexF64 (e.g. Metal),
    # and mixed-precision broadcasts would promote the transformed array anyway.
    C = complex(eltype(grid))
    ω_4N⁺ = C.(ω.(4N, inds⁺))
    ω_4N⁻ = C.(ω.(4N, inds⁻))

    # The zeroth coefficient of the IDCT (DCT-III or FFTW.REDFT01)
    # is not multiplied by 2.
    ω_4N⁻[1] *= 1/2

    twiddle_factors = (
        forward = on_architecture(arch, ω_4N⁺),
        backward = on_architecture(arch, ω_4N⁻)
    )

    return twiddle_factors
end

#####
##### Constructing discrete transforms
#####

NoTransform() = DiscreteTransform(nothing, nothing, nothing, nothing, nothing, 1, nothing, nothing)

function DiscreteTransform(plan, direction, grid, dims)
    arch = child_architecture(grid) # In case we are doing it on a DistributedGrid

    isnothing(plan) && return NoTransform()

    N = size(grid)
    topo = topology(grid)
    normalization = prod(normalization_factor(arch, topo[d](), direction, N[d]) for d in dims)
    twiddle = twiddle_factors(arch, grid, dims)
    # Always transpose for dim-2 GPU transforms: reshape to (Ny, Nx, Nz) so the
    # FFT operates along contiguous dim 1. cuFFT decomposes strided dim-2 FFTs
    # into many small kernels (one per z-level); permutedims + dim-1 is 3.4× faster.
    # The GPU cosine transform's permutation kernels transpose as they permute.
    transposed_in_kernels = arch isa GPU && topo[2] <: BoundaryTopology
    transpose = arch isa FFTBasedDCTArchitecture && dims == [2] && !transposed_in_kernels ? (2, 1, 3) : nothing

    topos = [topology(grid)[d]() for d in dims]
    topos = length(topos) == 1 ? topos[1] : topos

    dims = length(dims) == 1 ? dims[1] : dims

    return DiscreteTransform(plan, grid, direction, dims, topos, normalization, twiddle, transpose)
end

#####
##### Applying discrete transforms
#####

(transform::DiscreteTransform{<:Nothing, <:Nothing})(A, buffer) = nothing

apply_transforms!(::Tuple{}, A, buffer) = nothing

function apply_transforms!(transforms::Tuple, A, buffer)
    first(transforms)(A, buffer)
    apply_transforms!(Base.tail(transforms), A, buffer)
    return nothing
end

function (transform::DiscreteTransform{P, <:Forward})(A, buffer) where P
    arch = architecture(transform)
    B = maybe_permute_indices!(buffer, A, arch, transform.grid, transform.dims, transform.topology)
    apply_transform!(B, buffer, transform.plan, transform.transpose_dims)
    maybe_twiddle_forward!(A, B, transform.twiddle_factors, arch, transform.grid, transform.dims)
    return nothing
end

function (transform::DiscreteTransform{P, <:Backward})(A, buffer) where P
    arch = architecture(transform)
    B = maybe_twiddle_backward!(buffer, A, transform.twiddle_factors, arch, transform.grid, transform.dims)
    apply_transform!(B, buffer, transform.plan, transform.transpose_dims)
    maybe_unpermute_indices!(A, B, buffer, arch, transform.grid, transform.dims, transform.topology)
    return nothing
end

maybe_permute_indices!(buffer, A, arch, grid, dim, dim_topo) = A

function maybe_permute_indices!(buffer, A, arch::GPU, grid, dim, ::BoundaryTopology)
    B = transform_buffer(buffer, grid, dim)
    launch!(arch, grid, :xyz, _permute_indices!, B, A, Val(dim), size(grid, dim))
    return B
end

function maybe_permute_indices!(buffer, A, arch::ReactantState, grid, dim, ::BoundaryTopology)
    permute_indices!(buffer, A, arch, grid, dim)
    copyto!(A, buffer)
    return A
end

maybe_unpermute_indices!(A, B, buffer, arch, grid, dim, dim_topo) = nothing

function maybe_unpermute_indices!(A, B, buffer, arch::GPU, grid, dim, ::BoundaryTopology)
    launch!(arch, grid, :xyz, _unpermute_indices!, A, B, Val(dim), size(grid, dim))
    return nothing
end

function maybe_unpermute_indices!(A, B, buffer, arch::ReactantState, grid, dim, ::BoundaryTopology)
    unpermute_indices!(buffer, A, arch, grid, dim)
    copyto!(A, buffer)
    @. A = real(A)
    return nothing
end

function apply_transform!(A, B, plan, ::Nothing)
    plan * A
    return nothing
end

function apply_transform!(A, B, plan, transpose_dims)
    old_size = size(A)
    transposed_size = Tuple(old_size[d] for d in transpose_dims)

    if old_size == transposed_size
        permutedims!(B, A, transpose_dims)
        plan * B
        permutedims!(A, B, transpose_dims)
    else
        B_reshaped = reshape(B, transposed_size...)
        permutedims!(B_reshaped, A, transpose_dims)
        plan * B_reshaped
        permutedims!(A, B_reshaped, transpose_dims)
    end

    return nothing
end

maybe_twiddle_forward!(A, B, ::Nothing, arch, grid, dim) = nothing

function maybe_twiddle_forward!(A, B, twiddle::NamedTuple, arch::GPU, grid, dim)
    launch!(arch, grid, :xyz, _twiddle_forward!, A, B, twiddle.forward, Val(dim))
    return nothing
end

function maybe_twiddle_forward!(A, B, twiddle::NamedTuple, arch::ReactantState, grid, dim)
    @. A = 2 * real(twiddle.forward * A)
    return nothing
end

maybe_twiddle_backward!(buffer, A, ::Nothing, arch, grid, dim) = A

function maybe_twiddle_backward!(buffer, A, twiddle::NamedTuple, arch::GPU, grid, dim)
    B = transform_buffer(buffer, grid, dim)
    launch!(arch, grid, :xyz, _twiddle_backward!, B, A, twiddle.backward, Val(dim))
    return B
end

function maybe_twiddle_backward!(buffer, A, twiddle::NamedTuple, arch::ReactantState, grid, dim)
    @. A *= twiddle.backward
    return A
end

# The product is taken over a tuple of numbers: Reactant would trace a reduction over the transforms
backward_normalization(FT, transforms) = convert(FT, prod(map(transform -> transform.normalization, values(transforms.backward))))
