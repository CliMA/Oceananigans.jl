#!/bin/bash -l
#SBATCH -A m5176
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -t 00:30:00
#SBATCH -J reactant-mpi-full-gpu
#SBATCH -o slurm-gpu-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=romanlee@lbl.gov

# Uses the NCCL that Bazel bundled into the local libReactantExtra build (2.28.9+cuda13.0).
# TODO: test with the system NCCL (module load nccl/2.29.2-cu13 + LD_PRELOAD=/usr/lib64/libstdc++.so.6, as in GB-25).

module load julia
export PATH="$HOME/.juliaup/bin:$PATH"

export JULIA_CUDA_MEMORY_POOL=none JULIA_CUDA_USE_COMPAT=false XLA_REACTANT_GPU_PREALLOCATE=false
export MPICH_GPU_SUPPORT_ENABLED=1

cd /global/u1/r/romanlee/codes/Oceananigans.jl

export MPI_TEST=true TEST_GROUP=distributed_reactant
export TEST_ARCHITECTURE=GPU XLA_REACTANT_GPU_MEM_FRACTION=0.4

# --gpu-bind=none: each rank must see all GPUs, initialize_nccl_comm! picks one by local rank
srun -n 4 -c 32 --cpu-bind=cores --gpu-bind=none julia -O0 --check-bounds=yes --color=yes --project=roman/reactant-mpi roman/reactant-mpi/run_group.jl
