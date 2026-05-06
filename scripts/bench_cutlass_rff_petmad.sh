#!/usr/bin/env bash
set -euo pipefail

: "${CONDA_PREFIX:?bench-cutlass-rff-petmad must run inside a pixi environment}"
: "${CUDA_PATH:=${CONDA_PREFIX}}"
: "${GPR_CUTLASS_CUDA_ARCH:=89}"
: "${GPR_CUTLASS_RFF_FEATURES:=512}"
: "${GPR_SCALAPACK_REAL_BUILD_DIR:=build-scalapack-cutlass-real}"
: "${GPR_SCALAPACK_SYNTH_RANKS:=}"
: "${GPR_SCALAPACK_CUH2_RANKS:=}"
: "${GPR_UNCERTAINTY_MODE:=laplace-slice}"
: "${GPR_SCALAPACK_EXTRA_MESON_ARGS:=-Duse_cutlass=true -Dcutlass_include_dir=${CUDA_PATH}/include -Dcutlass_cuda_arch=${GPR_CUTLASS_CUDA_ARCH}}"
: "${GPR_SCALAPACK_GPRD_EXTRA_ARGS:=--use-psis-laplace true --use-delta-method true --rff-features ${GPR_CUTLASS_RFF_FEATURES}}"

export CUDA_PATH
export GPR_SCALAPACK_REAL_BUILD_DIR
export GPR_SCALAPACK_SYNTH_RANKS
export GPR_SCALAPACK_CUH2_RANKS
export GPR_UNCERTAINTY_MODE
export GPR_SCALAPACK_EXTRA_MESON_ARGS
export GPR_SCALAPACK_GPRD_EXTRA_ARGS

exec bash scripts/bench_scalapack_real_scaling.sh
