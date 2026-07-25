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
: "${GPR_CUTLASS_REQUIRE_ACTIVE_RFF:=0}"
: "${GPR_CUTLASS_REQUIRE_BACKEND:=0}"
: "${GPR_SCALAPACK_EXTRA_MESON_ARGS:=-Duse_cutlass=true -Dcutlass_include_dir=${CUDA_PATH}/include -Dcutlass_cuda_arch=${GPR_CUTLASS_CUDA_ARCH}}"
: "${GPR_SCALAPACK_GPRD_EXTRA_ARGS:=--use-psis-laplace true --use-delta-method true --rff-features ${GPR_CUTLASS_RFF_FEATURES}}"

ROOT="$(
    git rev-parse --show-toplevel 2>/dev/null ||
        pwd
)"

export CUDA_PATH
export GPR_SCALAPACK_REAL_BUILD_DIR
export GPR_SCALAPACK_SYNTH_RANKS
export GPR_SCALAPACK_CUH2_RANKS
export GPR_UNCERTAINTY_MODE
export GPR_SCALAPACK_EXTRA_MESON_ARGS
export GPR_SCALAPACK_GPRD_EXTRA_ARGS

bash scripts/bench_scalapack_real_scaling.sh

if [[ "${GPR_CUTLASS_REQUIRE_ACTIVE_RFF}" == "1" ]]; then
    log_path="${GPR_SCALAPACK_REAL_OUT_DIR:-${ROOT}/bench_data/scalapack_scaling/raw}/petmad.log"
    if [[ -s "${log_path}" ]] &&
        ! grep -q "RFF layered predict: built D_rff=" "${log_path}"; then
        echo "CUTLASS PET-MAD benchmark did not exercise active RFF" >&2
        echo "log: ${log_path}" >&2
        exit 2
    fi
fi

if [[ "${GPR_CUTLASS_REQUIRE_BACKEND}" == "1" ]]; then
    log_path="${GPR_SCALAPACK_REAL_OUT_DIR:-${ROOT}/bench_data/scalapack_scaling/raw}/petmad.log"
    if [[ -s "${log_path}" ]] &&
        ! grep -q "RFF layered predict: built D_rff=.*backend=cutlass" "${log_path}"; then
        echo "CUTLASS PET-MAD benchmark did not use CUTLASS backend" >&2
        echo "log: ${log_path}" >&2
        exit 3
    fi
fi
