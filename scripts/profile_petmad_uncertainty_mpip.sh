#!/usr/bin/env bash
# mpiP profile of the d016 PET-MAD LAPLACE path.
#
# Wraps bench_petmad_uncertainty.sh with GPR_MPI_LD_PRELOAD pointing at
# libmpiP.so so each MPI call in the gprd run is attributed to its call
# stack. Output lands in .pixi/profilers/reports/mpip-laplace/.
set -euo pipefail

if [[ -n "${PIXI_PROJECT_ROOT:-}" ]]; then
    ROOT="${PIXI_PROJECT_ROOT}"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi

VERSION="${GPR_MPIP_VERSION:-3.5}"
PREFIX="${GPR_MPIP_PREFIX:-${ROOT}/.pixi/profilers/mpip-${VERSION}-bfd}"
LIB="${PREFIX}/lib/libmpiP.so"
OUT_DIR="${GPR_MPIP_OUT_DIR:-${ROOT}/.pixi/profilers/reports/mpip-laplace}"

if [[ ! -f "${LIB}" ]]; then
    echo "mpiP not installed at ${LIB}" >&2
    echo "Run: pixi run -e scalapack install-mpip" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"

if [[ -z "${LD_LIBRARY_PATH:-}" && -d "${ROOT}/.pixi/envs/scalapack/lib" ]]; then
    export LD_LIBRARY_PATH="${ROOT}/.pixi/envs/scalapack/lib"
fi

export GPR_MPI_LD_PRELOAD="${LIB}"
export GPR_MPIP="-f ${OUT_DIR} -k 10"

# Only LAPLACE mode (MAP already profiled via bench_mpi_training).
# Short bench: 1 rep per mode, np=8 only.
export GPR_PETMAD_UQ_MODES="${GPR_PETMAD_UQ_MODES:-laplace}"
export GPR_PETMAD_UQ_REPS="${GPR_PETMAD_UQ_REPS:-1}"
export GPR_PETMAD_UQ_RANKS="${GPR_PETMAD_UQ_RANKS:-8}"

bash "${ROOT}/scripts/bench_petmad_uncertainty.sh"
