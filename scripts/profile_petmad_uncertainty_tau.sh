#!/usr/bin/env bash
# TAU profile of the d016 PET-MAD LAPLACE path. Wraps
# bench_petmad_uncertainty.sh with tau_exec -T mpi.
set -euo pipefail

if [[ -n "${PIXI_PROJECT_ROOT:-}" ]]; then
    ROOT="${PIXI_PROJECT_ROOT}"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi
COMMIT="${GPR_TAU_COMMIT:-3eebb781f6c648bebace81cf09380c779b065949}"
VERSION="${GPR_TAU_VERSION:-master-${COMMIT:0:8}}"
PREFIX="${GPR_TAU_PREFIX:-${ROOT}/.pixi/profilers/tau-${VERSION}}"
TAU_BIN="${PREFIX}/x86_64/bin"
TAU_EXEC="${TAU_BIN}/tau_exec"
OUT_DIR="${GPR_TAU_OUT_DIR:-${ROOT}/.pixi/profilers/reports/tau-laplace}"

if [[ ! -x "${TAU_EXEC}" ]]; then
    echo "TAU not installed at ${TAU_EXEC}" >&2
    echo "Run: pixi run -e scalapack install-tau" >&2
    exit 1
fi

export PATH="${TAU_BIN}:${PATH}"
mkdir -p "${OUT_DIR}"

if [[ -z "${LD_LIBRARY_PATH:-}" && -d "${ROOT}/.pixi/envs/scalapack/lib" ]]; then
    export LD_LIBRARY_PATH="${ROOT}/.pixi/envs/scalapack/lib"
fi

export GPR_MPI_BIN_PREFIX="${TAU_EXEC} -T mpi"
export GPR_TAU_PROFILEDIR="${OUT_DIR}"

export GPR_PETMAD_UQ_MODES="${GPR_PETMAD_UQ_MODES:-laplace}"
export GPR_PETMAD_UQ_REPS="${GPR_PETMAD_UQ_REPS:-1}"
export GPR_PETMAD_UQ_RANKS="${GPR_PETMAD_UQ_RANKS:-8}"

bash "${ROOT}/scripts/bench_petmad_uncertainty.sh"
