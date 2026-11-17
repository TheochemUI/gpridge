#!/usr/bin/env bash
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
OUT_DIR="${GPR_MPIP_OUT_DIR:-${ROOT}/.pixi/profilers/reports/mpip}"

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

bash "${ROOT}/scripts/bench_scalapack_scaling.sh" --self
