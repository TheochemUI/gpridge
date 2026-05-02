#!/usr/bin/env bash
# TAU profile of the synthetic ScaLAPACK MPI scaling bench. Wraps
# bench_scalapack_scaling.sh with GPR_MPI_BIN_PREFIX="tau_exec -T mpi" so
# every test binary launch under mpirun is intercepted by TAU. Profile
# files (profile.<rank>.<thread>.<context>) land in OUT_DIR per rank
# count.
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
OUT_DIR="${GPR_TAU_OUT_DIR:-${ROOT}/.pixi/profilers/reports/tau-training}"

if [[ ! -x "${TAU_EXEC}" ]]; then
    echo "TAU not installed at ${TAU_EXEC}" >&2
    echo "Run: pixi run -e scalapack install-tau" >&2
    exit 1
fi

# tau_exec is a bash wrapper that resolves tau-config on PATH; add the
# TAU bin dir so its inner lookups succeed inside the bench script's
# mpirun launches.
export PATH="${TAU_BIN}:${PATH}"

mkdir -p "${OUT_DIR}"

if [[ -z "${LD_LIBRARY_PATH:-}" && -d "${ROOT}/.pixi/envs/scalapack/lib" ]]; then
    export LD_LIBRARY_PATH="${ROOT}/.pixi/envs/scalapack/lib"
fi

# tau_exec -T mpi loads the runtime MPI shim. Add -ompt or -cuda here if
# we ever need OpenMP / CUDA tracing on the same run.
export GPR_MPI_BIN_PREFIX="${TAU_EXEC} -T mpi"
export GPR_TAU_PROFILEDIR="${OUT_DIR}"

bash "${ROOT}/scripts/bench_scalapack_scaling.sh" --self
