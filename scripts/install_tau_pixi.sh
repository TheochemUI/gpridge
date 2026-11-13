#!/usr/bin/env bash
# Build TAU 2.34 from source under .pixi/profilers/ for runtime tau_exec
# profiling. Mirrors install_mpip_pixi.sh: bash-driven, no system writes,
# idempotent.
set -euo pipefail

if [[ -n "${PIXI_PROJECT_ROOT:-}" ]]; then
    ROOT="${PIXI_PROJECT_ROOT}"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi
# UO-OACISS GitHub doesn't tag releases; pin to a master SHA for
# reproducibility. The uoregon.edu tarballs are versioned but the cert
# chain isn't trusted on every host. Clone the github mirror with
# submodules so perfstubs (vendored as a submodule) is available.
COMMIT="${GPR_TAU_COMMIT:-3eebb781f6c648bebace81cf09380c779b065949}"
VERSION="${GPR_TAU_VERSION:-master-${COMMIT:0:8}}"
PREFIX="${GPR_TAU_PREFIX:-${ROOT}/.pixi/profilers/tau-${VERSION}}"
SRC_ROOT="${ROOT}/.pixi/profilers/src"
BUILD_DIR="${SRC_ROOT}/tau2-${COMMIT}"
REPO_URL="https://github.com/UO-OACISS/tau2.git"

mkdir -p "${SRC_ROOT}" "${ROOT}/.pixi/profilers"

# TAU installs binaries under <prefix>/<arch>/bin (e.g. x86_64/bin),
# not the conventional <prefix>/bin. Symlink so the runtime scripts
# can use a stable path.
TAU_ARCH_BIN="${PREFIX}/x86_64/bin"

if [[ -x "${PREFIX}/bin/tau_exec" && -x "${PREFIX}/bin/pprof" ]]; then
    echo "TAU already installed at ${PREFIX}"
    exit 0
fi

if ! command -v mpicc >/dev/null 2>&1; then
    echo "mpicc not found; run via: pixi run -e scalapack install-tau" >&2
    exit 1
fi
if ! command -v mpicxx >/dev/null 2>&1; then
    echo "mpicxx not found; run via: pixi run -e scalapack install-tau" >&2
    exit 1
fi

rm -rf "${BUILD_DIR}"
git clone --depth 1 "${REPO_URL}" "${BUILD_DIR}"
git -C "${BUILD_DIR}" fetch --depth 1 origin "${COMMIT}"
git -C "${BUILD_DIR}" checkout "${COMMIT}"
git -C "${BUILD_DIR}" submodule update --init --recursive --depth 1

cd "${BUILD_DIR}"
# Runtime-only TAU: minimal flags. -mpi enables the MPI shim that
# tau_exec -T mpi loads at runtime. -pthread tracks threads. -iowrapper
# adds POSIX I/O profiling. The conda scalapack env ships openmpi but
# not the matching x86_64-conda-linux-gnu-* compiler triplet that its
# mpicc/mpicxx wrappers expect, so override OMPI_CC/OMPI_CXX to redirect
# the wrappers at the host system gcc/g++, and build TAU's non-MPI bits
# directly with system gcc/g++.
HOST_CC="${GPR_TAU_CC:-/usr/bin/gcc}"
HOST_CXX="${GPR_TAU_CXX:-/usr/bin/g++}"
export OMPI_CC="${HOST_CC}"
export OMPI_CXX="${HOST_CXX}"
MPI_INC="$(mpicc --showme:incdirs 2>/dev/null | tr ' ' ':')"
MPI_LIBDIR="$(mpicc --showme:libdirs 2>/dev/null | tr ' ' ':')"
./configure \
    -prefix="${PREFIX}" \
    -mpi \
    -mpiinc="${MPI_INC}" \
    -mpilib="${MPI_LIBDIR}" \
    -bfd=download \
    -pthread \
    -iowrapper \
    -cc="${HOST_CC}" -c++="${HOST_CXX}"
make -j"${GPR_TAU_JOBS:-4}" install

if [[ ! -x "${TAU_ARCH_BIN}/tau_exec" ]]; then
    echo "TAU install completed but tau_exec not found at ${TAU_ARCH_BIN}/tau_exec" >&2
    exit 1
fi

mkdir -p "${PREFIX}/bin"
ln -sf "${TAU_ARCH_BIN}/tau_exec" "${PREFIX}/bin/tau_exec"
ln -sf "${TAU_ARCH_BIN}/pprof" "${PREFIX}/bin/pprof"

echo "Installed TAU to ${PREFIX}"
echo "tau_exec=${PREFIX}/bin/tau_exec"
echo "pprof=${PREFIX}/bin/pprof"
