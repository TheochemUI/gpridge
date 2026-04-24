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
PREFIX="${GPR_MPIP_PREFIX:-${ROOT}/.pixi/profilers/mpip-${VERSION}}"
SRC_ROOT="${ROOT}/.pixi/profilers/src"
ARCHIVE="${SRC_ROOT}/mpiP-${VERSION}.tar.gz"
BUILD_DIR="${SRC_ROOT}/mpiP-${VERSION}"
URL="https://github.com/LLNL/mpiP/archive/refs/tags/${VERSION}.tar.gz"

mkdir -p "${SRC_ROOT}" "${ROOT}/.pixi/profilers"

if [[ -x "${PREFIX}/bin/mpip" && -f "${PREFIX}/lib/libmpiP.so" ]]; then
    echo "mpiP already installed at ${PREFIX}"
    exit 0
fi

rm -rf "${BUILD_DIR}"
rm -f "${ARCHIVE}"

if ! command -v mpicc >/dev/null 2>&1; then
    echo "mpicc not found; run via: pixi run -e scalapack install-mpip" >&2
    exit 1
fi

if ! command -v python >/dev/null 2>&1; then
    echo "python not found; run via: pixi run -e scalapack install-mpip" >&2
    exit 1
fi

curl -fsSL -o "${ARCHIVE}" "${URL}"
tar -xzf "${ARCHIVE}" -C "${SRC_ROOT}"

cd "${BUILD_DIR}"
CC=mpicc F77=no ./configure --prefix="${PREFIX}" --disable-fortranxlate
make -j"${GPR_MPIP_JOBS:-4}"
make install

echo "Installed mpiP to ${PREFIX}"
echo "lib=${PREFIX}/lib/libmpiP.so"
echo "bin=${PREFIX}/bin/mpip"
