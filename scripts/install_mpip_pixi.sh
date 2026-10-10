#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if [[ -n "${PIXI_PROJECT_ROOT:-}" ]]; then
    ROOT="${PIXI_PROJECT_ROOT}"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi
# The pinned source includes shared-object offsets and per-object BFD symbols.
VERSION="${GPR_MPIP_VERSION:-8a2ae9e9458af16f6271b3280b1d5dbe4f121388}"
PREFIX="${GPR_MPIP_PREFIX:-${ROOT}/.pixi/profilers/mpip-${VERSION}}"
SRC_ROOT="${GPR_MPIP_SOURCE_ROOT:-${ROOT}/.pixi/profilers/src}"
URL="https://github.com/LLNL/mpiP/archive/${VERSION}.tar.gz"

mkdir -p "${SRC_ROOT}" "${ROOT}/.pixi/profilers"

if [[ -f "${PREFIX}/lib/libmpiP.so" ]]; then
    echo "mpiP already installed at ${PREFIX}"
    exit 0
fi

if ! command -v mpicc >/dev/null 2>&1; then
    echo "mpicc not found; run via: pixi run -e scalapack install-mpip" >&2
    exit 1
fi

if ! command -v python >/dev/null 2>&1; then
    echo "python not found; run via: pixi run -e scalapack install-mpip" >&2
    exit 1
fi

WORK_DIR=$(mktemp -d "${SRC_ROOT}/mpiP-${VERSION}.XXXXXX")
ARCHIVE="${WORK_DIR}/source.tar.gz"
BUILD_DIR="${WORK_DIR}/mpiP-${VERSION}"
curl -fsSL -o "${ARCHIVE}" "${URL}"
sha256sum "${ARCHIVE}"
tar -xzf "${ARCHIVE}" -C "${WORK_DIR}"

cd "${BUILD_DIR}"
if [[ ${VERSION} == 3.5 ]]; then
    # BFD uses void pointers and formats addresses with the owning object.
    patch -p1 < "${SCRIPT_DIR}/patches/mpip/3.5-bfd.patch"
fi
# Static BFD links its compression and frame-decoding dependencies explicitly.
patch -p1 < "${SCRIPT_DIR}/patches/mpip/bfd-static-libs.patch"
autoconf
CC=mpicc F77=no ./configure --prefix="${PREFIX}" --disable-fortranxlate
make -j"${GPR_MPIP_JOBS:-4}"
make install

echo "Installed mpiP to ${PREFIX}"
echo "lib=${PREFIX}/lib/libmpiP.so"
