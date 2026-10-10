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
VERSION="${GPR_MPIP_VERSION:-3.5}"
PREFIX="${GPR_MPIP_PREFIX:-${ROOT}/.pixi/profilers/mpip-${VERSION}-bfd}"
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
    patch --fuzz=0 -p1 < "${SCRIPT_DIR}/patches/mpip/3.5-bfd.patch"
    # Shared-object lookup from upstream 43c91aec0782851c1d9da1642033f9be5fea6b5e.
    patch --fuzz=0 -p1 < "${SCRIPT_DIR}/patches/mpip/3.5-shared-objects.patch"
fi
# Static BFD links its compression and frame-decoding dependencies explicitly.
patch --fuzz=0 -p1 < "${SCRIPT_DIR}/patches/mpip/bfd-static-libs.patch"
autoconf
CC=mpicc F77=no ./configure --prefix="${PREFIX}"
make -j"${GPR_MPIP_JOBS:-4}"
make install

echo "Installed mpiP to ${PREFIX}"
echo "lib=${PREFIX}/lib/libmpiP.so"
