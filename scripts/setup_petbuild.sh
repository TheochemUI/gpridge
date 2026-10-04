#!/usr/bin/env bash
# Build the PET-MAD dimer benchmark in the active scalapack Pixi environment.
# Usage: setup_petbuild.sh [eigen|scalapack|slate]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="${1:-scalapack}"
case "${BACKEND}" in
    eigen|scalapack|slate) ;;
    *) echo "Backend must be eigen, scalapack, or slate." >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then
    echo "Usage: setup_petbuild.sh [eigen|scalapack|slate]" >&2
    exit 2
fi

BUILD_VAR="GPR_PETMAD_${BACKEND^^}_BUILD_DIR"
BUILD_DIR="${!BUILD_VAR:-${ROOT}/build/petmad-${BACKEND}}"
[[ "${BUILD_DIR}" = /* ]] || BUILD_DIR="${ROOT}/${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
NATIVE_FILE="${BUILD_DIR}/torch-native.ini"
PREFIX="$(python -c 'import sys; print(sys.prefix)')"
LIB_DIRS="$(python "${ROOT}/scripts/write_torch_native_file.py" \
    --require-metatomic "${NATIVE_FILE}")"
LIB_PATH="$(printf '%s\n' "${LIB_DIRS}" | paste -sd: -)"
export LIBRARY_PATH="${LIB_PATH}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
export LD_LIBRARY_PATH="${PREFIX}/lib:${LIB_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PKG_CONFIG_PATH="${PREFIX}/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
TORCH_CMAKE="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
export CMAKE_PREFIX_PATH="${TORCH_CMAKE}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
export CARGO_HOME="${CARGO_HOME:-${ROOT}/.pixi/cargo-isolated}"
export CARGO_ENCODED_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS-}"
mkdir -p "${CARGO_HOME}"

SETUP=(meson setup)
if [[ -d "${BUILD_DIR}/meson-private" ]]; then
    SETUP+=(--reconfigure)
fi
"${SETUP[@]}" "${BUILD_DIR}" "${ROOT}" \
    --native-file "${NATIVE_FILE}" --buildtype=release \
    -Dlinalg_backend="${BACKEND}" -Dwith_tests=true \
    -Duse_readcon=true -Duse_capnp=true -Duse_rgpot_metatomic=true \
    -Duse_rgmin=enabled -Duse_hdf5=false -Dwith_python=false \
    -Ddeterministic_reductions=true

JOBS="${GPR_PETMAD_BUILD_JOBS:-${SLURM_CPUS_PER_TASK:-1}}"
if [[ ! "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "GPR_PETMAD_BUILD_JOBS must be a positive integer." >&2
    exit 2
fi
meson compile -C "${BUILD_DIR}" -j "${JOBS}" gprd
printf '%s\n%s\n' "${PREFIX}/lib" "${LIB_DIRS}" > "${BUILD_DIR}/runtime-library-paths.txt"
printf 'PET-MAD binary: %s/gprd\n' "${BUILD_DIR}"
