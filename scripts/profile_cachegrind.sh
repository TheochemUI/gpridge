#!/usr/bin/env bash
# Run a single-rank synthetic training scaling test under valgrind
# --tool=cachegrind to identify cache-miss hotspots in the kernel hot path.
# Cachegrind is a single-process serial profiler; np=1 is the only meaningful
# configuration. Expect ~10-50x slowdown vs uninstrumented.
set -euo pipefail

if [[ -n "${PIXI_PROJECT_ROOT:-}" ]]; then
    ROOT="${PIXI_PROJECT_ROOT}"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi

BUILD_DIR="${GPR_CACHEGRIND_BUILD:-${ROOT}/.bench-cachegrind}"
TEST_BIN="${BUILD_DIR}/tests/test_scalapack_scaling"
OUT_DIR="${GPR_CACHEGRIND_OUT_DIR:-${ROOT}/.pixi/profilers/reports/cachegrind}"
NOBS="${GPR_SCALAPACK_SCALING_NOBS:-200}"
OPT_REPEATS="${GPR_SCALAPACK_SCALING_OPT_REPEATS:-1}"
PRED_REPEATS="${GPR_SCALAPACK_SCALING_PRED_REPEATS:-3}"
GTEST_FILTER="${GPR_CACHEGRIND_FILTER:-ScalapackScalingTest.TrainingStepTimingScales}"

if ! command -v valgrind >/dev/null 2>&1; then
    echo "valgrind not on PATH" >&2
    exit 1
fi

if [[ ! -x "${TEST_BIN}" ]]; then
    echo "Building test binary at ${BUILD_DIR}" >&2
    meson setup "${BUILD_DIR}" \
        -Dlinalg_backend=scalapack \
        -Dwith_tests=true \
        -Duse_hdf5=false \
        -Duse_capnp=false \
        -Duse_readcon=false \
        -Dwith_python=false \
        -Ddo_install=false \
        --buildtype=debugoptimized \
        --wipe \
        "${ROOT}" >/dev/null
    ninja -C "${BUILD_DIR}" tests/test_scalapack_scaling
fi

mkdir -p "${OUT_DIR}"
STAMP="$(date +%Y%m%dT%H%M%S)"
OUT_FILE="${OUT_DIR}/cachegrind.out.${STAMP}"
ANNOT_FILE="${OUT_DIR}/cachegrind.annot.${STAMP}.txt"
SUMMARY_FILE="${OUT_DIR}/cachegrind.summary.${STAMP}.txt"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export GPR_SCALAPACK_SCALING_NOBS="${NOBS}"
export GPR_SCALAPACK_SCALING_OPT_REPEATS="${OPT_REPEATS}"
export GPR_SCALAPACK_SCALING_PRED_REPEATS="${PRED_REPEATS}"

echo "Cachegrind: nobs=${NOBS} opt_repeats=${OPT_REPEATS} pred_repeats=${PRED_REPEATS} filter=${GTEST_FILTER}" >&2
echo "Output dir: ${OUT_DIR}" >&2

mpirun -np 1 valgrind \
    --tool=cachegrind \
    --cache-sim=yes \
    --branch-sim=no \
    --cachegrind-out-file="${OUT_FILE}" \
    "${TEST_BIN}" --gtest_filter="${GTEST_FILTER}" \
    > "${SUMMARY_FILE}.stdout" 2>&1 || {
    echo "valgrind run failed; see ${SUMMARY_FILE}.stdout" >&2
    exit 1
}

if command -v cg_annotate >/dev/null 2>&1; then
    cg_annotate --auto=yes "${OUT_FILE}" > "${ANNOT_FILE}" || true
    echo "Annotated source listing: ${ANNOT_FILE}" >&2
fi

echo "Top symbols by D1 misses:" >&2
cg_annotate "${OUT_FILE}" 2>/dev/null \
    | awk '/PROGRAM TOTALS/{found=1; n=0} found && n++ < 80' \
    | tee "${SUMMARY_FILE}"
