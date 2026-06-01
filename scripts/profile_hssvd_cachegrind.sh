#!/usr/bin/env bash
# Cachegrind profile for the HS-SVD solve microbenchmark. The benchmark avoids
# PET-MAD and MPI so cachegrind reports deterministic instruction and cache
# counts for the Cholesky and HS-SVD posterior-weight solves.
set -euo pipefail

if [[ -n "${PIXI_PROJECT_ROOT:-}" ]]; then
    ROOT="${PIXI_PROJECT_ROOT}"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi

BUILD_DIR="${GPR_HSSVD_CACHEGRIND_BUILD:-${ROOT}/build-scalapack-real}"
BIN="${BUILD_DIR}/benchmarks/bench_hssvd_solve"
OUT_DIR="${GPR_HSSVD_CACHEGRIND_OUT_DIR:-${ROOT}/.pixi/profilers/reports/cachegrind-hssvd}"
REPS="${GPR_HSSVD_CACHEGRIND_REPS:-25}"
NOBS_CONFIGS="${GPR_HSSVD_CACHEGRIND_N:-24 40}"
MODES="${GPR_HSSVD_CACHEGRIND_MODES:-chol hssvd}"

if ! command -v valgrind >/dev/null 2>&1; then
    echo "valgrind not on PATH" >&2
    exit 1
fi
if [[ ! -x "${BIN}" ]]; then
    echo "benchmark missing at ${BIN}" >&2
    echo "Build benchmarks in ${BUILD_DIR} before running this profile." >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

run_one() {
    local mode="$1"
    local n="$2"
    local label="${mode}_n${n}"
    local out_file="${OUT_DIR}/cachegrind.out.${label}"
    local stdout_log="${OUT_DIR}/run_${label}.log"
    local annot_file="${OUT_DIR}/cachegrind.annot.${label}.txt"
    local summary_file="${OUT_DIR}/cachegrind.summary.${label}.txt"

    echo ">>> cachegrind ${label} reps=${REPS}" >&2
    valgrind --tool=cachegrind \
        --cache-sim=yes \
        --branch-sim=no \
        --cachegrind-out-file="${out_file}" \
        "${BIN}" "${mode}" "${REPS}" "${n}" \
        > "${stdout_log}" 2>&1

    if command -v cg_annotate >/dev/null 2>&1; then
        cg_annotate --auto=yes "${out_file}" > "${annot_file}" 2>/dev/null || true
        cg_annotate "${out_file}" 2>/dev/null \
            | awk '/PROGRAM TOTALS/{found=1; n=0} found && n++ < 100' \
            > "${summary_file}"
    fi
}

for n in ${NOBS_CONFIGS}; do
    for mode in ${MODES}; do
        run_one "${mode}" "${n}"
    done
done

COMPARE="${OUT_DIR}/cachegrind_compare.txt"
{
    printf '# HS-SVD solve cachegrind comparison\n'
    printf '# reps=%s n_configs=%s modes=%s\n' "${REPS}" "${NOBS_CONFIGS}" "${MODES}"
    printf '%-12s %-8s %-18s %-18s %-18s\n' "mode" "n" "Ir" "D1mr" "DLmr"
    for n in ${NOBS_CONFIGS}; do
        for mode in ${MODES}; do
            summary_file="${OUT_DIR}/cachegrind.summary.${mode}_n${n}.txt"
            if [[ ! -s "${summary_file}" ]]; then
                printf '%-12s %-8s %-18s\n' "${mode}" "${n}" "MISSING"
                continue
            fi
            totals=$(grep -E 'PROGRAM TOTALS' "${summary_file}" | head -1)
            ir=$(awk '{print $1}' <<< "${totals}" | tr -d ',')
            d1mr=$(awk '{print $9}' <<< "${totals}" | tr -d ',')
            dlmr=$(awk '{print $11}' <<< "${totals}" | tr -d ',')
            printf '%-12s %-8s %-18s %-18s %-18s\n' \
                "${mode}" "${n}" "${ir:-NA}" "${d1mr:-NA}" "${dlmr:-NA}"
        done
    done
} | tee "${COMPARE}"

echo "Cachegrind comparison: ${COMPARE}"
