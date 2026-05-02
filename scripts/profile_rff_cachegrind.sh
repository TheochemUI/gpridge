#!/usr/bin/env bash
# Cachegrind D1/LLd miss-rate profile of the layered RFF dimer hot
# path on the PET-MAD d016 fixture. Single-rank (np=1) so cachegrind
# can attach to a single process; ~10-50x slowdown is expected.
#
# Reads:
#   - build-scalapack-real/gprd (assumed already built; same binary as
#     the perf/flamegraph wrappers)
#   - bench_data/petmad/* fixture
#
# Output: .pixi/profilers/reports/cachegrind-rff/
#   - cachegrind.out.<config>     raw cachegrind output
#   - cachegrind.annot.<config>   cg_annotate auto-source listing
#   - cachegrind.summary.<config> top-symbol miss-rate digest
#   - run_<config>.log            stdout from the run itself
set -euo pipefail

if [[ -n "${PIXI_PROJECT_ROOT:-}" ]]; then
    ROOT="${PIXI_PROJECT_ROOT}"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi

BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
OUT_DIR="${GPR_RFF_CACHEGRIND_OUT_DIR:-${ROOT}/.pixi/profilers/reports/cachegrind-rff}"
NP="${NP:-1}"

mkdir -p "${OUT_DIR}"

if ! command -v valgrind >/dev/null 2>&1; then
    echo "valgrind not on PATH" >&2
    exit 1
fi

write_lib_dirs() {
    python - <<'PY'
import pathlib, sys
sp = pathlib.Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
import torch
tv = ".".join(torch.__version__.split("+", 1)[0].split(".")[:2])
dirs = [sp / "torch" / "lib", sp / "metatensor" / "lib", sp / "vesin" / "lib"]
for pkg in ("metatensor", "metatomic"):
    base = sp / pkg / "torch"
    cand = base / f"torch-{tv}"
    if cand.exists(): dirs.append(cand / "lib")
    elif base.exists():
        for c in sorted(base.glob("torch-*")):
            if c.is_dir(): dirs.append(c / "lib")
for d in dirs:
    if d.exists(): print(d)
PY
}
LIB_DIRS="$(write_lib_dirs | paste -sd: -)"
if [[ -n "${LIB_DIRS}" ]]; then
    export LD_LIBRARY_PATH="${LIB_DIRS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PETMAD_ARGS=(
    --pos      "${PETMAD_DIR}/d016_pos.con"
    --orient   "${PETMAD_DIR}/d016_direction.dat"
    --config   "${PETMAD_DIR}/d016_params.bin"
    --potential metatomic
    --model    "${PETMAD_DIR}/pet-mad-s-v1.5.0.pt"
)

profile_one() {
    local label="$1"; shift
    local extra=("$@")
    local out_file="${OUT_DIR}/cachegrind.out.${label}"
    local annot_file="${OUT_DIR}/cachegrind.annot.${label}.txt"
    local summary_file="${OUT_DIR}/cachegrind.summary.${label}.txt"
    local stdout_log="${OUT_DIR}/run_${label}.log"
    # Per-config working dir keeps gpr_optim_out.h5 (hard-coded to cwd
    # in AtomicDimer::writeHDF5) from colliding with concurrent gprd
    # runs.
    local work_dir="${OUT_DIR}/work_${label}"
    mkdir -p "${work_dir}"

    echo ">>> cachegrind ${label} (slowdown ~10-50x; this will take a while)" >&2
    ( cd "${work_dir}" && \
      mpirun -np "${NP}" --bind-to none \
        valgrind --tool=cachegrind \
            --cache-sim=yes \
            --branch-sim=no \
            --cachegrind-out-file="${out_file}" \
        "${BUILD_DIR}/gprd" \
            "${PETMAD_ARGS[@]}" \
            --hyperparameter-mode scg \
            "${extra[@]}" \
        > "${stdout_log}" 2>&1 ) || true

    if command -v cg_annotate >/dev/null 2>&1; then
        cg_annotate --auto=yes "${out_file}" > "${annot_file}" 2>/dev/null || true
        cg_annotate "${out_file}" 2>/dev/null \
            | awk '/PROGRAM TOTALS/{found=1; n=0} found && n++ < 80' \
            > "${summary_file}"
        echo "    summary: ${summary_file}"  >&2
        echo "    annot:   ${annot_file}"   >&2
    else
        echo "    cg_annotate not available; raw output at ${out_file}" >&2
    fi
}

profile_one "map"      --uncertainty-mode map
profile_one "delta"    --uncertainty-mode laplace-slice \
    --use-psis-laplace true --use-delta-method true
profile_one "rff512"   --uncertainty-mode laplace-slice \
    --use-psis-laplace true --use-delta-method true --rff-features 512

# Cross-config diff: D1 / LLd miss-rate per config in one place.
DIFF_FILE="${OUT_DIR}/cachegrind_compare.txt"
{
    printf '# Cachegrind cross-config (D1 / LLd miss rates)\n'
    printf '%-10s %-15s %-15s %-15s %-15s\n' \
        "config" "Ir" "D1mr_rate" "DLmr_rate" "I1mr_rate"
    for label in map delta rff512; do
        summary_file="${OUT_DIR}/cachegrind.summary.${label}.txt"
        if [[ ! -s "${summary_file}" ]]; then
            printf '%-10s %-15s\n' "${label}" "MISSING"
            continue
        fi
        ir=$(grep -E '^\s*[0-9,]+\s+\(100.0%\)\s+PROGRAM TOTALS' "${summary_file}" \
              | awk '{print $1}' | head -1 | tr -d ',')
        d1mr=$(grep -A1 'D1  miss rate' "${summary_file}" 2>/dev/null \
              | head -2 | tail -1 | awk '{print $1}' || echo "NA")
        dlmr=$(grep -A1 'LLd miss rate' "${summary_file}" 2>/dev/null \
              | head -2 | tail -1 | awk '{print $1}' || echo "NA")
        i1mr=$(grep -A1 'I1  miss rate' "${summary_file}" 2>/dev/null \
              | head -2 | tail -1 | awk '{print $1}' || echo "NA")
        printf '%-10s %-15s %-15s %-15s %-15s\n' \
            "${label}" "${ir:-NA}" "${d1mr:-NA}" "${dlmr:-NA}" "${i1mr:-NA}"
    done
} | tee "${DIFF_FILE}"

echo
echo "Cachegrind comparison: ${DIFF_FILE}"
echo "Per-config summaries:  ${OUT_DIR}/cachegrind.summary.*.txt"
