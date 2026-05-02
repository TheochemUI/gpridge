#!/usr/bin/env bash
# INLA-Delta vs PSIS-deterministic vs MAP comparison on PET-MAD d016.
# All three configs auto-enable the variance gate at tau=1e-5; the
# variant differs in how between-sample variance is computed:
#   map        -- MAP point estimate (no between-sample contribution)
#   psis       -- PSIS-deterministic axial grid (K=9 samples per fit)
#   delta      -- analytical INLA Gaussian-mode (Rue 2009 sec 3.2)
# All wired through laplace-slice + the appropriate flags.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
OUT_DIR="${ROOT}/bench_data/inla_delta"
LOG_DIR="${OUT_DIR}/logs"
HOPT="${HOPT:-scg}"
N_REPS="${N_REPS:-2}"
TIMEOUT_S="${TIMEOUT_S:-180}"
RANKS="${RANKS:-4 8 16}"

mkdir -p "${LOG_DIR}"

LOCK_PATH="${GPR_SCALAPACK_BENCH_LOCK:-${HOME}/.cache/gpr_optim-scalapack-bench.lock}"
mkdir -p "$(dirname "${LOCK_PATH}")"
exec 9>"${LOCK_PATH}"
flock 9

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
MPI_ENV=(-x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x HDF5_USE_FILE_LOCKING)

PETMAD_ARGS=(
    --pos      "${PETMAD_DIR}/d016_pos.con"
    --orient   "${PETMAD_DIR}/d016_direction.dat"
    --config   "${PETMAD_DIR}/d016_params.bin"
    --potential metatomic
    --model    "${PETMAD_DIR}/pet-mad-s-v1.5.0.pt"
)

SUMMARY="${OUT_DIR}/summary.txt"
: > "${SUMMARY}"
printf '%-12s %-3s %-3s %-12s %-14s %-8s\n' \
    "config" "np" "rep" "wall_s" "endpoint_eV" "n_img" | tee -a "${SUMMARY}"

run_one() {
    local label="$1"; shift
    local rank="$1"; shift
    local rep="$1"; shift
    local extra=("$@")
    local log="${LOG_DIR}/${label}_np${rank}_rep${rep}.log"
    local cmd=(setsid mpirun "${MPI_ENV[@]}" -np "${rank}" "${BUILD_DIR}/gprd"
               "${PETMAD_ARGS[@]}"
               --hyperparameter-mode "${HOPT}"
               "${extra[@]}")
    local start_ns end_ns wall rc=0 sid_pid elapsed=0
    start_ns=$(date +%s%N)
    "${cmd[@]}" > "${log}" 2>&1 &
    sid_pid=$!
    while kill -0 "${sid_pid}" 2>/dev/null; do
        if [[ "${elapsed}" -ge "${TIMEOUT_S}" ]]; then
            kill -KILL -- "-${sid_pid}" 2>/dev/null || true; sleep 1; rc=124; break
        fi
        sleep 1; elapsed=$((elapsed + 1))
    done
    if [[ "${rc}" == 0 ]]; then wait "${sid_pid}" || rc=$?; else wait "${sid_pid}" 2>/dev/null || true; fi
    end_ns=$(date +%s%N)
    wall=$(awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN{printf "%.3f", (e-s)/1e9}')
    if [[ "${rc}" == "124" || "${rc}" == "137" ]]; then wall="TIMEOUT"; fi
    local endpoint n_img
    endpoint=$(grep -aoE '^-[0-9]+\.[0-9]+' "${log}" | head -1 || echo NA)
    n_img=$(grep -aoE 'total number of image evaluations:[ ]*[0-9]+' "${log}" | tail -1 | grep -aoE '[0-9]+' || echo NA)
    printf '%-12s %-3s %-3s %-12s %-14s %-8s\n' \
        "${label}" "${rank}" "${rep}" "${wall}" "${endpoint}" "${n_img}" | tee -a "${SUMMARY}"
}

for rank in ${RANKS}; do
    for rep in $(seq 1 "${N_REPS}"); do
        run_one "map"   "${rank}" "${rep}" --uncertainty-mode "map"
        run_one "psis"  "${rank}" "${rep}" --uncertainty-mode "laplace-slice" \
            --use-psis-laplace true
        run_one "delta" "${rank}" "${rep}" --uncertainty-mode "laplace-slice" \
            --use-psis-laplace true --use-delta-method true
    done
done

echo "Summary: ${SUMMARY}"
