#!/usr/bin/env bash
# Layered RFF + INLA-Delta + LAPLACE-SLICE bench on PET-MAD d016.
# Demonstrates the three-layer story:
#   layer 1: EMD pruning (--use-prune true, default; n_obs <= 30)
#   layer 2: LAPLACE-SLICE INLA-Delta variance (calibrated, np-stable)
#   layer 3: RFF predict mean (constant-in-N per-call cost)
#
# Configurations:
#   map        : MAP point estimate (reference baseline)
#   delta      : laplace-slice + INLA-Delta variance (no RFF) -- the
#                shipped 1.20-1.30x speedup over MAP from the previous
#                bench
#   rff_<D>    : laplace-slice + INLA-Delta variance + RFF predict
#                mean with D random features
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
OUT_DIR="${ROOT}/bench_data/rff_layered"
LOG_DIR="${OUT_DIR}/logs"
HOPT="${HOPT:-scg}"
N_REPS="${N_REPS:-2}"
TIMEOUT_S="${TIMEOUT_S:-180}"
RANKS="${RANKS:-4 8 16}"
RFF_DS="${RFF_DS:-256 512 1024}"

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
printf '%-14s %-3s %-3s %-12s %-14s %-8s\n' \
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
    printf '%-14s %-3s %-3s %-12s %-14s %-8s\n' \
        "${label}" "${rank}" "${rep}" "${wall}" "${endpoint}" "${n_img}" | tee -a "${SUMMARY}"
}

for rank in ${RANKS}; do
    for rep in $(seq 1 "${N_REPS}"); do
        run_one "map"   "${rank}" "${rep}" --uncertainty-mode "map"
        run_one "delta" "${rank}" "${rep}" --uncertainty-mode "laplace-slice" \
            --use-psis-laplace true --use-delta-method true
        for D in ${RFF_DS}; do
            run_one "rff_${D}" "${rank}" "${rep}" --uncertainty-mode "laplace-slice" \
                --use-psis-laplace true --use-delta-method true \
                --rff-features "${D}"
        done
    done
done

echo "Summary: ${SUMMARY}"
