#!/usr/bin/env bash
# Alpha-K Path 1 smoke + bench: runs CuH2 dimer once (correctness
# smoke -- if Path 1 corrupts predict, dimer stalls at inner iter
# 800+) then PETMAD MAP at np=1 and np=16 for wall comparison.
#
# Pairs with bench_alpha_k_baseline.sh: same input set, same
# environment, just toggles GPR_ALPHA_K_GG between runs.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
TAG="${BENCH_TAG:-alphak_path1}"
OUT_DIR="${ROOT}/bench_data/alpha_k/${TAG}"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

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
    if cand.exists():
        dirs.append(cand / "lib")
    elif base.exists():
        for c in sorted(base.glob("torch-*")):
            if c.is_dir():
                dirs.append(c / "lib")
for d in dirs:
    if d.exists():
        print(d)
PY
}

LIB_DIRS="$(write_lib_dirs | paste -sd: -)"
if [[ -n "${LIB_DIRS}" ]]; then
    export LD_LIBRARY_PATH="${LIB_DIRS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
MPI_ENV=(-x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x HDF5_USE_FILE_LOCKING -x GPR_PROFILE_PREDICT -x GPR_ALPHA_K_GG)

PETMAD_ARGS=(
    --pos      "${PETMAD_DIR}/d016_pos.con"
    --orient   "${PETMAD_DIR}/d016_direction.dat"
    --config   "${PETMAD_DIR}/d016_params.bin"
    --potential metatomic
    --model    "${PETMAD_DIR}/pet-mad-s-v1.5.0.pt"
)
CUH2_ARGS=(--potential cuh2)

SUMMARY="${OUT_DIR}/summary.txt"
: > "${SUMMARY}"
printf '%-18s %-14s %-4s %-12s %-8s %-14s\n' \
    "system" "mode" "np" "wall_s" "n_img" "endpoint_eV" \
    | tee -a "${SUMMARY}"

run_one() {
    local sys="$1" mode="$2" np="$3" alphak="$4"
    local tag="${sys}_${mode}_np${np}_alphak${alphak}"
    local log="${LOG_DIR}/${tag}.log"
    if [[ "${alphak}" == "1" ]]; then
        export GPR_ALPHA_K_GG=1
    else
        unset GPR_ALPHA_K_GG
    fi
    local cmd
    if [[ "${sys}" == "cuh2" ]]; then
        cmd=(mpirun "${MPI_ENV[@]}" -np "${np}" "${BUILD_DIR}/gprd"
             "${CUH2_ARGS[@]}" --uncertainty-mode "${mode}"
             --hyperparameter-mode scg)
    else
        cmd=(mpirun "${MPI_ENV[@]}" -np "${np}" "${BUILD_DIR}/gprd"
             "${PETMAD_ARGS[@]}" --uncertainty-mode "${mode}"
             --hyperparameter-mode scg)
    fi
    local start end wall rc=0
    start=$(date +%s.%N)
    if ! "${cmd[@]}" > "${log}" 2>&1; then
        rc=$?
    fi
    end=$(date +%s.%N)
    wall=$(awk -v s="${start}" -v e="${end}" 'BEGIN{printf "%.3f", e-s}')
    local n_img endpoint
    n_img=$(grep -aoE 'total number of image evaluations:[ ]*[0-9]+' "${log}" \
            | tail -1 | grep -aoE '[0-9]+' || echo NA)
    endpoint=$(grep -aoE '^-[0-9]+\.[0-9]+' "${log}" | head -1 || echo NA)
    if [[ "${rc}" != 0 ]]; then wall="${wall}!"; fi
    printf '%-18s %-14s %-4s %-12s %-8s %-14s\n' \
        "${sys}_alphak${alphak}" "${mode}" "${np}" "${wall}" "${n_img}" \
        "${endpoint}" | tee -a "${SUMMARY}"
}

# Correctness smoke: alpha-K off (baseline) vs on (Path 1).
run_one cuh2   map           1  0
run_one cuh2   map           1  1
# PETMAD baseline + alpha-K at both rank counts.
run_one petmad map           1  0
run_one petmad map           1  1
run_one petmad map          16  0
run_one petmad map          16  1

echo "Summary: ${SUMMARY}"
