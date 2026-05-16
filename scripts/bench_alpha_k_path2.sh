#!/usr/bin/env bash
# Alpha-K Path 2 (per-pair predict-mean alpha-K, vissue GPOptim-ukx2)
# vs baseline. Correctness smoke on CuH2 and PETMAD MAP at np=1, then
# strong scaling at np in {1, 2, 4, 8, 16}.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
TAG="${BENCH_TAG:-alphak_path2}"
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
printf '%-22s %-14s %-4s %-12s %-8s %-14s\n' \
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
    printf '%-22s %-14s %-4s %-12s %-8s %-14s\n' \
        "${sys}_alphak${alphak}" "${mode}" "${np}" "${wall}" "${n_img}" \
        "${endpoint}" | tee -a "${SUMMARY}"
}

# Correctness smoke (np=1 only).
run_one cuh2   map           1  0
run_one cuh2   map           1  1
run_one petmad map           1  0
run_one petmad map           1  1

# Strong scaling for PETMAD (the system that actually benefits from
# alpha-K -- D = 42 is large enough for the per-pair fold to pay off).
for np in 2 4 8 16; do
    run_one petmad map           "${np}"  0
    run_one petmad map           "${np}"  1
done

echo "Summary: ${SUMMARY}"
