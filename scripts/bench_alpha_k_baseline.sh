#!/usr/bin/env bash
# Alpha-K contraction baseline. Runs:
#   1. PET-MAD d016 dimer MAP        @ np=1, 16
#   2. PET-MAD d016 dimer LAPLACE-SLICE @ np=16
#   3. CuH2 dimer MAP                @ np=1, 4
#
# Captures wall, image evaluations, and per-phase timing markers from
# gprd's own log.

set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
TAG="${BENCH_TAG:-baseline}"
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
MPI_ENV=(-x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x HDF5_USE_FILE_LOCKING)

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
printf '%-12s %-14s %-4s %-10s %-12s %-8s %-14s\n' \
    "system" "mode" "np" "hopt" "wall_s" "n_img" "endpoint_eV" \
    | tee -a "${SUMMARY}"

run_one() {
    local sys="$1" mode="$2" np="$3" hopt="${4:-scg}"
    local tag="${sys}_${mode}_np${np}_${hopt}"
    local log="${LOG_DIR}/${tag}.log"
    local cmd
    if [[ "${sys}" == "cuh2" ]]; then
        cmd=(mpirun "${MPI_ENV[@]}" -np "${np}" "${BUILD_DIR}/gprd"
             "${CUH2_ARGS[@]}" --uncertainty-mode "${mode}"
             --hyperparameter-mode "${hopt}")
    else
        cmd=(mpirun "${MPI_ENV[@]}" -np "${np}" "${BUILD_DIR}/gprd"
             "${PETMAD_ARGS[@]}" --uncertainty-mode "${mode}"
             --hyperparameter-mode "${hopt}")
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
    printf '%-12s %-14s %-4s %-10s %-12s %-8s %-14s\n' \
        "${sys}" "${mode}" "${np}" "${hopt}" "${wall}" "${n_img}" "${endpoint}" \
        | tee -a "${SUMMARY}"
}

# PET-MAD d016: MAP and LAPLACE-SLICE at np=16; MAP also at np=1 for
# the local-predict path that calculatePotential uses without ScaLAPACK.
run_one petmad map           1
run_one petmad map          16
run_one petmad laplace-slice 16

# CuH2 small-system: MAP at np=1 and np=4.
run_one cuh2   map           1
run_one cuh2   map           4

echo "Summary: ${SUMMARY}"
