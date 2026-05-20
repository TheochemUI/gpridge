#!/usr/bin/env bash
# Full alpha-K + incremental Cholesky bench sweep on a quiet host.
# Runs PETMAD MAP + LAPLACE-SLICE at np=1,2,4,8,16. CuH2 stays at np=1
# in the path2 script since it is noise-dominated above one rank.

set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
TAG="${BENCH_TAG:-alphak_full}"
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
MPI_ENV=(-x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x HDF5_USE_FILE_LOCKING -x GPR_PROFILE_PREDICT)

PETMAD_ARGS=(
    --pos      "${PETMAD_DIR}/d016_pos.con"
    --orient   "${PETMAD_DIR}/d016_direction.dat"
    --config   "${PETMAD_DIR}/d016_params.bin"
    --potential metatomic
    --model    "${PETMAD_DIR}/pet-mad-s-v1.5.0.pt"
)

SUMMARY="${OUT_DIR}/summary.txt"
: > "${SUMMARY}"
printf '%-22s %-14s %-4s %-12s %-8s %-14s\n' \
    "config" "mode" "np" "wall_s" "n_img" "endpoint_eV" \
    | tee -a "${SUMMARY}"

# Args: config_tag, mode, np
run_one() {
    local cfg="$1" mode="$2" np="$3"
    local tag="${cfg}_${mode}_np${np}"
    local log="${LOG_DIR}/${tag}.log"

    export GPR_PROFILE_PREDICT=1

    local cmd=(mpirun "${MPI_ENV[@]}" -np "${np}" "${BUILD_DIR}/gprd"
               "${PETMAD_ARGS[@]}" --uncertainty-mode "${mode}"
               --hyperparameter-mode scg)
    local start end wall rc=0
    start=$(date +%s.%N)
    if ! "${cmd[@]}" > "${log}" 2>&1; then rc=$?; fi
    end=$(date +%s.%N)
    wall=$(awk -v s="${start}" -v e="${end}" 'BEGIN{printf "%.3f", e-s}')
    local n_img endpoint
    n_img=$(grep -aoE 'total number of image evaluations:[ ]*[0-9]+' "${log}" \
            | tail -1 | grep -aoE '[0-9]+' || echo NA)
    endpoint=$(grep -aoE '^-[0-9]+\.[0-9]+' "${log}" | head -1 || echo NA)
    if [[ "${rc}" != 0 ]]; then wall="${wall}!"; fi
    printf '%-22s %-14s %-4s %-12s %-8s %-14s\n' \
        "${cfg}" "${mode}" "${np}" "${wall}" "${n_img}" "${endpoint}" \
        | tee -a "${SUMMARY}"
}

for np in 1 2 4 8 16; do
    run_one default       map           "${np}"
done

for np in 1 8 16; do
    run_one default       laplace-slice "${np}"
done

echo "Summary: ${SUMMARY}"
