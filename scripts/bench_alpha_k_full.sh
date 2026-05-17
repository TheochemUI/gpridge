#!/usr/bin/env bash
# Full alpha-K + incremental Cholesky bench sweep on a quiet host.
# Compares baseline vs GPR_ALPHA_K_GG vs (GPR_ALPHA_K_GG + GPR_ALPHA_K_LAPLACE)
# on PETMAD MAP + LAPLACE-SLICE at np=1,2,4,8,16. CuH2 stays at np=1
# since it's small enough to be noise-dominated above one rank.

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
MPI_ENV=(-x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x HDF5_USE_FILE_LOCKING -x GPR_PROFILE_PREDICT -x GPR_ALPHA_K_GG -x GPR_ALPHA_K_LAPLACE)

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

# Args: config_tag, mode, np, set_alpha_k_gg, set_alpha_k_laplace
run_one() {
    local cfg="$1" mode="$2" np="$3" gg="$4" lap="$5"
    local tag="${cfg}_${mode}_np${np}"
    local log="${LOG_DIR}/${tag}.log"

    if [[ "${gg}" == "1" ]]; then export GPR_ALPHA_K_GG=1
    else unset GPR_ALPHA_K_GG
    fi
    if [[ "${lap}" == "1" ]]; then export GPR_ALPHA_K_LAPLACE=1
    else unset GPR_ALPHA_K_LAPLACE
    fi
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

# Three configurations on PETMAD MAP (alpha-K applies to predict-mean):
#   baseline       = neither env set
#   alphak_gg      = GPR_ALPHA_K_GG=1 (Path 2 predict only)
#   alphak_full    = GPR_ALPHA_K_GG=1 + GPR_ALPHA_K_LAPLACE=1 (Laplace also)
# Note: GPR_ALPHA_K_LAPLACE only fires on the LAPLACE-SLICE path; on
# MAP it's a no-op, so alphak_gg and alphak_full coincide on MAP.

for np in 1 2 4 8 16; do
    run_one baseline      map           "${np}" 0 0
    run_one alphak_gg     map           "${np}" 1 0
done

# LAPLACE-SLICE: alphak_full is where the Laplace gate matters.
for np in 1 8 16; do
    run_one baseline      laplace-slice "${np}" 0 0
    run_one alphak_gg     laplace-slice "${np}" 1 0
    run_one alphak_full   laplace-slice "${np}" 1 1
done

echo "Summary: ${SUMMARY}"
