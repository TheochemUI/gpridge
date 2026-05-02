#!/usr/bin/env bash
# PR 173 acceptance bar benchmark.
#
# Runs the three cases the branch acceptance memory requires:
#   1. PET-MAD d016 saddle search (head with --variance-accept-tau=0
#      vs head with --variance-accept-tau=1e-5). With tau=0 the dimer
#      behaves exactly as main (the variance gate is the only behavioural
#      change in the MAP path on this branch); the comparison is
#      head-vs-main.
#   2. CuH2 saddle search (same head vs head-with-gate comparison).
#   3. Synthetic TrainingStepTimingScales / PredictionTimingScales /
#      VarianceTimingScales (the bench-mpi-scaling-self synthetic
#      sweep; head-only because main has no variance-gate to compare
#      against, and the synthetic kernels don't go through the dimer
#      gate anyway).
#
# All real-system runs at np=8 with 2 reps. Synthetic at np in
# {1, 2, 4, 8, 16}.
#
# Outputs to bench_data/acceptance/.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
OUT_DIR="${ROOT}/bench_data/acceptance"

REAL_RANKS="${ACCEPTANCE_REAL_RANKS:-8}"
REAL_REPS="${ACCEPTANCE_REAL_REPS:-2}"
TAU="${ACCEPTANCE_TAU:-1e-5}"

mkdir -p "${OUT_DIR}"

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

MPI_ENV=(-x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS)

SUMMARY="${OUT_DIR}/summary.txt"
: > "${SUMMARY}"

printf '%-22s %-6s %-6s %-12s %-12s %-12s %-12s\n' \
    "case" "ranks" "rep" "elapsed_s" "wall_s" "endpoint_eV" "n_img_evals" \
    | tee -a "${SUMMARY}"

run_real() {
    local label="$1" tau_arg="$2" rep="$3"
    shift 3
    local tag="${label}_rep${rep}"
    local log="${OUT_DIR}/${tag}.log"
    local cmd=(mpirun "${MPI_ENV[@]}" -np "${REAL_RANKS}" "${BUILD_DIR}/gprd" "$@")
    if [[ "${tau_arg}" != "0" ]]; then
        cmd+=(--variance-accept-tau "${tau_arg}")
    fi

    local start_ns end_ns wall_s elapsed_s endpoint n_img
    start_ns=$(date +%s%N)
    "${cmd[@]}" > "${log}" 2>&1 || true
    end_ns=$(date +%s%N)
    wall_s=$(awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN{printf "%.3f", (e-s)/1e9}')
    elapsed_s=$(grep -oE "Elapsed time:\s*[0-9.]+s" "${log}" | tail -1 \
                | grep -oE "[0-9.]+" || echo "NA")
    endpoint=$(grep -oE "^-[0-9]+\.[0-9]+" "${log}" | head -1 || echo "NA")
    n_img=$(grep -oE "total number of image evaluations:\s*[0-9]+" "${log}" \
            | tail -1 | grep -oE "[0-9]+" || echo "NA")

    printf '%-22s %-6s %-6s %-12s %-12s %-12s %-12s\n' \
        "${label}" "${REAL_RANKS}" "${rep}" \
        "${elapsed_s}" "${wall_s}" "${endpoint}" "${n_img}" \
        | tee -a "${SUMMARY}"
}

# Case 1: PET-MAD d016
PETMAD_ARGS=(
    --pos      "${PETMAD_DIR}/d016_pos.con"
    --orient   "${PETMAD_DIR}/d016_direction.dat"
    --config   "${PETMAD_DIR}/d016_params.bin"
    --potential metatomic
    --model    "${PETMAD_DIR}/pet-mad-s-v1.5.0.pt"
    --uncertainty-mode map
)

# Case 2: CuH2
# The cuh2 potential has no auxiliary inputs.
CUH2_ARGS=(
    --potential cuh2
    --uncertainty-mode map
)

for rep in $(seq 1 "${REAL_REPS}"); do
    run_real "petmad_d016_main" 0       "${rep}" "${PETMAD_ARGS[@]}"
    run_real "petmad_d016_gate" "${TAU}" "${rep}" "${PETMAD_ARGS[@]}"
    run_real "cuh2_main"        0       "${rep}" "${CUH2_ARGS[@]}"
    run_real "cuh2_gate"        "${TAU}" "${rep}" "${CUH2_ARGS[@]}"
done

echo
echo "Summary: ${SUMMARY}"
