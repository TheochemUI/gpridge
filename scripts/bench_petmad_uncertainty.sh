#!/usr/bin/env bash
# PET-MAD MAP-vs-LAPLACE end-to-end timing on the d016 fixture.
#
# Reuses the build dir + torch runtime env from bench_scalapack_real_scaling.sh
# (build-scalapack-real/gprd) but sweeps --uncertainty-mode={map,laplace}
# instead of just running MAP. Times the full saddle search per mode.
#
# Tunables (env):
#   GPR_PETMAD_UQ_MODES   - mode list (default "map laplace")
#   GPR_PETMAD_UQ_REPS    - repetitions per mode (default 3)
#   GPR_PETMAD_UQ_RANKS   - mpirun -np values (default "8")
#   GPR_PETMAD_UQ_OUT     - results dir (default bench_data/petmad_uncertainty)
#   GPR_HYPERPARAMETER_MODE - hyperparameter optimizer: scg|inla (default scg)
#   GPR_PETMAD_UQ_EXTRA_ARGS - extra gprd flags appended to each run
#
# Assumes build-scalapack-real exists (run bench-mpi-scaling-real first).
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
BUILD_DIR="${GPR_PETMAD_UQ_BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${GPR_SCALAPACK_PETMAD_DIR:-${ROOT}/bench_data/petmad}"
OUT_DIR="${GPR_PETMAD_UQ_OUT:-${ROOT}/bench_data/petmad_uncertainty}"
MODES="${GPR_PETMAD_UQ_MODES:-map laplace}"
REPS="${GPR_PETMAD_UQ_REPS:-3}"
RANKS="${GPR_PETMAD_UQ_RANKS:-8}"
HYPERPARAMETER_MODE="${GPR_HYPERPARAMETER_MODE:-scg}"
LOCK_PATH="${GPR_SCALAPACK_BENCH_LOCK:-${HOME}/.cache/gpr_optim-scalapack-bench.lock}"
read -r -a GLOBAL_EXTRA_ARGS <<< "${GPR_PETMAD_UQ_EXTRA_ARGS:-}"

PETMAD_POS="${GPR_SCALAPACK_PETMAD_POS:-${PETMAD_DIR}/d016_pos.con}"
PETMAD_ORIENT="${GPR_SCALAPACK_PETMAD_ORIENT:-${PETMAD_DIR}/d016_direction.dat}"
PETMAD_CONFIG="${GPR_SCALAPACK_PETMAD_CONFIG:-${PETMAD_DIR}/d016_params.bin}"
PETMAD_MODEL="${GPR_SCALAPACK_PETMAD_MODEL:-${PETMAD_DIR}/pet-mad-s-v1.5.0.pt}"

export OMP_NUM_THREADS="${GPR_SCALAPACK_OMP_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

if [[ ! -x "${BUILD_DIR}/gprd" ]]; then
    echo "Build missing: ${BUILD_DIR}/gprd. Run 'pixi run bench-mpi-scaling-real' first." >&2
    exit 1
fi

# Pull torch/metatensor/metatomic library paths the same way
# bench_scalapack_real_scaling.sh does, then propagate via -x LD_LIBRARY_PATH.
write_lib_dirs() {
    python - <<'PY'
import os, pathlib, sys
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

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
mkdir -p "$(dirname "${LOCK_PATH}")"
exec 9>"${LOCK_PATH}"
flock 9

LOG="${OUT_DIR}/petmad_uncertainty.log"
SUMMARY="${OUT_DIR}/petmad_uncertainty_summary.txt"
: > "${LOG}"
: > "${SUMMARY}"

MPI_ENV_ARGS=(-x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS)
# Profiler wiring (mpiP / TAU / similar): propagate LD_PRELOAD and MPIP
# tunables into each rank. Used by scripts/profile_petmad_uncertainty_mpip.sh.
if [[ -n "${GPR_MPI_LD_PRELOAD:-}" ]]; then
    MPI_ENV_ARGS+=(-x "LD_PRELOAD=${GPR_MPI_LD_PRELOAD}")
fi
if [[ -n "${GPR_MPIP:-}" ]]; then
    MPI_ENV_ARGS+=(-x "MPIP=${GPR_MPIP}")
fi
if [[ -n "${GPR_TAU_PROFILEDIR:-}" ]]; then
    mkdir -p "${GPR_TAU_PROFILEDIR}"
    MPI_ENV_ARGS+=(-x "PROFILEDIR=${GPR_TAU_PROFILEDIR}")
fi
MPI_BIN_PREFIX="${GPR_MPI_BIN_PREFIX:-}"

echo "=== PetMAD MAP-vs-LAPLACE bench ==="
echo "  modes : ${MODES}"
echo "  reps  : ${REPS}"
echo "  ranks : ${RANKS}"
echo "  build : ${BUILD_DIR}"
echo "  hopt  : ${HYPERPARAMETER_MODE}"
echo "  extra : ${GPR_PETMAD_UQ_EXTRA_ARGS:-<none>}"

printf '%-10s %-6s %-6s %-6s %-12s %-12s %-12s\n' \
    "mode" "hopt" "ranks" "rep" "elapsed_s" "wall_s" "endpoint_eV" \
    | tee -a "${SUMMARY}"

for rank in ${RANKS}; do
    for mode in ${MODES}; do
        for rep in $(seq 1 "${REPS}"); do
            echo ">>> mode=${mode} ranks=${rank} rep=${rep}" >&2
            tag="${mode}_np${rank}_rep${rep}"
            run_log="${OUT_DIR}/run_${tag}.log"
            # PSIS pseudo-mode: laplace-slice with --use-psis-laplace true,
            # routed through the auto-enable in main.cpp (sets the
            # variance gate at tau=1e-5, the bench-validated value).
            cli_mode="${mode}"
            extra_args=()
            if [[ "${mode}" == "psis" || "${mode}" == "psis-laplace" ]]; then
                cli_mode="laplace-slice"
                extra_args+=(--use-psis-laplace true)
            elif [[ "${mode}" == "delta" ]]; then
                # LAPLACE-SLICE + INLA-Delta variance (PR #174 winner).
                # Auto-enables variance gate at tau_rel=1e-5.
                cli_mode="laplace-slice"
                extra_args+=(--use-psis-laplace true --use-delta-method true)
            elif [[ "${mode}" == rff_* ]]; then
                # rff_<D_rff> e.g. rff_512 -- LAPLACE-SLICE + INLA-Delta
                # variance + RFF predict mean at the requested D_rff
                # (PR #167 third layer).
                cli_mode="laplace-slice"
                d_rff="${mode#rff_}"
                extra_args+=(--use-psis-laplace true --use-delta-method true
                             --rff-features "${d_rff}")
            fi
            run_work_dir="${OUT_DIR}/work_${tag}"
            mkdir -p "${run_work_dir}"
            start_ns=$(date +%s%N)
            (
                cd "${run_work_dir}"
                mpirun "${MPI_ENV_ARGS[@]}" -np "${rank}" \
                    ${MPI_BIN_PREFIX} \
                    "${BUILD_DIR}/gprd" \
                    --pos "${PETMAD_POS}" \
                    --orient "${PETMAD_ORIENT}" \
                    --config "${PETMAD_CONFIG}" \
                    --potential metatomic \
                    --model "${PETMAD_MODEL}" \
                    --hyperparameter-mode "${HYPERPARAMETER_MODE}" \
                    --uncertainty-mode "${cli_mode}" \
                    "${extra_args[@]}" \
                    "${GLOBAL_EXTRA_ARGS[@]}" \
                    > "${run_log}" 2>&1
            ) || true
            end_ns=$(date +%s%N)

            wall_s=$(awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN{printf "%.3f", (e-s)/1e9}')
            elapsed_s=$(grep -oE "Elapsed time:\s*[0-9.]+s" "${run_log}" | tail -1 | grep -oE "[0-9.]+" || echo "NA")
            endpoint=$(grep -oE "^-7\.[0-9]+|^-8\.[0-9]+" "${run_log}" | head -1 || echo "NA")

            printf '%-10s %-6s %-6s %-6s %-12s %-12s %-12s\n' \
                "${mode}" "${HYPERPARAMETER_MODE}" "${rank}" "${rep}" \
                "${elapsed_s}" "${wall_s}" "${endpoint}" \
                | tee -a "${SUMMARY}"

            {
                echo "=== mode=${mode} ranks=${rank} rep=${rep} wall=${wall_s}s ==="
                cat "${run_log}"
                echo
            } >> "${LOG}"
        done
    done
done

echo
echo "Summary: ${SUMMARY}"
echo "Full log: ${LOG}"
