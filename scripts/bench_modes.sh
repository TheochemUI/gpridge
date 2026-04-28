#!/usr/bin/env bash
# Per-mode comparison bench: MAP / EB / SVGD / LAPLACE on CuH2 +
# PET-MAD d016 at np=8 and np=16.
#
# Skips CuH2 LAPLACE (the LAPLACE TCOV correction wanders on small-data
# CuH2 -- documented in vault note + paper; users should pick EB or
# SVGD for small training sets).
#
# Outputs under bench_data/modes/. Drives gprd via mpirun with the
# canonical LD_LIBRARY_PATH setup that bench_acceptance.sh uses.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
OUT_DIR="${ROOT}/bench_data/modes"
LOG_DIR="${OUT_DIR}/logs"
HYPERPARAMETER_MODE="${GPR_HYPERPARAMETER_MODE:-scg}"

mkdir -p "${LOG_DIR}"

# Shared scalapack-bench flock so concurrent invocations serialise.
LOCK_PATH="${GPR_SCALAPACK_BENCH_LOCK:-${HOME}/.cache/gpr_optim-scalapack-bench.lock}"
mkdir -p "$(dirname "${LOCK_PATH}")"
exec 9>"${LOCK_PATH}"
flock 9

# Same library-path resolution as bench_acceptance.sh / bench_variance_gate.sh.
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
MPI_ENV=(-x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x HDF5_USE_FILE_LOCKING)

SUMMARY="${OUT_DIR}/summary.txt"
: > "${SUMMARY}"
printf '%-12s %-8s %-6s %-8s %-6s %-12s %-14s %-8s\n' \
    "system" "mode" "np" "approx" "hopt" "wall_s" "endpoint_eV" "n_img" \
    | tee -a "${SUMMARY}"

PETMAD_ARGS=(
    --pos      "${PETMAD_DIR}/d016_pos.con"
    --orient   "${PETMAD_DIR}/d016_direction.dat"
    --config   "${PETMAD_DIR}/d016_params.bin"
    --potential metatomic
    --model    "${PETMAD_DIR}/pet-mad-s-v1.5.0.pt"
)
CUH2_ARGS=(--potential cuh2)

: "${BENCH_MODES_TIMEOUT_S:=4}"

run_one() {
    local sys="$1" mode="$2" np="$3" approx="${4:-none}"
    local tag="${sys}_${mode}_np${np}"
    if [[ "${approx}" != "none" ]]; then
        tag="${tag}_${approx}"
    fi
    local log="${LOG_DIR}/${tag}.log"
    local cmd
    # Run the mpirun subtree under `setsid` so it gets its own session
    # + process group; on timeout we send SIGKILL to the whole group
    # via `kill -KILL -<pid>` to nuke mpirun and every spawned gprd at
    # once. The plain `timeout` wrapper around mpirun does not
    # propagate SIGTERM to the child processes mpirun spawned, so the
    # gprd workers keep running long after the timeout fires.
    #
    # --approx-mode threads the kernel-Cholesky backend through to
    # the SVGD per-particle oracle path (and any other caller of
    # evaluateEnergyAndGradientLocal). Default 'none' is the dense
    # Eigen LLT; 'hodlr' is the gpr/linalg/hodlr/ backend.
    if [[ "${sys}" == "cuh2" ]]; then
        cmd=(setsid mpirun "${MPI_ENV[@]}" -np "${np}" "${BUILD_DIR}/gprd"
             "${CUH2_ARGS[@]}" --uncertainty-mode "${mode}"
             --hyperparameter-mode "${HYPERPARAMETER_MODE}"
             --approx-mode "${approx}")
    else
        cmd=(setsid mpirun "${MPI_ENV[@]}" -np "${np}" "${BUILD_DIR}/gprd"
             "${PETMAD_ARGS[@]}" --uncertainty-mode "${mode}"
             --hyperparameter-mode "${HYPERPARAMETER_MODE}"
             --approx-mode "${approx}")
    fi
    local start_ns end_ns wall rc=0
    start_ns=$(date +%s%N)
    # Launch the wrapped mpirun in the background so we get its PID
    # (which is also the new session PGID under setsid). Wait up to
    # BENCH_MODES_TIMEOUT_S; on timeout, kill the whole process group.
    "${cmd[@]}" > "${log}" 2>&1 &
    local sid_pid=$!
    local elapsed=0
    while kill -0 "${sid_pid}" 2>/dev/null; do
        if [[ "${elapsed}" -ge "${BENCH_MODES_TIMEOUT_S}" ]]; then
            kill -KILL -- "-${sid_pid}" 2>/dev/null || true
            sleep 1
            rc=124
            break
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
    if [[ "${rc}" == 0 ]]; then
        wait "${sid_pid}" || rc=$?
    else
        wait "${sid_pid}" 2>/dev/null || true
    fi
    end_ns=$(date +%s%N)
    wall=$(awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN{printf "%.3f", (e-s)/1e9}')
    if [[ "${rc}" == "124" || "${rc}" == "137" ]]; then
        wall="TIMEOUT"
    fi
    local endpoint
    endpoint=$(grep -aoE '^-[0-9]+\.[0-9]+' "${log}" | head -1 || echo NA)
    local n_img
    n_img=$(grep -aoE 'total number of image evaluations:[ ]*[0-9]+' "${log}" \
            | tail -1 | grep -aoE '[0-9]+' || echo NA)
    printf '%-12s %-8s %-6s %-8s %-6s %-12s %-14s %-8s\n' \
        "${sys}" "${mode}" "${np}" "${approx}" "${HYPERPARAMETER_MODE}" \
        "${wall}" "${endpoint}" "${n_img}" | tee -a "${SUMMARY}"
}

for sys in cuh2 petmad; do
    for np in 8 16; do
        for mode in map eb svgd; do
            run_one "${sys}" "${mode}" "${np}"
        done
    done
done

# LAPLACE only on PET-MAD (cuh2 hits the multimodal NLML failure
# documented in test_sympy_laplace.py V8; see vault).
for np in 8 16; do
    run_one petmad laplace "${np}"
done

# BMA reference path. Per-call cost is intentionally heavier (n_grid
# = 25 noiseless Cholesky decompositions per call) since BMA is the
# validation reference for the LAPLACE mixture in the paper, not the
# production predict path. Skipped on cuh2 for the same V8 reason
# (small-data multimodal posterior averaging is no more reliable than
# LAPLACE there). Run at np=16 only since the cost dominates wall and
# the np-scaling for BMA is the same as MAP.
for np in 16; do
    run_one petmad bma "${np}"
done

# HODLR-approx variants on PET-MAD. The small-data CuH2 fixture
# (n_obs ~ 14) gets no benefit from a hierarchical factorisation
# (the dense path is already in the leaf-block regime), so HODLR
# is exercised only on PET-MAD where n_obs ~ 100-500 makes the
# hierarchical decomposition worthwhile. Target wall: <= MAP wall
# x 1.20 (matches the gate set in the vault note
# Cache_Free_Redesign_2026_04.org -> Approximation follow-up:
# Nystrom + HODLR -> Acceptance gates -> SVGD per-call <= MAP * 1.20).
for np in 8 16; do
    run_one petmad svgd "${np}" hodlr
    run_one petmad laplace "${np}" hodlr
done

echo "Summary: ${SUMMARY}"
