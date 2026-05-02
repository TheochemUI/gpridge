#!/usr/bin/env bash
# Focused bench: PSIS-Laplace vs slice-Laplace on PET-MAD d016 at np=16.
# Both runs force --variance-accept-tau-relative 1e-4 so the slice/PSIS
# burst actually fires (default cheap-mean dispatch routes to MAP and
# the cache never builds). Reports wall, endpoint, and the gap.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
OUT_DIR="${ROOT}/bench_data/psis_laplace"
LOG_DIR="${OUT_DIR}/logs"
NP="${NP:-16}"
HOPT="${HOPT:-scg}"
TAU="${TAU:-1e-4}"
TIMEOUT_S="${TIMEOUT_S:-180}"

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

PETMAD_ARGS=(
    --pos      "${PETMAD_DIR}/d016_pos.con"
    --orient   "${PETMAD_DIR}/d016_direction.dat"
    --config   "${PETMAD_DIR}/d016_params.bin"
    --potential metatomic
    --model    "${PETMAD_DIR}/pet-mad-s-v1.5.0.pt"
)

SUMMARY="${OUT_DIR}/summary.txt"
: > "${SUMMARY}"
printf '%-22s %-6s %-6s %-12s %-14s %-8s\n' \
    "config" "np" "hopt" "wall_s" "endpoint_eV" "n_img" \
    | tee -a "${SUMMARY}"

run_one() {
    local label="$1"; shift
    local extra=("$@")
    local log="${LOG_DIR}/${label}_np${NP}.log"
    local cmd=(setsid mpirun "${MPI_ENV[@]}" -np "${NP}" "${BUILD_DIR}/gprd"
               "${PETMAD_ARGS[@]}"
               --uncertainty-mode "laplace-slice"
               --hyperparameter-mode "${HOPT}"
               --variance-accept-tau-relative "${TAU}"
               "${extra[@]}")
    local start_ns end_ns wall rc=0
    start_ns=$(date +%s%N)
    "${cmd[@]}" > "${log}" 2>&1 &
    local sid_pid=$!
    local elapsed=0
    while kill -0 "${sid_pid}" 2>/dev/null; do
        if [[ "${elapsed}" -ge "${TIMEOUT_S}" ]]; then
            kill -KILL -- "-${sid_pid}" 2>/dev/null || true
            sleep 1
            rc=124
            break
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
    if [[ "${rc}" == 0 ]]; then wait "${sid_pid}" || rc=$?; else wait "${sid_pid}" 2>/dev/null || true; fi
    end_ns=$(date +%s%N)
    wall=$(awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN{printf "%.3f", (e-s)/1e9}')
    if [[ "${rc}" == "124" || "${rc}" == "137" ]]; then wall="TIMEOUT"; fi
    local endpoint
    endpoint=$(grep -aoE '^-[0-9]+\.[0-9]+' "${log}" | head -1 || echo NA)
    local n_img
    n_img=$(grep -aoE 'total number of image evaluations:[ ]*[0-9]+' "${log}" \
            | tail -1 | grep -aoE '[0-9]+' || echo NA)
    printf '%-22s %-6s %-6s %-12s %-14s %-8s\n' \
        "${label}" "${NP}" "${HOPT}" "${wall}" "${endpoint}" "${n_img}" \
        | tee -a "${SUMMARY}"
}

run_map() {
    local label="map_baseline"
    local log="${LOG_DIR}/${label}_np${NP}.log"
    local cmd=(setsid mpirun "${MPI_ENV[@]}" -np "${NP}" "${BUILD_DIR}/gprd"
               "${PETMAD_ARGS[@]}"
               --uncertainty-mode "map"
               --hyperparameter-mode "${HOPT}")
    local start_ns end_ns wall rc=0 sid_pid elapsed=0
    start_ns=$(date +%s%N)
    "${cmd[@]}" > "${log}" 2>&1 &
    sid_pid=$!
    while kill -0 "${sid_pid}" 2>/dev/null; do
        if [[ "${elapsed}" -ge "${TIMEOUT_S}" ]]; then
            kill -KILL -- "-${sid_pid}" 2>/dev/null || true
            sleep 1
            rc=124
            break
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
    if [[ "${rc}" == 0 ]]; then wait "${sid_pid}" || rc=$?; else wait "${sid_pid}" 2>/dev/null || true; fi
    end_ns=$(date +%s%N)
    wall=$(awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN{printf "%.3f", (e-s)/1e9}')
    if [[ "${rc}" == "124" || "${rc}" == "137" ]]; then wall="TIMEOUT"; fi
    local endpoint n_img
    endpoint=$(grep -aoE '^-[0-9]+\.[0-9]+' "${log}" | head -1 || echo NA)
    n_img=$(grep -aoE 'total number of image evaluations:[ ]*[0-9]+' "${log}" \
            | tail -1 | grep -aoE '[0-9]+' || echo NA)
    printf '%-22s %-6s %-6s %-12s %-14s %-8s\n' \
        "${label}" "${NP}" "${HOPT}" "${wall}" "${endpoint}" "${n_img}" \
        | tee -a "${SUMMARY}"
}

# MAP baseline (no variance-gate path so the bare wall stands)
run_map

# Slice-Laplace with variance gate enabled (the broken-endpoint baseline)
run_one "slice_gate" --use-psis-laplace false

# PSIS-Laplace with variance gate enabled
run_one "psis_gate" --use-psis-laplace true

echo "Summary: ${SUMMARY}"
