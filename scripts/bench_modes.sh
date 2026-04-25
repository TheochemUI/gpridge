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
MPI_ENV=(-x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS)

SUMMARY="${OUT_DIR}/summary.txt"
: > "${SUMMARY}"
printf '%-12s %-8s %-6s %-12s %-14s %-8s\n' \
    "system" "mode" "np" "wall_s" "endpoint_eV" "n_img" \
    | tee -a "${SUMMARY}"

PETMAD_ARGS=(
    --pos      "${PETMAD_DIR}/d016_pos.con"
    --orient   "${PETMAD_DIR}/d016_direction.dat"
    --config   "${PETMAD_DIR}/d016_params.bin"
    --potential metatomic
    --model    "${PETMAD_DIR}/pet-mad-s-v1.5.0.pt"
)
CUH2_ARGS=(--potential cuh2)

run_one() {
    local sys="$1" mode="$2" np="$3"
    local tag="${sys}_${mode}_np${np}"
    local log="${LOG_DIR}/${tag}.log"
    local cmd
    if [[ "${sys}" == "cuh2" ]]; then
        cmd=(mpirun "${MPI_ENV[@]}" -np "${np}" "${BUILD_DIR}/gprd"
             "${CUH2_ARGS[@]}" --uncertainty-mode "${mode}")
    else
        cmd=(mpirun "${MPI_ENV[@]}" -np "${np}" "${BUILD_DIR}/gprd"
             "${PETMAD_ARGS[@]}" --uncertainty-mode "${mode}")
    fi
    local start_ns end_ns wall
    start_ns=$(date +%s%N)
    "${cmd[@]}" > "${log}" 2>&1 || true
    end_ns=$(date +%s%N)
    wall=$(awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN{printf "%.3f", (e-s)/1e9}')
    local endpoint
    endpoint=$(grep -aoE '^-[0-9]+\.[0-9]+' "${log}" | head -1 || echo NA)
    local n_img
    n_img=$(grep -aoE 'total number of image evaluations:[ ]*[0-9]+' "${log}" \
            | tail -1 | grep -aoE '[0-9]+' || echo NA)
    printf '%-12s %-8s %-6s %-12s %-14s %-8s\n' \
        "${sys}" "${mode}" "${np}" "${wall}" "${endpoint}" "${n_img}" \
        | tee -a "${SUMMARY}"
}

for sys in cuh2 petmad; do
    for np in 8 16; do
        for mode in map eb svgd; do
            run_one "${sys}" "${mode}" "${np}"
        done
    done
done

# LAPLACE only on PET-MAD (small-data CuH2 wanders; see vault).
for np in 8 16; do
    run_one petmad laplace "${np}"
done

echo "Summary: ${SUMMARY}"
