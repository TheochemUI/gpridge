#!/usr/bin/env bash
# Bench variance-gated acquisition on d016 PET-MAD.
#
# Compares 4 configurations at np=8:
#   (a) MAP no gate (baseline; matches main)
#   (b) MAP with --variance-accept-tau=1e-3
#   (c) LAPLACE no gate
#   (d) LAPLACE with --variance-accept-tau=1e-3
#
# Measures: wall time, elapsed time, endpoint energy, and the number
# of skipped accurate-potential calls (logged by gprd to stderr when
# the gate fires).
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
OUT_DIR="${ROOT}/bench_data/petmad_variance_gate"

TAU="${VARIANCE_GATE_TAU:-1e-3}"
RANKS="${GPR_PETMAD_UQ_RANKS:-8}"
REPS="${GPR_PETMAD_UQ_REPS:-2}"

mkdir -p "${OUT_DIR}"

# Flock-gated against the shared scalapack-bench lock so parallel
# invocations serialise on the scalapack build/run state (two
# concurrent bench runs corrupt summary.txt and race the shared
# build-scalapack-real binary). Shares the lock with
# bench_scalapack_scaling.sh / bench_petmad_uncertainty.sh.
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

SUMMARY="${OUT_DIR}/summary.txt"
: > "${SUMMARY}"

MPI_ENV=(-x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS)

printf '%-18s %-6s %-12s %-12s %-12s %-12s\n' \
    "config" "rep" "elapsed_s" "wall_s" "endpoint_eV" "n_img_evals" \
    | tee -a "${SUMMARY}"

run_one() {
    local label="$1" mode="$2" tau_arg="$3" rep="$4"
    local tag="${label}_rep${rep}"
    local log="${OUT_DIR}/${tag}.log"

    local cmd=(mpirun "${MPI_ENV[@]}" -np "${RANKS}"
               "${BUILD_DIR}/gprd"
               --pos "${PETMAD_DIR}/d016_pos.con"
               --orient "${PETMAD_DIR}/d016_direction.dat"
               --config "${PETMAD_DIR}/d016_params.bin"
               --potential metatomic
               --model "${PETMAD_DIR}/pet-mad-s-v1.5.0.pt"
               --uncertainty-mode "${mode}")
    if [[ "${tau_arg}" != "0" ]]; then
        cmd+=(--variance-accept-tau "${tau_arg}")
    fi

    local start_ns end_ns wall_s elapsed_s endpoint n_img
    start_ns=$(date +%s%N)
    "${cmd[@]}" > "${log}" 2>&1 || true
    end_ns=$(date +%s%N)
    wall_s=$(awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN{printf "%.3f", (e-s)/1e9}')
    elapsed_s=$(grep -oE "Elapsed time:\s*[0-9.]+s" "${log}" | tail -1 | grep -oE "[0-9.]+" || echo "NA")
    endpoint=$(grep -oE "^-7\.[0-9]+|^-8\.[0-9]+" "${log}" | head -1 || echo "NA")
    n_img=$(grep -oE "total number of image evaluations:\s*[0-9]+" "${log}" | tail -1 | grep -oE "[0-9]+" || echo "NA")

    printf '%-18s %-6s %-12s %-12s %-12s %-12s\n' \
        "${label}" "${rep}" "${elapsed_s}" "${wall_s}" "${endpoint}" "${n_img}" \
        | tee -a "${SUMMARY}"
}

for rep in $(seq 1 "${REPS}"); do
    run_one "map_nogate"   map     0     "${rep}"
    run_one "map_tau${TAU}" map    "${TAU}" "${rep}"
    run_one "lap_nogate"   laplace 0     "${rep}"
    run_one "lap_tau${TAU}" laplace "${TAU}" "${rep}"
done

echo "Summary: ${SUMMARY}"
