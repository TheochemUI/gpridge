#!/usr/bin/env bash
# perf record + flamegraph.pl wrapper for the layered RFF dimer hot
# path. Captures three configs (MAP / +INLA-Delta / +RFF D_rff=512)
# and renders an SVG flamegraph for each into
# .pixi/profilers/reports/flamegraph-rff/.
#
# Single-rank (np=1) so the perf samples line up with the local
# binary's debug symbols. The Threadripper at np=1 keeps the
# accurate-eval cost large enough that the per-call mean predict
# shows up clearly in the flamegraph (at np=16 the predict is buried
# under MPI traffic; this profile is for the per-function CPU
# breakdown, not the parallel scaling story).
#
# Requires:
#   - perf (linux-tools-common; available on Ubuntu hosts)
#   - flamegraph.pl (clone https://github.com/brendangregg/FlameGraph
#     if not on PATH; the script falls back to a stackcollapse pipe)
set -euo pipefail

if [[ -n "${PIXI_PROJECT_ROOT:-}" ]]; then
    ROOT="${PIXI_PROJECT_ROOT}"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi

BUILD_DIR="${BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${ROOT}/bench_data/petmad"
OUT_DIR="${GPR_FLAMEGRAPH_OUT_DIR:-${ROOT}/.pixi/profilers/reports/flamegraph-rff}"
PERF_FREQ="${GPR_FLAMEGRAPH_HZ:-997}"
NP="${NP:-1}"

mkdir -p "${OUT_DIR}"

if ! command -v perf >/dev/null 2>&1; then
    echo "perf not on PATH. On Ubuntu: sudo apt install linux-tools-generic" >&2
    exit 1
fi

# Locate or download flamegraph.pl + stackcollapse-perf.pl.
FG_DIR="${GPR_FLAMEGRAPH_DIR:-${ROOT}/.pixi/profilers/FlameGraph}"
if [[ ! -x "${FG_DIR}/flamegraph.pl" ]]; then
    echo "Fetching FlameGraph into ${FG_DIR}" >&2
    git clone --depth 1 https://github.com/brendangregg/FlameGraph "${FG_DIR}"
fi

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
    if cand.exists(): dirs.append(cand / "lib")
    elif base.exists():
        for c in sorted(base.glob("torch-*")):
            if c.is_dir(): dirs.append(c / "lib")
for d in dirs:
    if d.exists(): print(d)
PY
}
LIB_DIRS="$(write_lib_dirs | paste -sd: -)"
if [[ -n "${LIB_DIRS}" ]]; then
    export LD_LIBRARY_PATH="${LIB_DIRS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PETMAD_ARGS=(
    --pos      "${PETMAD_DIR}/d016_pos.con"
    --orient   "${PETMAD_DIR}/d016_direction.dat"
    --config   "${PETMAD_DIR}/d016_params.bin"
    --potential metatomic
    --model    "${PETMAD_DIR}/pet-mad-s-v1.5.0.pt"
)

profile_one() {
    local label="$1"; shift
    local extra=("$@")
    local data_file="${OUT_DIR}/perf_${label}.data"
    local svg_file="${OUT_DIR}/flame_${label}.svg"
    local folded_file="${OUT_DIR}/folded_${label}.txt"
    local stdout_log="${OUT_DIR}/run_${label}.log"

    echo ">>> profiling ${label}" >&2
    perf record -F "${PERF_FREQ}" -g --call-graph=dwarf \
        -o "${data_file}" -- \
        mpirun -np "${NP}" --bind-to none \
            "${BUILD_DIR}/gprd" \
            "${PETMAD_ARGS[@]}" \
            --hyperparameter-mode scg \
            "${extra[@]}" \
        > "${stdout_log}" 2>&1 || true

    perf script -i "${data_file}" 2>/dev/null \
        | "${FG_DIR}/stackcollapse-perf.pl" > "${folded_file}"
    "${FG_DIR}/flamegraph.pl" \
        --title "${label} (PET-MAD d016, np=${NP})" \
        --colors=java \
        "${folded_file}" > "${svg_file}"
    echo "    wrote ${svg_file}" >&2
}

profile_one "map"      --uncertainty-mode map
profile_one "delta"    --uncertainty-mode laplace-slice \
    --use-psis-laplace true --use-delta-method true
profile_one "rff512"   --uncertainty-mode laplace-slice \
    --use-psis-laplace true --use-delta-method true --rff-features 512

echo "Flamegraphs in: ${OUT_DIR}" >&2
ls -la "${OUT_DIR}/flame_*.svg" 2>&1 || true
