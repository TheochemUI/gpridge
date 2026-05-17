#!/usr/bin/env bash
# Per-trial bench wrapper invoked by the run_one_trial Snakemake rule.
#
# Stages a clean env (libtorch + metatensor + vesin RPATHs, single-threaded
# BLAS / OMP), runs `mpirun -np <ranks> gprd <args>` from the repo root with a
# wall timer, then greps the log for Elapsed time / image evals / endpoint
# energy and writes the result as JSON next to the log.
set -euo pipefail

usage() {
    cat <<EOF >&2
Usage: $0 --repo PATH --build-dir DIR --pixi-env NAME \\
          --ranks N --system NAME --cfg NAME --trial T \\
          --log PATH --json PATH \\
          --sys-args "<...>" --cfg-flags "<...>"
EOF
    exit 2
}

REPO="" BUILD_DIR="" PIXI_ENV="" RANKS="" SYSTEM="" CFG="" TRIAL=""
LOG="" JSON="" SYS_ARGS="" CFG_FLAGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)       REPO=$2; shift 2 ;;
        --build-dir)  BUILD_DIR=$2; shift 2 ;;
        --pixi-env)   PIXI_ENV=$2; shift 2 ;;
        --ranks)      RANKS=$2; shift 2 ;;
        --system)     SYSTEM=$2; shift 2 ;;
        --cfg)        CFG=$2; shift 2 ;;
        --trial)      TRIAL=$2; shift 2 ;;
        --log)        LOG=$2; shift 2 ;;
        --json)       JSON=$2; shift 2 ;;
        --sys-args)   SYS_ARGS=$2; shift 2 ;;
        --cfg-flags)  CFG_FLAGS=$2; shift 2 ;;
        *) usage ;;
    esac
done

for v in REPO BUILD_DIR PIXI_ENV RANKS SYSTEM CFG TRIAL LOG JSON SYS_ARGS CFG_FLAGS; do
    [[ -z "${!v}" ]] && { echo "missing --$v" >&2; usage; }
done

mkdir -p "$(dirname "$LOG")" "$(dirname "$JSON")"

# Resolve pixi: snakemake's slurm executor strips the parent shell PATH, so
# pixi may not be on PATH inside the sbatch job. Fall back to the canonical
# ~/.pixi/bin install.
PIXI="${PIXI:-$(command -v pixi || echo "$HOME/.pixi/bin/pixi")}"
if ! [[ -x "$PIXI" ]]; then
    echo "pixi not found (tried PATH and $HOME/.pixi/bin/pixi); set PIXI=/path/to/pixi" >&2
    exit 4
fi

cd "$REPO"

# Compose the LD_LIBRARY_PATH the same way every other bench script in this
# repo does -- glob torch's actual subdirectory under metatensor/metatomic
# instead of guessing a version suffix.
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

LIB_DIRS="$("$PIXI" run -e "$PIXI_ENV" bash -c "$(declare -f write_lib_dirs); write_lib_dirs" | paste -sd: -)"
export LD_LIBRARY_PATH="${LIB_DIRS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
# Alpha-K paths on by default (production default; matches paper).
export GPR_ALPHA_K_GG=1 GPR_ALPHA_K_LAPLACE=1

GPRD="$REPO/$BUILD_DIR/gprd"
if [[ ! -x "$GPRD" ]]; then
    echo "gprd binary not found at $GPRD; build it first" >&2
    exit 3
fi

START_NS=$(date +%s%N)
# Run under pixi env so the binary's runtime deps (libtorch ABI, MPI libs)
# match what was used at build time. setsid + a kill-after timer is what
# the existing scripts/bench_psis_autoenable.sh does for hung jobs; let
# slurm's wall-time kill us instead, this script is sbatch-wrapped.
set +e
"$PIXI" run -e "$PIXI_ENV" bash -c "
    OMPI_MCA_btl='^ofi' mpirun \
        -x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x HDF5_USE_FILE_LOCKING \
        -x GPR_ALPHA_K_GG -x GPR_ALPHA_K_LAPLACE \
        -np $RANKS '$GPRD' $SYS_ARGS $CFG_FLAGS
" >"$LOG" 2>&1
RC=$?
set -e
END_NS=$(date +%s%N)
WALL_S=$(awk -v s="$START_NS" -v e="$END_NS" 'BEGIN{printf "%.3f", (e-s)/1e9}')

# Parsing. Prefer gprd's own "Elapsed time" line; fall back to the wall timer.
INTERNAL_WALL=$(grep -aoE 'Elapsed time:[[:space:]]*[0-9.]+' "$LOG" | tail -1 | awk '{print $NF}' || true)
[[ -z "${INTERNAL_WALL:-}" ]] && INTERNAL_WALL="$WALL_S"

EVALS=$(grep -aoE 'total number of image evaluations:[[:space:]]*[0-9]+' "$LOG" | tail -1 | grep -aoE '[0-9]+' || echo "null")
ENDPOINT=$(grep -aoE '^-[0-9]+\.[0-9]+' "$LOG" | head -1 || echo "null")

# Emit JSON. Stick to plain printf to avoid pulling in python on every job.
{
    printf '{'
    printf '"system":"%s",' "$SYSTEM"
    printf '"config":"%s",' "$CFG"
    printf '"ranks":%s,' "$RANKS"
    printf '"trial":%s,' "$TRIAL"
    printf '"wall_external_s":%s,' "$WALL_S"
    printf '"wall_internal_s":%s,' "$INTERNAL_WALL"
    printf '"evals":%s,' "${EVALS:-null}"
    printf '"endpoint_eV":%s,' "${ENDPOINT:-null}"
    printf '"rc":%s,' "$RC"
    printf '"hostname":"%s",' "$(hostname)"
    printf '"slurm_jobid":"%s"' "${SLURM_JOB_ID:-NA}"
    printf '}\n'
} > "$JSON"

# Non-zero rc propagates so Snakemake marks the job failed; the JSON still
# exists for the aggregator to surface the failure.
exit "$RC"
