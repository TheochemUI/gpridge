#!/usr/bin/env bash
# Outer Slurm allocation + Flux instance + Snakemake flux executor.
#
# Usage (from bench/elja on a Slurm host):
#   sbatch scripts/sbatch_flux_in_slurm.sh [CONFIG.yaml] [extra snakemake args...]
#
# Default config: examples/baker_flux_smoke/config.yaml
# Environment overrides:
#   FLUX_SBATCH_PARTITION  (default: cpu)
#   FLUX_SBATCH_NTASKS     (default: 16)
#   FLUX_SBATCH_TIME       (default: 04:00:00)
#   FLUX_SBATCH_MEM        (default: 32G)
#   FLUX_SNAKE_JOBS        (default: 4)  -- concurrent flux jobs
#
# Raising FLUX_SNAKE_JOBS past a handful buys nothing on the GP arm and
# costs convergence. The stable-basis eigensolve is memory-bandwidth
# bound, not CPU bound, so concurrent cells contend for bandwidth long
# before they contend for cores. Measured on baker_08_formyloxyethyl,
# mean pt_refit per outer, one cell alone against the same cell inside a
# 24-wide run (node load 7.87 of 64, OPENBLAS_NUM_THREADS=1, and only
# FOUR cells actually resident): ntrain 40-59 1.37 s vs 5.25, 60-79 3.96
# vs 14.10, 80-99 7.68 vs 31.79, 100-119 14.05 vs 56.36. Four concurrent
# cells each running about four times slower is flat throughput, so the
# width is free only in the sense that it moves no work -- what it does
# move is every cell past the per-cell budget in parity, turning results
# into timeouts. Keep this small.
#   FLUX_SNAKE_TARGET      (default: all) -- snakemake target rule
set -euo pipefail

export PATH="${HOME}/.pixi/bin:${HOME}/.local/bin:${PATH}"

CONFIG=${1:-examples/baker_flux_smoke/config.yaml}
shift || true
EXTRA_SNAKE=("$@")

PARTITION=${FLUX_SBATCH_PARTITION:-cpu}
# Allocation size in *slots* for Flux to farm. One Slurm task owns the
# flux broker; do not set ntasks==slots or srun will start one flux per rank.
CPUS=${FLUX_SBATCH_CPUS:-16}
WALL=${FLUX_SBATCH_TIME:-04:00:00}
MEM=${FLUX_SBATCH_MEM:-32G}
SNAKE_JOBS=${FLUX_SNAKE_JOBS:-4}
RESULTS_DIR=${FLUX_RESULTS_DIR:-results_flux_smoke}
# Back-compat alias
if [[ -n "${FLUX_SBATCH_NTASKS:-}" ]]; then
  CPUS=$FLUX_SBATCH_NTASKS
fi

# Workdir must not depend on $0: sbatch copies the script into the spool
# tree, so dirname "$0" is not the repo. Prefer SLURM_SUBMIT_DIR (cwd at
# sbatch time) or an explicit FLUX_BENCH_ROOT.
bench_root() {
  if [[ -n "${FLUX_BENCH_ROOT:-}" ]]; then
    cd "$FLUX_BENCH_ROOT" && pwd
  elif [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    cd "$SLURM_SUBMIT_DIR" && pwd
  else
    cd "$(dirname "$0")/.." && pwd
  fi
}

# When already inside a batch job, run directly; otherwise re-exec under sbatch.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  HERE=$(bench_root)
  mkdir -p "${HERE}/${RESULTS_DIR}"
  export FLUX_BENCH_ROOT="$HERE"
  export FLUX_RESULTS_DIR="$RESULTS_DIR"
  # Absolute path to this launcher so the batch step re-execs the same file.
  SELF=$(readlink -f "$0")
  exec sbatch \
    --job-name=baker-flux \
    --partition="$PARTITION" \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="$CPUS" \
    --mem="$MEM" \
    --time="$WALL" \
    --chdir="$HERE" \
    --export=ALL,FLUX_BENCH_ROOT="$HERE",FLUX_SBATCH_CPUS="$CPUS",FLUX_RESULTS_DIR="$RESULTS_DIR",FLUX_SNAKE_TARGET="${FLUX_SNAKE_TARGET:-all}" \
    --output="${HERE}/${RESULTS_DIR}/slurm-%j.out" \
    --error="${HERE}/${RESULTS_DIR}/slurm-%j.err" \
    "$SELF" "$CONFIG" "${EXTRA_SNAKE[@]}"
fi

HERE=$(bench_root)
cd "$HERE"
RESULTS_DIR=${FLUX_RESULTS_DIR:-results_flux_smoke}
mkdir -p "$RESULTS_DIR"

# Prefer orchestrator pixi env (flux + snakemake), fall back to PATH.
# shell-hook sources bash completions that reference unset zsh vars; drop
# nounset only around the hook so `set -euo pipefail` stays for the rest.
if command -v pixi >/dev/null 2>&1; then
  set +u
  # shellcheck disable=SC1091
  eval "$(pixi shell-hook -e flux 2>/dev/null || pixi shell-hook 2>/dev/null || true)"
  set -u
fi
# Absolute fallback if shell-hook failed to put flux/snakemake on PATH.
if ! command -v flux >/dev/null 2>&1; then
  PIXI_FLUX="${HERE}/.pixi/envs/flux/bin"
  if [[ -x "${PIXI_FLUX}/flux" ]]; then
    export PATH="${PIXI_FLUX}:${PATH}"
  fi
fi

SLOTS=${FLUX_SBATCH_CPUS:-${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK:-4}}}
echo "=== flux-in-slurm start $(date -Iseconds) job=${SLURM_JOB_ID} cpus=${SLOTS} ==="
echo "CONFIG=$CONFIG SNAKE_JOBS=$SNAKE_JOBS"
command -v flux
command -v snakemake
flux --version || true

# Snakemake 9.25 reports only the last --configfile in Config file(s)
# and drops earlier CLI overlays. Fold CONFIG plus any extra
# --configfile into one YAML so paper_campaign.yaml cannot vanish
# behind flux_in_slurm.yaml.
MERGED="$RESULTS_DIR/merged-snakemake-config.yaml"
NEW_EXTRA=()
MERGE_FILES=("$CONFIG")
_i=0
while [[ $_i -lt ${#EXTRA_SNAKE[@]} ]]; do
  if [[ ${EXTRA_SNAKE[$_i]} == --configfile && $((_i + 1)) -lt ${#EXTRA_SNAKE[@]} ]]; then
    MERGE_FILES+=("${EXTRA_SNAKE[$((_i + 1))]}")
    _i=$((_i + 2))
    continue
  fi
  NEW_EXTRA+=("${EXTRA_SNAKE[$_i]}")
  _i=$((_i + 1))
done
python3 - "$MERGED" "${MERGE_FILES[@]}" <<'PY'
import sys
from copy import deepcopy
from pathlib import Path

try:
    import yaml
except ImportError:
    raise SystemExit("pyyaml required to merge snakemake --configfile overlays")


def deep_merge(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        out = dict(left)
        for key, value in right.items():
            out[key] = (
                deep_merge(out[key], value) if key in out else deepcopy(value)
            )
        return out
    return deepcopy(right)


out_path = Path(sys.argv[1])
merged = {}
for raw in sys.argv[2:]:
    data = yaml.safe_load(Path(raw).read_text()) or {}
    merged = deep_merge(merged, data)
out_path.write_text(yaml.safe_dump(merged, sort_keys=False))
print(out_path)
PY
CONFIG="$MERGED"
EXTRA_SNAKE=("${NEW_EXTRA[@]}")
echo "MERGED_CONFIG=$CONFIG files=${MERGE_FILES[*]}"

# Drop stale locks from prior kill/power-loss / multi-rank races.
snakemake --unlock --configfile "$CONFIG" >/dev/null 2>&1 || true

# One Flux broker for the whole allocation. Do NOT srun across --ntasks>1
# with flux start as the command: that starts one snakemake per rank and
# deadlocks on .snakemake locks. Single-node: flux --test-size=SLOTS.
# Multi-node (later): srun --ntasks-per-node=1 flux start ...
export FLUX_F58_FORCE_ASCII=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1

set +e
# Flux plugin maps resources.runtime -> Jobspec duration in *seconds*
# (Slurm plugin uses minutes). Default 20h so pet-mad-s Baker trials are
# not killed mid-flight (7200s expired job 2001 after only 1/24 complete).
# Override via FLUX_DEFAULT_RUNTIME (seconds) when the config rule runtime
# is absent; rule-level resources.default_runtime still wins when present.
DEF_RUNTIME=${FLUX_DEFAULT_RUNTIME:-72000}
DEF_MEM=${FLUX_DEFAULT_MEM_MB:-8000}
SNAKE_TARGET=${FLUX_SNAKE_TARGET:-all}
flux start --test-size="$SLOTS" \
  snakemake "$SNAKE_TARGET" \
    --configfile "$CONFIG" \
    --executor flux \
    --jobs "$SNAKE_JOBS" \
    --latency-wait 10 \
    --restart-times 0 \
    --rerun-incomplete \
    --keep-going \
    --keep-incomplete \
    --printshellcmds \
    --default-resources "runtime=${DEF_RUNTIME}" "mem_mb=${DEF_MEM}" \
    "${EXTRA_SNAKE[@]}"
rc=$?
set -e

echo "=== flux-in-slurm end $(date -Iseconds) rc=$rc ==="
exit "$rc"
