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
set -euo pipefail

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
    --export=ALL,FLUX_BENCH_ROOT="$HERE",FLUX_SBATCH_CPUS="$CPUS",FLUX_RESULTS_DIR="$RESULTS_DIR" \
    --output="${HERE}/${RESULTS_DIR}/slurm-%j.out" \
    --error="${HERE}/${RESULTS_DIR}/slurm-%j.err" \
    "$SELF" "$CONFIG" "${EXTRA_SNAKE[@]}"
fi

HERE=$(bench_root)
cd "$HERE"
RESULTS_DIR=${FLUX_RESULTS_DIR:-results_flux_smoke}
mkdir -p "$RESULTS_DIR"

# /tmp is a small shared tmpfs on some hosts. pixi writes its activation
# script there and an in-process quantum-chemistry oracle writes GA scratch
# files there, and both answer a full filesystem by aborting the job rather
# than by returning an error the driver can act on. Keep both on the same
# filesystem as the results.
export TMPDIR=${FLUX_TMPDIR:-${HERE}/${RESULTS_DIR}/tmp}
mkdir -p "$TMPDIR"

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
flux start --test-size="$SLOTS" \
  snakemake all \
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
