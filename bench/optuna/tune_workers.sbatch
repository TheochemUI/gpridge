#!/usr/bin/env bash
# Terra Slurm worker array for the Optuna GPRD study. Each array task is
# one worker sharing the same journal storage; TPE coordinates through it.
#
#   sbatch --array=0-2 bench/optuna/tune_workers.sbatch
#
#SBATCH --job-name=gprdtune
#SBATCH --partition=long
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x_%A_%a.out
set -uo pipefail
ROOT=${ROOT:-$HOME/Git/Github/TheochemUI/gpr_optim}
TRIALS=${TRIALS:-40}
JOBS=${JOBS:-8}
STUDY=${STUDY:-gprd-tune-v1}
export TMPDIR=$HOME/tmpbuild
mkdir -p "$TMPDIR"
PY=$ROOT/.pixi/envs/scalapack/bin/python3
exec "$PY" "$ROOT/bench/optuna/tune_gprd.py" \
    --study "$STUDY" --trials "$TRIALS" --jobs "$JOBS"
