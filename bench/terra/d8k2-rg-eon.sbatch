#!/usr/bin/env bash
#SBATCH --job-name=d8k2-rg-eon
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=d8k2-%j.out
set -euo pipefail
echo "host=$(hostname) job=$SLURM_JOB_ID"
# Slurm spools the batch file; the submission directory identifies its checkout.
SRC="$(git -C "${GPRIDGE_ROOT:-${SLURM_SUBMIT_DIR:-$(dirname "$0")}}" rev-parse --show-toplevel)" || exit 2
# Worktrees default below the repository; the eOn checkout defaults beside it.
WT="${GPRIDGE_WORKTREE_ROOT:-$SRC/.worktrees}/d8k2"
EON_RELAX_ROOT="${EON_RELAX_ROOT:-$SRC/../eOn-relax-4prf}"
PLUGIN="${GPR_EON_RELAX_ENGINE:-$EON_RELAX_ROOT/bbdir/client/libeon_relax_engine.so}"
if [ ! -e "$WT/.git" ]; then
  git -C "$SRC" fetch origin feat/activegp-predict-hotpath
  git -C "$SRC" worktree add "$WT" origin/feat/activegp-predict-hotpath
fi
cd "$WT"
git fetch origin feat/activegp-predict-hotpath
git checkout -B feat/activegp-predict-hotpath origin/feat/activegp-predict-hotpath
echo "HEAD=$(git rev-parse --short HEAD) $(git log -1 --format=%s)"
export CONDA_PREFIX="$SRC/.pixi/envs/default"
export PATH="$CONDA_PREFIX/bin:$HOME/.pixi/bin:$HOME/.local/bin:$PATH"
export PKG_CONFIG_PATH="$CONDA_PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ -d bbdir-d8k2 ]; then
  meson setup --reconfigure bbdir-d8k2 -Dwith_tests=true || meson setup --wipe bbdir-d8k2 -Dwith_tests=true
else
  meson setup bbdir-d8k2 -Dwith_tests=true
fi
meson compile -C bbdir-d8k2 test_eon_relax_client test_rg_eon_neb_engine test_gpr_mean_potential
export GPR_EON_RELAX_ENGINE="$PLUGIN"
meson test -C bbdir-d8k2 test_eon_relax_client test_rg_eon_neb_engine test_gpr_mean_potential --print-errorlogs
echo D8K2_OK
