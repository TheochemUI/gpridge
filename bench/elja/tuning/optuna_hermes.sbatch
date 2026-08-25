#!/usr/bin/env bash
#SBATCH --job-name=opt-herm
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=128G --time=08:00:00
#SBATCH --partition=any_cpu
#SBATCH --output=/users/home/rog32/optherm-%j.out
set -uo pipefail
H=$HOME/var/scratch/2026-08/hermes-uma
source $H/env.sh
R=/users/home/rog32/wt/gpr_optim/elja-final
export LD_LIBRARY_PATH="$R/build-diag2:$R/build-diag2/subprojects/readcon-core/cargo-target/release:$R/build-diag2/subprojects/readcon-db/cargo-target/release:$H_LIBS:${LD_LIBRARY_PATH:-}"
export PATH="$HOME/.local/bin:$PATH"
uv run --script $HOME/hermes_optuna.py \
  --panel singlet_169,singlet_236,singlet_252,singlet_009,doublet_070,singlet_254 \
  --trials 16 --timeout 1800
