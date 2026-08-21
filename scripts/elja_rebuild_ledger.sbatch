#!/usr/bin/env bash
# Incremental ninja of the scgfix worktree onto origin/main.
# Does not touch the live campaign binaries under main/build-scalapack-real.
#SBATCH --job-name=gpr-ledger-rb
#SBATCH --partition=any_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/users/home/rog32/wt/gpr_optim/scgfix/ledger-rebuild-%j.out
#SBATCH --error=/users/home/rog32/wt/gpr_optim/scgfix/ledger-rebuild-%j.err
set -euo pipefail
export PATH="/usr/bin:/bin:${HOME}/.pixi/bin:${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"
MAIN="${GPR_OPTIM_REPO:-/users/home/rog32/wt/gpr_optim/main}"
FIX="${GPR_NEW_BUILD_REPO:-/users/home/rog32/wt/gpr_optim/scgfix}"
git -C "$FIX" fetch origin
git -C "$FIX" checkout -f --detach origin/main
ln -sfn "$MAIN/.pixi" "$FIX/.pixi"
cd "$FIX"
pixi run -e scalapack -- ninja -C build-scalapack-real -j "${SLURM_CPUS_PER_TASK:-8}" gprd gprn
LIB="$FIX/build-scalapack-real/libgpr_optim.so"
grep -a -F -q "Saddle energy (eV):" "$LIB"
grep -a -F -q "Saddle energy zero-level (eV):" "$LIB"
grep -a -F -q "provider oracle count is smaller than completed attempts (" "$LIB"
test -x "$FIX/build-scalapack-real/gprd"
echo "REBUILD_OK $(git -C "$FIX" rev-parse --short HEAD)"
