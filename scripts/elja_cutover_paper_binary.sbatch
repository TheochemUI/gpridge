#!/usr/bin/env bash
# Stop the live paper Flux job, install a side-built ScaLAPACK binary
# tree, archive the mixed old-binary results, and resubmit the 548-cell
# matrix. Submit with --dependency=afterok:<build>.
#
# Required env:
#   GPR_OPTIM_REPO          campaign worktree (contains the live binaries)
#   GPR_NEW_BUILD_REPO      worktree that owns the new meson build
#   GPR_SCALAPACK_BUILD_DIR build dir name inside GPR_NEW_BUILD_REPO
#   PAPER_JOBID             live Slurm job to scancel (1790983)
#SBATCH --job-name=paper-cutover
#SBATCH --partition=any_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=paper-cutover-%j.out
#SBATCH --error=paper-cutover-%j.err
set -euo pipefail

REPO="${GPR_OPTIM_REPO:?set GPR_OPTIM_REPO to the campaign worktree}"
NEW_REPO="${GPR_NEW_BUILD_REPO:?set GPR_NEW_BUILD_REPO}"
BUILD_DIR="${GPR_SCALAPACK_BUILD_DIR:-build-scalapack-real}"
LIVE_JOB="${PAPER_JOBID:?set PAPER_JOBID to the running paper Flux job}"
export PATH="${HOME}/.pixi/bin:${HOME}/.local/bin:${PATH}"

NEW_GPRD="$NEW_REPO/$BUILD_DIR/gprd"
NEW_GPRN="$NEW_REPO/$BUILD_DIR/gprn"
if [[ ! -x "$NEW_GPRD" || ! -x "$NEW_GPRN" ]]; then
  echo "missing new binaries: $NEW_GPRD $NEW_GPRN" >&2
  exit 2
fi
strings -a "$NEW_REPO/$BUILD_DIR/libgpr_optim.so" | grep -F -q "Warm-start trust update accepted at SCG"
strings -a "$NEW_REPO/$BUILD_DIR/libgpr_optim.so" | grep -F -q "Saddle energy (eV):"
strings -a "$NEW_REPO/$BUILD_DIR/libgpr_optim.so" | grep -F -q "distributed_symmetric_eigen"

echo "=== cutover start $(date -Iseconds) live=$LIVE_JOB repo=$REPO new=$NEW_REPO/$BUILD_DIR ==="
git -C "$NEW_REPO" rev-parse --short HEAD
ls -l "$NEW_GPRD" "$NEW_GPRN"

if [[ -n "$(squeue -j "$LIVE_JOB" -h -o %T 2>/dev/null || true)" ]]; then
  scancel "$LIVE_JOB"
  echo "scancel $LIVE_JOB"
  for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
    if [[ -z "$(squeue -j "$LIVE_JOB" -h -o %T 2>/dev/null || true)" ]]; then
      break
    fi
    sleep 8
  done
fi

git -C "$REPO" fetch origin
git -C "$REPO" checkout -f --detach origin/main
git -C "$REPO" rev-parse --short HEAD

DEST="$REPO/build-scalapack-real"
mkdir -p "$DEST"
rsync -a --delete "$NEW_REPO/$BUILD_DIR/" "$DEST/"
test -x "$DEST/gprd"
test -x "$DEST/gprn"
strings -a "$DEST/libgpr_optim.so" | grep -F -q "Warm-start trust update accepted at SCG"
strings -a "$DEST/libgpr_optim.so" | grep -F -q "Saddle energy (eV):"
strings -a "$DEST/libgpr_optim.so" | grep -F -q "distributed_symmetric_eigen"

RES="$REPO/bench/repro/results/paper_hssvd_full_oie_np16"
if [[ -d "$RES" ]]; then
  ARCHIVE="${RES}.pre-scgfix-${LIVE_JOB}"
  if [[ -e "$ARCHIVE" ]]; then
    ARCHIVE="${ARCHIVE}-$(date +%s)"
  fi
  mv "$RES" "$ARCHIVE"
  echo "archived $RES -> $ARCHIVE"
fi
mkdir -p "$RES"

cd "$REPO"
sbatch scripts/elja_submit_paper_flux.sbatch
echo "=== cutover ok $(date -Iseconds) ==="
