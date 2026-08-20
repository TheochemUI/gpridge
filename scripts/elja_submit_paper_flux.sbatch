#!/usr/bin/env bash
# Paper 548-cell Flux-in-Slurm submit. Requires gprd/gprn in
# build-scalapack-real from scripts/elja_build_scalapack_real.sbatch.
#
# Cwd at sbatch time must be the repo root of the worktree so
# SLURM_SUBMIT_DIR/bench/elja is the orchestrator tree. Do not submit
# from the July develop checkout.
#SBATCH --job-name=paper-flux
#SBATCH --partition=any_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=paper-flux-submit-%j.out
#SBATCH --error=paper-flux-submit-%j.err
set -euo pipefail

REPO="${GPR_OPTIM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
export PATH="${HOME}/.local/bin:${PATH}"

GPRD="$REPO/build-scalapack-real/gprd"
GPRN="$REPO/build-scalapack-real/gprn"
if [[ ! -x "$GPRD" || ! -x "$GPRN" ]]; then
  echo "missing binaries: $GPRD $GPRN" >&2
  exit 2
fi

echo "=== paper flux submit $(date -Iseconds) repo=$REPO ==="
ls -l "$GPRD" "$GPRN"

cd "$REPO/bench/elja"
export FLUX_BENCH_ROOT="$REPO/bench/elja"
export FLUX_RESULTS_DIR=../repro/results/paper_hssvd_full_oie_np16
export FLUX_SBATCH_CPUS="${FLUX_SBATCH_CPUS:-32}"
export FLUX_SBATCH_TIME="${FLUX_SBATCH_TIME:-2-00:00:00}"
export FLUX_SNAKE_JOBS="${FLUX_SNAKE_JOBS:-8}"
export FLUX_SBATCH_PARTITION="${FLUX_SBATCH_PARTITION:-any_cpu}"
export FLUX_SBATCH_MEM="${FLUX_SBATCH_MEM:-64G}"

# The launcher re-execs under sbatch when SLURM_JOB_ID is set, so
# clear the submit-wrapper job id for the inner allocation.
env -u SLURM_JOB_ID -u SLURM_JOBID \
  bash scripts/sbatch_flux_in_slurm.sh \
    ../repro/config/paper_campaign.yaml \
    --configfile ../repro/config/flux_in_slurm.yaml
