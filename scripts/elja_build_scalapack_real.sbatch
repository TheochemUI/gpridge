#!/usr/bin/env bash
# Build gprd/gprn with conda ScaLAPACK. Does not clone or compile SLATE.
#
# Last SLATE-from-source job failed: cmake --parallel followed login
# nproc (96) on an 8-core/32G allocation and LAPACK_GLOBAL could not
# be used as a function. The paper matrix is np=16 ScaLAPACK.
#
# Submit from the worktree (not the July develop checkout):
#   sbatch scripts/elja_build_scalapack_real.sbatch
# Then afterok:
#   sbatch --dependency=afterok:<this> scripts/elja_submit_paper_flux.sbatch
#SBATCH --job-name=gpr-scpk-bin
#SBATCH --partition=any_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=build-scalapack-real-slurm-%j.out
#SBATCH --error=build-scalapack-real-slurm-%j.err
set -euo pipefail

REPO="${GPR_OPTIM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
export PATH="${HOME}/.pixi/bin:${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"

echo "=== scalapack-real start $(date -Iseconds) job=${SLURM_JOB_ID:-none} repo=$REPO cpus=${SLURM_CPUS_PER_TASK:-?} ==="
command -v pixi
command -v git || true
git -C "$REPO" rev-parse --short HEAD
git -C "$REPO" status -sb

pixi run -e scalapack build-scalapack-real

test -x "$REPO/build-scalapack-real/gprd"
test -x "$REPO/build-scalapack-real/gprn"
python3 - <<'PY'
import json
from pathlib import Path
p = Path("build-scalapack-real/meson-info/intro-buildoptions.json")
opts = {x["name"]: x["value"] for x in json.loads(p.read_text())}
print("build_options", {k: opts[k] for k in ("linalg_backend", "deterministic_reductions") if k in opts})
assert opts.get("linalg_backend") == "scalapack", opts.get("linalg_backend")
assert opts.get("deterministic_reductions") is True, opts.get("deterministic_reductions")
PY

echo "=== scalapack-real ok $(date -Iseconds) ==="
