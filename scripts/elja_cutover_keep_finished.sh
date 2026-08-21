#!/usr/bin/env bash
# Install scgfix binaries onto the campaign tree, keep finished JSON,
# remint incomplete cells, resubmit Flux.
set -eu
export PATH="${HOME}/.pixi/bin:${HOME}/.local/bin:${PATH}"
MAIN="${GPR_OPTIM_REPO:-/users/home/rog32/wt/gpr_optim/main}"
FIX="${GPR_NEW_BUILD_REPO:-/users/home/rog32/wt/gpr_optim/scgfix}"
LIVE_JOB="${PAPER_JOBID:-1791069}"
LIB="$FIX/build-scalapack-real/libgpr_optim.so"
test -x "$FIX/build-scalapack-real/gprd"
grep -a -F -q "Saddle energy (eV):" "$LIB"

if squeue -j "$LIVE_JOB" -h -o %T 2>/dev/null | grep -q .; then
  scancel "$LIVE_JOB"
  echo "scancel $LIVE_JOB"
  i=0
  while squeue -j "$LIVE_JOB" -h -o %T 2>/dev/null | grep -q .; do
    i=$((i + 1))
    [ "$i" -gt 24 ] && exit 3
    sleep 5
  done
fi

git -C "$MAIN" fetch origin
git -C "$MAIN" checkout origin/main -- bench/repro/config/paper_campaign.yaml
rsync -a --delete "$FIX/build-scalapack-real/" "$MAIN/build-scalapack-real/"
grep -a -F -q "Saddle energy (eV):" "$MAIN/build-scalapack-real/libgpr_optim.so"
echo "installed $(git -C "$FIX" rev-parse --short HEAD)"

RES="$MAIN/bench/repro/results/paper_hssvd_full_oie_np16"
python3 - "$RES" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
n = 0
for log in root.glob("*/map_scg_hssvd_nonorm/np16/trial1/run.log"):
    if (log.parent / "run.json").exists():
        continue
    sysdir = log.parents[2]
    dest = sysdir.parent / (sysdir.name + ".pre-floor")
    if dest.exists():
        dest = sysdir.parent / (sysdir.name + ".pre-floor-2")
    sysdir.rename(dest)
    n += 1
    print("moved_incomplete", sysdir.name)
print("moved", n)
PY

cd "$MAIN"
NEW=$(sbatch --parsable scripts/elja_submit_paper_flux.sbatch)
echo "NEW_SUBMIT=$NEW"
