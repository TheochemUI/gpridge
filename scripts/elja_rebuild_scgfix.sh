#!/usr/bin/env bash
# Incremental ninja of the scgfix worktree. Lives in the repo so compute
# nodes see it (login /tmp is not shared).
set -eu
export PATH="/usr/bin:/bin:${HOME}/.pixi/bin:${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"
MAIN="${GPR_OPTIM_REPO:-/users/home/rog32/wt/gpr_optim/main}"
FIX="${GPR_NEW_BUILD_REPO:-/users/home/rog32/wt/gpr_optim/scgfix}"
git -C "$FIX" fetch origin
git -C "$FIX" checkout -f --detach origin/main
ln -sfn "$MAIN/.pixi" "$FIX/.pixi"
cd "$FIX"
pixi run -e scalapack -- ninja -C build-scalapack-real -j "${SLURM_CPUS_PER_TASK:-8}" gprd gprn
LIB="$FIX/build-scalapack-real/libgpr_optim.so"
GPRN="$FIX/build-scalapack-real/gprn"
grep -a -F -q "Saddle energy (eV):" "$LIB"
grep -a -F -q "Saddle energy zero-level (eV):" "$LIB"
# reconcile() is header-inline, so the throw text lives in gprn.
grep -a -F -q "provider oracle count is smaller than completed attempts" "$GPRN"
nm -D "$LIB" | grep -q reduceOracleProviderCalls
test -x "$FIX/build-scalapack-real/gprd"
echo "REBUILD_OK $(git -C "$FIX" rev-parse --short HEAD)"
