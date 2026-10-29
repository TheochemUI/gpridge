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
BUILD_DIR="${GPR_SCALAPACK_BUILD_DIR:-build-scalapack-real}"
PIXI_ENV_ROOT="${GPR_PIXI_ENV_ROOT:-$REPO}"
cd "$REPO"
# Compute images sometimes drop /usr/bin from the inherited login PATH.
# Meson then reports "Unknown compiler" even though gcc is installed.
export PATH="/usr/bin:/bin:${HOME}/.pixi/bin:${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"

echo "=== scalapack-real start $(date -Iseconds) job=${SLURM_JOB_ID:-none} repo=$REPO build=$BUILD_DIR pixi_env=$PIXI_ENV_ROOT cpus=${SLURM_CPUS_PER_TASK:-?} host=$(hostname) ==="
command -v pixi
command -v git || true
# Conda-forge toolchain is x86_64-conda-linux-gnu-cc, not `gcc`.
# `command -v gcc` under set -e aborts on stripped compute images.
command -v gcc || true
command -v g++ || true
command -v x86_64-conda-linux-gnu-cc || true
command -v x86_64-conda-linux-gnu-c++ || true
git -C "$REPO" rev-parse --short HEAD
git -C "$REPO" status -sb

if [[ "$PIXI_ENV_ROOT" == "$REPO" && "$BUILD_DIR" == "build-scalapack-real" ]]; then
  pixi run -e scalapack build-scalapack-real
else
  # Alternate tree or dir: reuse an existing scalapack pixi env and do
  # not touch a live campaign's build-scalapack-real.
  ENV_DIR="$PIXI_ENV_ROOT/.pixi/envs/scalapack"
  if [[ ! -x "$ENV_DIR/bin/python" ]]; then
    echo "missing pixi scalapack env at $ENV_DIR" >&2
    exit 3
  fi
  export PATH="$ENV_DIR/bin:${PATH}"
  export LD_LIBRARY_PATH="$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
  export PKG_CONFIG_PATH="$ENV_DIR/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
  export CARGO_HOME="$PIXI_ENV_ROOT/.pixi/cargo-isolated"
  mkdir -p "$CARGO_HOME"
  export CARGO_ENCODED_RUSTFLAGS=
  python scripts/write_torch_native_file.py --require-metatomic .scalapack-native.ini
  TORCH_CMAKE=$(python -c "import torch; print(torch.utils.cmake_prefix_path)")
  export CMAKE_PREFIX_PATH="$TORCH_CMAKE:${CMAKE_PREFIX_PATH:-}"
  VESIN_LIB=$(python -c "import vesin, pathlib; print(pathlib.Path(vesin.__file__).resolve().parent.joinpath(bytes([108,105,98]).decode()))")
  export LIBRARY_PATH="${VESIN_LIB}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
  export LD_LIBRARY_PATH="${VESIN_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  JOBS="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-$(nproc)}}"
  if [[ -d "$REPO/subprojects/rgmin/.git" ]]; then
    rev=$(sed -n "s/^revision = //p" "$REPO/subprojects/rgmin.wrap")
    url=$(sed -n "s/^url = //p" "$REPO/subprojects/rgmin.wrap")
    if [[ -n "$rev" && -n "$url" ]]; then
      if ! pin_commit=$(git -C "$REPO/subprojects/rgmin" rev-parse --verify "${rev}^{commit}" 2>/dev/null); then
        git -C "$REPO/subprojects/rgmin" fetch -q "$url" "$rev" || exit
        pin_commit=$(git -C "$REPO/subprojects/rgmin" rev-parse --verify "FETCH_HEAD^{commit}") || exit
      fi
      git -C "$REPO/subprojects/rgmin" checkout -q --detach "$pin_commit" || exit
    fi
  fi
  MESON_SETUP=(meson setup)
  if [[ -d "$BUILD_DIR/meson-private" ]]; then
    MESON_SETUP+=( --reconfigure )
  fi
  "${MESON_SETUP[@]}" "$BUILD_DIR" --buildtype release \
    --native-file .scalapack-native.ini \
    -Duse_capnp=true -Dwith_tests=true -Dlinalg_backend=scalapack \
    -Duse_highway=enabled -Duse_readcon=true -Duse_rgpot_metatomic=true \
    -Duse_rgmin=enabled \
    -Ddeterministic_reductions=true -Dwith_ira=true
  ninja -C "$BUILD_DIR" -j "$JOBS" gprd gprn
fi

test -x "$REPO/$BUILD_DIR/gprd"
test -x "$REPO/$BUILD_DIR/gprn"
python3 - <<PY
import json
from pathlib import Path
p = Path("$BUILD_DIR/meson-info/intro-buildoptions.json")
opts = {x["name"]: x["value"] for x in json.loads(p.read_text())}
print("build_options", {k: opts[k] for k in ("linalg_backend", "deterministic_reductions", "use_rgmin") if k in opts})
assert opts.get("linalg_backend") == "scalapack", opts.get("linalg_backend")
assert opts.get("deterministic_reductions") is True, opts.get("deterministic_reductions")
assert opts.get("use_rgmin") == "enabled", opts.get("use_rgmin")
PY
# Identity of the SCG-budget, saddle-energy, and distributed dual-eigen
# fixes. Those literals live in libgpr_optim.so, not the thin gprd
# driver.
LIB="$REPO/$BUILD_DIR/libgpr_optim.so"
strings -a "$LIB" | grep -F -q "Warm-start trust update accepted at SCG"
strings -a "$LIB" | grep -F -q "Saddle energy (eV):"
strings -a "$LIB" | grep -F -q "distributed_symmetric_eigen"
echo "binary_sha=$(git -C "$REPO" rev-parse --short HEAD)"
echo "gprd=$(ls -l "$REPO/$BUILD_DIR/gprd")"

echo "=== scalapack-real ok $(date -Iseconds) ==="
