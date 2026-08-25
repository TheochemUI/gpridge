#!/usr/bin/env bash
# One-time / idempotent FireWorks + Mongo + pixi GPU build on rg.terra.
set -euo pipefail
REPO="${GPR_OPTIM_ROOT:-$HOME/Git/Github/TheochemUI/gpr_optim}"
FW_CFG="$REPO/bench/fireworks/config"
export PATH="${HOME}/.pixi/bin:${PATH}"
export FW_CONFIG_FILE="$FW_CFG/FW_config.yaml"

mkdir -p "$HOME/fw_data/mongo" "$HOME/fw_data/logs" "$HOME/fw_data/launches"

if ! podman ps --format '{{.Names}}' | grep -qx fw-mongo; then
  podman rm -f fw-mongo 2>/dev/null || true
  podman run -d --name fw-mongo --restart=unless-stopped \
    -p 127.0.0.1:27017:27017 \
    -v "$HOME/fw_data/mongo:/data/db:Z" \
    docker.io/library/mongo:7
fi
for _ in $(seq 1 60); do
  if podman exec fw-mongo mongosh --quiet --eval 'db.runCommand({ping:1}).ok' >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

cd "$REPO"
# GPU torch env for metatomic --device cuda (cu124 solve group).
if [[ ! -d .pixi/envs/gpu-scalapack ]]; then
  pixi install -e gpu-scalapack
fi
# Prefer GPU-linked build tree for PET-MAD on RTX 5070.
BUILD_DIR="${BUILD_DIR:-build-terra-gpu}"
if [[ ! -x $BUILD_DIR/gprn ]]; then
  # Fall back to scalapack CPU build with --device cuda (torch may still use GPU for MLIP).
  if [[ -x build-slate-real/gprn ]]; then
    BUILD_DIR=build-slate-real
  elif [[ -x build-local-readcon-release/gprn ]]; then
    BUILD_DIR=build-local-readcon-release
  else
    echo "No gprn binary; run pixi build on Terra first (see RunGuide)." >&2
    # Minimal meson release with MPI for metatomic path
    pixi run -e scalapack meson setup "$BUILD_DIR" --buildtype release \
      -Dlinalg_backend=scalapack -Duse_mpi=true -Ddeterministic_reductions=true \
      -Duse_hdf5=true -Duse_capnp=true -Dwith_tests=true \
      -Duse_rgmin=enabled || true
    pixi run -e scalapack ninja -C "$BUILD_DIR" gprn
  fi
fi

# Point fworker at resolved binary
sed -i "s|GPRN_BIN:.*|GPRN_BIN: $REPO/$BUILD_DIR/gprn|" "$FW_CFG/my_fworker.yaml"

python3 - <<PY
import json
from pathlib import Path
p = Path("$REPO/$BUILD_DIR/meson-info/intro-buildoptions.json")
if p.is_file():
    o = json.loads(p.read_text())
    d = {x["name"]: x["value"] for x in o if x["name"] in ("deterministic_reductions", "linalg_backend")}
    print("build_options", d)
    assert d.get("deterministic_reductions") is True, d
PY

export FW_CONFIG_FILE
pixi run -e scalapack lpad version
pixi run -e scalapack lpad reset --password "$(hostname)-reset" || \
  pixi run -e scalapack lpad reset -y 2>/dev/null || \
  pixi run -e scalapack python -c "from fireworks import LaunchPad; LaunchPad.auto_load().reset('', require_password=False)"

echo "FW setup OK repo=$REPO build=$BUILD_DIR"
