#!/usr/bin/env bash
# One-time / idempotent FireWorks + Mongo + pixi GPU build on the workstation.
set -euo pipefail
# GPRIDGE_ROOT defaults to the repository containing this script.
REPO="${GPRIDGE_ROOT:-${GPR_OPTIM_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}}"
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

rgmin_enabled() {
  local build="$1"
  python3 - "$REPO/$build" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) / "meson-info" / "intro-buildoptions.json"
if not p.is_file():
    sys.exit(1)
opts = {x["name"]: x["value"] for x in json.loads(p.read_text())}
sys.exit(0 if opts.get("use_rgmin") == "enabled" else 2)
PY
}

# An existing gprn without rgmin is the in-tree INLA BFGS arm (w486).
# Prefer a rg-linked fallback; otherwise build rgmin into BUILD_DIR.
if [[ -x $BUILD_DIR/gprn ]] && rgmin_enabled "$BUILD_DIR"; then
  :
elif [[ -x build-slate-real/gprn ]] && rgmin_enabled build-slate-real; then
  BUILD_DIR=build-slate-real
elif [[ -x build-local-readcon-release/gprn ]] && rgmin_enabled build-local-readcon-release; then
  BUILD_DIR=build-local-readcon-release
else
  echo "No rg-linked gprn; meson setup $BUILD_DIR with -Duse_rgmin=enabled" >&2
  if [[ -d subprojects/rgmin/.git ]]; then
    rev=$(sed -n "s/^revision = //p" subprojects/rgmin.wrap)
    url=$(sed -n "s/^url = //p" subprojects/rgmin.wrap)
    if [[ -n "$rev" && -n "$url" ]]; then
      if ! pin_commit=$(git -C subprojects/rgmin rev-parse --verify "${rev}^{commit}" 2>/dev/null); then
        git -C subprojects/rgmin fetch -q "$url" "$rev" || exit
        pin_commit=$(git -C subprojects/rgmin rev-parse --verify "FETCH_HEAD^{commit}") || exit
      fi
      git -C subprojects/rgmin checkout -q --detach "$pin_commit" || exit
    fi
  fi
  MESON_SETUP=(meson setup)
  if [[ -d $BUILD_DIR/meson-private ]]; then
    MESON_SETUP+=(--reconfigure)
  fi
  pixi run -e scalapack "${MESON_SETUP[@]}" "$BUILD_DIR" --buildtype release \
    -Dlinalg_backend=scalapack -Duse_mpi=true -Ddeterministic_reductions=true \
    -Duse_hdf5=true -Duse_capnp=true -Dwith_tests=true \
    -Duse_rgmin=enabled
  pixi run -e scalapack ninja -C "$BUILD_DIR" gprn
fi

# Point fworker at resolved binary
sed -i "s|GPRN_BIN:.*|GPRN_BIN: $REPO/$BUILD_DIR/gprn|" "$FW_CFG/my_fworker.yaml"

python3 - <<PY
import json
from pathlib import Path
p = Path("$REPO/$BUILD_DIR/meson-info/intro-buildoptions.json")
opts = {x["name"]: x["value"] for x in json.loads(p.read_text())}
d = {k: opts.get(k) for k in ("deterministic_reductions", "linalg_backend", "use_rgmin")}
print("build_options", d)
assert d.get("deterministic_reductions") is True, d
assert d.get("use_rgmin") == "enabled", d
PY

export FW_CONFIG_FILE
pixi run -e scalapack lpad version
pixi run -e scalapack lpad reset --password "$(hostname)-reset" || \
  pixi run -e scalapack lpad reset -y 2>/dev/null || \
  pixi run -e scalapack python -c "from fireworks import LaunchPad; LaunchPad.auto_load().reset('', require_password=False)"

echo "FW setup OK repo=$REPO build=$BUILD_DIR"
