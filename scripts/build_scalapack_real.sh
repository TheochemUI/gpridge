#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${PIXI_PROJECT_ROOT:-}" ]]; then
  echo "build_scalapack_real.sh must run inside the Scalapack Pixi environment" >&2
  exit 2
fi

export LD_LIBRARY_PATH="$PIXI_PROJECT_ROOT/.pixi/envs/scalapack/lib:${LD_LIBRARY_PATH:-}"
export PATH="${HOME}/.cargo/bin:${PATH}"
export CARGO_HOME="$PIXI_PROJECT_ROOT/.pixi/cargo-isolated"
mkdir -p "$CARGO_HOME"
export CARGO_ENCODED_RUSTFLAGS=

python scripts/write_torch_native_file.py --require-metatomic .scalapack-native.ini
TORCH_CMAKE=$(python -c "import torch; print(torch.utils.cmake_prefix_path)")
export CMAKE_PREFIX_PATH="$TORCH_CMAKE:${CMAKE_PREFIX_PATH:-}"
export PKG_CONFIG_PATH="$PIXI_PROJECT_ROOT/.pixi/envs/scalapack/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
VESIN_LIB=$(python -c "import vesin, pathlib; print(pathlib.Path(vesin.__file__).resolve().parent.joinpath(bytes([108,105,98]).decode()))")
export LIBRARY_PATH="${VESIN_LIB}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
export LD_LIBRARY_PATH="${VESIN_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

if [[ -d subprojects/rgmin/.git ]]; then
  rev=$(grep -oE 'revision = [0-9a-f]{40}' subprojects/rgmin.wrap | awk '{print $3}')
  url=$(grep -oE 'url = [^ ]+' subprojects/rgmin.wrap | awk '{print $3}')
  if [[ -n "$rev" ]]; then
    git -C subprojects/rgmin fetch -q "$url" "$rev" || git -C subprojects/rgmin fetch -q "$url"
    git -C subprojects/rgmin checkout -q --detach "$rev"
  fi
fi

MESON_SETUP=(meson setup)
if [[ -d build-scalapack-real/meson-private ]]; then
  MESON_SETUP+=(--reconfigure)
fi
"${MESON_SETUP[@]}" build-scalapack-real --buildtype release \
  --native-file .scalapack-native.ini \
  -Duse_capnp=true -Dwith_tests=true -Dlinalg_backend=scalapack \
  -Duse_highway=enabled -Duse_readcon=true -Duse_rgpot_metatomic=true \
  -Duse_rgmin=enabled \
  -Ddeterministic_reductions=true -Dwith_ira=true

JOBS="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-$(nproc)}}"
ninja -C build-scalapack-real -j "$JOBS" gprd gprn
