#!/usr/bin/env bash
# Build PET-MAD-capable gprn on the GPU workstation (readcon + metatomic). Runtime CUDA via gpu-scalapack LD + --device cuda.
set -euo pipefail
export PATH="${HOME}/.local/bin:${HOME}/.pixi/bin:${PATH}"
export RUSTFLAGS=
# GPRIDGE_ROOT defaults to the repository containing this script.
REPO="${GPRIDGE_ROOT:-${GPR_OPTIM_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}}"
cd "$REPO"
SP=$(ls -d "$REPO"/.pixi/envs/scalapack/lib/python3.*/site-packages | head -1)
TORCH_CMAKE="$SP/torch/share/cmake"
NF=/tmp/terra-metatomic.ini
cat > "$NF" <<EOF
[built-in options]
cmake_prefix_path = ['$TORCH_CMAKE', '$SP/metatensor/lib/cmake', '$SP/metatensor/torch/torch-2.8/lib/cmake', '$SP/metatomic/torch/torch-2.8/lib/cmake']
cpp_args = ['-D_GLIBCXX_USE_CXX11_ABI=1', '-I$SP/metatensor/include', '-I$SP/vesin/include', '-I$SP/metatensor/torch/torch-2.8/include', '-I$SP/metatomic/torch/torch-2.8/include']
cpp_link_args = ['-L$SP/torch/lib', '-Wl,-rpath,$SP/torch/lib', '-L$SP/metatensor/lib', '-Wl,-rpath,$SP/metatensor/lib', '-L$SP/vesin/lib', '-Wl,-rpath,$SP/vesin/lib', '-L$SP/metatensor/torch/torch-2.8/lib', '-Wl,-rpath,$SP/metatensor/torch/torch-2.8/lib', '-L$SP/metatomic/torch/torch-2.8/lib', '-Wl,-rpath,$SP/metatomic/torch/torch-2.8/lib']
EOF
rm -rf build-terra-gpu
# wrap-git dirs persist at their first-cloned revision; pin rgmin so
# Solver::set_box / step_hess_fg actually land in this gprn.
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
pixi run -e scalapack bash -lc "
  export PATH=${HOME}/.local/bin:\$PATH RUSTFLAGS= CMAKE_PREFIX_PATH=$TORCH_CMAKE:\${CMAKE_PREFIX_PATH:-}
  meson setup build-terra-gpu --native-file $NF --buildtype release \
    -Dlinalg_backend=scalapack -Duse_mpi=true -Ddeterministic_reductions=true \
    -Duse_hdf5=true -Duse_capnp=true -Duse_readcon=true -Duse_rgpot_metatomic=true \
    -Duse_rgmin=enabled -Dwith_tests=true
  ninja -C build-terra-gpu gprn
"
test -x build-terra-gpu/gprn
python3 - <<'PY'
import json
from pathlib import Path
p = Path("build-terra-gpu/meson-info/intro-buildoptions.json")
opts = {x["name"]: x["value"] for x in json.loads(p.read_text())}
assert opts.get("use_rgmin") == "enabled", opts.get("use_rgmin")
PY
echo "OK build-terra-gpu/gprn (use --device cuda with gpu-scalapack torch on LD_LIBRARY_PATH)"
