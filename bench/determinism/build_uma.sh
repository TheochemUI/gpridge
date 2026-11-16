#!/usr/bin/env bash
# Build gprn with the rgpot UMA arm from a gpridge checkout.
# usage: build_uma.sh <source-dir> <build-dir>
# Runs inside the repository's pixi "scalapack" environment (torch CPU,
# metatensor/metatomic, static OpenBLAS). gcc, not clang.
set -euo pipefail
src=$(realpath "$1"); build=$2
pixi_root=${GPRIDGE_PIXI_ROOT:-$src}
cd "$pixi_root"
pixi run -e scalapack bash -lc "
set -euo pipefail
export CC=gcc CXX=g++ FC=gfortran
export LIBRARY_PATH=\"\$CONDA_PREFIX/lib\${LIBRARY_PATH:+:\$LIBRARY_PATH}\"
python '$src/scripts/write_torch_native_file.py' --require-metatomic '$build.native.ini' >/dev/null
cd '$src'
if [ ! -f '$build/build.ninja' ]; then
  meson setup '$build' --native-file '$build.native.ini' \
    -Duse_capnp=true -Drgpot:with_rpc=true -Duse_rgpot_uma=true -Duse_rgpot_xtb=false \
    -Duse_highway=enabled -Duse_readcon=true -Duse_rgmin=enabled -Dwith_ira=true \
    -Duse_anneal=enabled -Dwith_tests=false -Dlinalg_backend=eigen -Duse_openblas=true \
    --buildtype=release
fi
ninja -C '$build' gprn subprojects/rgpot/CppCore/rgpot/UmaPot/libuma_engine.so
"
