#!/bin/bash
# Setup meson build with metatomic (PET-MAD) support.
# Must be run inside the scalapack pixi environment.
# Usage: setup_petbuild.sh [eigen|scalapack]   (default: scalapack)
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"

BACKEND="${1:-scalapack}"
BUILD_DIR="petbuild-${BACKEND}"

SP=$(python3 -c 'import site; print(site.getsitepackages()[0])')
TV=$(python3 -c 'import torch; v=torch.__version__.split(".")[:2]; print(f"{v[0]}.{v[1]}")')

cat > torch_native.ini << EOF
[built-in options]
cmake_prefix_path = ['$SP/torch/share/cmake', '$SP/metatensor/lib/cmake', '$SP/metatensor/torch/torch-$TV/lib/cmake', '$SP/metatomic/torch/torch-$TV/lib/cmake']
cpp_args = ['-I$SP/metatensor/include', '-I$SP/metatensor/torch/torch-$TV/include', '-I$SP/metatomic/torch/torch-$TV/include', '-I$SP/vesin/include']
EOF

echo "Torch version: $TV, backend: $BACKEND, build dir: $BUILD_DIR"

LIBRARY_PATH="$SP/vesin/lib:${LIBRARY_PATH:-}" \
meson setup "$BUILD_DIR" \
    --native-file torch_native.ini \
    --buildtype=release \
    -Dlinalg_backend="$BACKEND" \
    -Duse_readcon=true \
    -Duse_hdf5=false \
    -Dwith_tests=true \
    --wipe
