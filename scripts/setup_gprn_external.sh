#!/usr/bin/env bash
set -euo pipefail

mode="${1:-build}"
build_dir="${GPR_GPRN_BUILD_DIR:-bld-gprn}"
native_file="${GPR_GPRN_NATIVE_FILE:-.pixi/gprn-external-native.ini}"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "CONDA_PREFIX is unset; run through pixi run -e scalapack" >&2
    exit 2
fi

site_packages="$(python3 -c 'import site; print(site.getsitepackages()[0])')"
mkdir -p "$(dirname "$native_file")"

cat > "$native_file" <<EOF
[built-in options]
cmake_prefix_path = [
    '$site_packages/torch/share/cmake',
    '$site_packages/metatensor/lib/cmake',
    '$site_packages/metatensor/torch/torch-2.7/lib/cmake',
    '$site_packages/metatomic/torch/torch-2.7/lib/cmake'
]
cpp_args = [
    '-I$site_packages/metatensor/include',
    '-I$site_packages/metatensor/torch/torch-2.7/include',
    '-I$site_packages/metatomic/torch/torch-2.7/include',
    '-I$site_packages/vesin/include'
]
EOF

export LIBRARY_PATH="$site_packages/vesin/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$site_packages/vesin/lib:${LD_LIBRARY_PATH:-}"

setup_args=()
if [[ -d "$build_dir/meson-info" ]]; then
    setup_args+=(--wipe)
fi

meson setup "$build_dir" "${setup_args[@]}" \
    --native-file "$native_file" \
    -Dlinalg_backend=scalapack \
    -Duse_readcon=true \
    -Duse_capnp=true \
    -Dwith_tests=true \
    -Duse_hdf5=true \
    -Ddo_install=false

case "$mode" in
    setup)
        ;;
    build)
        meson compile -C "$build_dir" gprn
        ;;
    smoke-lj|smoke-xtb)
        meson compile -C "$build_dir" gprn
        tmp_dir="$(mktemp -d /tmp/gprn-smoke.XXXXXX)"
        trap 'rm -rf "$tmp_dir"' EXIT
        cat > "$tmp_dir/reactant.con" <<'EOF'
Smoke header line 1
Smoke header line 2
20.000000   20.000000   20.000000
90.000000   90.000000   90.000000
header3
header4
1
2
1.008
H
Coordinates of Component 1
9.5000000 10.0000000 10.0000000 0 0
10.5000000 10.0000000 10.0000000 0 1
EOF
        cat > "$tmp_dir/product.con" <<'EOF'
Smoke header line 1
Smoke header line 2
20.000000   20.000000   20.000000
90.000000   90.000000   90.000000
header3
header4
1
2
1.008
H
Coordinates of Component 1
9.4000000 10.0000000 10.0000000 0 0
10.6000000 10.0000000 10.0000000 0 1
EOF
        potential="lj"
        if [[ "$mode" == "smoke-xtb" ]]; then
            potential="xtb"
        fi
        "$build_dir/gprn" \
            --reactant "$tmp_dir/reactant.con" \
            --product "$tmp_dir/product.con" \
            --nimages 3 \
            --potential "$potential" \
            --nebmode oie \
            --max-iterations 1 \
            --converged-force 100.0 \
            --output "$tmp_dir/gprn-smoke.h5"
        test -s "$tmp_dir/gprn-smoke.h5"
        ;;
    *)
        echo "usage: $0 [setup|build|smoke-lj|smoke-xtb]" >&2
        exit 2
        ;;
esac
