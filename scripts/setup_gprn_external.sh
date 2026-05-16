#!/usr/bin/env bash
set -euo pipefail

mode="${1:-build}"
build_dir="${GPR_GPRN_BUILD_DIR:-bld-gprn}"
native_file="${GPR_GPRN_NATIVE_FILE:-.pixi/gprn-external-native.ini}"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "CONDA_PREFIX is unset; run through pixi run -e scalapack" >&2
    exit 2
fi

enable_xtb=0
enable_metatomic=0
case "$mode" in
    setup|build)
        enable_xtb="${GPR_GPRN_ENABLE_XTB:-1}"
        enable_metatomic="${GPR_GPRN_ENABLE_METATOMIC:-1}"
        ;;
    smoke-lj)
        enable_xtb="${GPR_GPRN_ENABLE_XTB:-0}"
        enable_metatomic="${GPR_GPRN_ENABLE_METATOMIC:-0}"
        ;;
    smoke-xtb)
        enable_xtb="${GPR_GPRN_ENABLE_XTB:-1}"
        enable_metatomic="${GPR_GPRN_ENABLE_METATOMIC:-0}"
        ;;
    *)
        echo "usage: $0 [setup|build|smoke-lj|smoke-xtb]" >&2
        exit 2
        ;;
esac

if ! command -v cbindgen >/dev/null 2>&1 && [[ -x "$CONDA_PREFIX/bin/cbindgen" ]]; then
    export PATH="$CONDA_PREFIX/bin:$PATH"
fi
if ! command -v cbindgen >/dev/null 2>&1 && [[ -x "${HOME}/.cargo/bin/cbindgen" ]]; then
    export PATH="${HOME}/.cargo/bin:$PATH"
fi

ensure_library_link_name() {
    local link_name="$1"
    local target_name="$2"
    local link_path="$CONDA_PREFIX/lib/$link_name"
    local target_path="$CONDA_PREFIX/lib/$target_name"
    if [[ ! -e "$link_path" && ! -L "$link_path" && -e "$target_path" ]]; then
        ln -s "$target_name" "$link_path"
    fi
}

# HDF5's pkg-config link line contains -lz; some Pixi solves provide only
# the versioned runtime SONAME.
ensure_library_link_name libz.so libz.so.1

meson_bool() {
    if [[ "$1" == "1" || "$1" == "true" ]]; then
        printf 'true'
    else
        printf 'false'
    fi
}

native_args=()
if [[ "$enable_metatomic" == "1" || "$enable_metatomic" == "true" ]]; then
    site_packages="$(python3 -c 'import site; print(site.getsitepackages()[0])')"
    torch_tag="$(python3 -c 'import torch; version = torch.__version__.split("+")[0].split("."); print(f"torch-{version[0]}.{version[1]}")')"
    metatensor_dir="$site_packages/metatensor"
    metatensor_torch_dir="$metatensor_dir/torch/$torch_tag"
    metatomic_torch_dir="$site_packages/metatomic/torch/$torch_tag"
    vesin_dir="$site_packages/vesin"

    for required_path in \
        "$metatensor_dir/lib" \
        "$metatensor_torch_dir/lib" \
        "$metatomic_torch_dir/lib" \
        "$vesin_dir/lib"; do
        if [[ ! -d "$required_path" ]]; then
            echo "required external-potential path not found: $required_path" >&2
            exit 2
        fi
    done

    mkdir -p "$(dirname "$native_file")"

    cat > "$native_file" <<EOF
[built-in options]
cmake_prefix_path = ['$site_packages/torch/share/cmake', '$metatensor_dir/lib/cmake', '$metatensor_torch_dir/lib/cmake', '$metatomic_torch_dir/lib/cmake']
cpp_args = ['-I$metatensor_dir/include', '-I$metatensor_torch_dir/include', '-I$metatomic_torch_dir/include', '-I$vesin_dir/include']
cpp_link_args = ['-L$metatensor_dir/lib', '-Wl,-rpath,$metatensor_dir/lib', '-L$metatensor_torch_dir/lib', '-Wl,-rpath,$metatensor_torch_dir/lib', '-L$metatomic_torch_dir/lib', '-Wl,-rpath,$metatomic_torch_dir/lib', '-L$vesin_dir/lib', '-Wl,-rpath,$vesin_dir/lib']
EOF

    external_lib_dirs="$metatensor_dir/lib:$metatensor_torch_dir/lib:$metatomic_torch_dir/lib:$vesin_dir/lib"
    export LIBRARY_PATH="$external_lib_dirs:${LIBRARY_PATH:-}"
    export LD_LIBRARY_PATH="$external_lib_dirs:${LD_LIBRARY_PATH:-}"
    native_args=(--native-file "$native_file")
fi

setup_args=()
if [[ -d "$build_dir/meson-info" ]]; then
    setup_args+=(--wipe)
fi

meson setup "$build_dir" "${setup_args[@]}" \
    "${native_args[@]}" \
    -Dlinalg_backend=scalapack \
    -Duse_readcon=true \
    -Duse_rgpot_xtb="$(meson_bool "$enable_xtb")" \
    -Duse_rgpot_metatomic="$(meson_bool "$enable_metatomic")" \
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
esac
