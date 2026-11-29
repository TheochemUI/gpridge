#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "${SCRIPT_DIR}/.." rev-parse --show-toplevel 2>/dev/null || pwd)"
mode="${1:-build}"
build_dir="${GPR_GPRN_BUILD_DIR:-bld-gprn}"
native_file="${GPR_GPRN_NATIVE_FILE:-.pixi/gprn-external-native.ini}"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "CONDA_PREFIX is unset; run through pixi run -e scalapack" >&2
    exit 2
fi

# Conda CUDA packages install headers in a target-specific directory, while
# PyTorch's CMake package still delegates to FindCUDA and consults
# CUDA_INC_PATH. Export the standard target location when the caller has not
# selected another toolkit include tree.
cuda_target_include="$CONDA_PREFIX/targets/$(uname -m)-linux/include"
if [[ -z "${CUDA_INC_PATH:-}" && -f "$cuda_target_include/cuda.h" ]]; then
    export CUDA_INC_PATH="$cuda_target_include"
fi

enable_xtb=0
enable_metatomic=0
# NWChemPot is optional: needs libnwchemc at runtime (NWCHEMC_LIBRARY).
# Opt in with GPR_GPRN_ENABLE_NWCHEM=1; meson -Duse_rgpot_nwchem=true.
enable_nwchem=0
case "$mode" in
    setup|build)
        enable_xtb="${GPR_GPRN_ENABLE_XTB:-1}"
        enable_metatomic="${GPR_GPRN_ENABLE_METATOMIC:-1}"
        enable_nwchem="${GPR_GPRN_ENABLE_NWCHEM:-0}"
        ;;
    smoke-lj)
        enable_xtb="${GPR_GPRN_ENABLE_XTB:-0}"
        enable_metatomic="${GPR_GPRN_ENABLE_METATOMIC:-0}"
        enable_nwchem="${GPR_GPRN_ENABLE_NWCHEM:-0}"
        ;;
    smoke-xtb)
        enable_xtb="${GPR_GPRN_ENABLE_XTB:-1}"
        enable_metatomic="${GPR_GPRN_ENABLE_METATOMIC:-0}"
        enable_nwchem="${GPR_GPRN_ENABLE_NWCHEM:-0}"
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
    lib_dir_output="$(python3 "$ROOT/scripts/write_torch_native_file.py" "$native_file" --require-metatomic)"
    mapfile -t external_lib_dir_list <<< "$lib_dir_output"
    external_lib_dirs="$(IFS=:; printf '%s' "${external_lib_dir_list[*]}")"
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
    -Duse_rgpot_nwchem="$(meson_bool "$enable_nwchem")" \
    -Duse_capnp=true \
    -Dwith_tests=true \
    -Duse_hdf5=true \
    -Duse_rgmin=enabled \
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
            --output "$tmp_dir/gprn-smoke.h5" \
            --write-con "$tmp_dir/gprn-smoke.con"
        test -s "$tmp_dir/gprn-smoke.con"
        ;;
esac
