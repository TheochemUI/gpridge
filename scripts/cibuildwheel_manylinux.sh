#!/bin/bash
# Toolchain for the manylinux wheel. The sdist already contains the wraps
# and the cargo vendor trees; this only installs the compilers and libraries
# the link needs. auditwheel, run by cibuildwheel, copies OpenBLAS, libgomp
# and libgfortran into the wheel.
set -euo pipefail

dnf_install_with_retry() {
    local attempt
    for attempt in 1 2 3 4; do
        if dnf install -y \
            --setopt=retries=5 \
            --setopt=timeout=60 \
            --setopt=minrate=100 \
            "$@"; then
            return 0
        fi
        echo "dnf install failed on attempt ${attempt}; refreshing repo metadata..." >&2
        dnf clean expire-cache || true
        dnf clean metadata || true
        sleep $((attempt * 5))
    done
    return 1
}

dnf_install_with_retry dnf-plugins-core epel-release
dnf config-manager --set-enabled powertools
dnf_install_with_retry \
    openblas-devel \
    gcc-gfortran \
    cmake \
    ninja-build \
    pkgconf-pkg-config \
    clang-devel \
    capnproto \
    capnproto-devel \
    curl \
    ca-certificates \
    gcc-toolset-14-libtsan-devel

# Both Rust archives link the same shared zstd. Build it from the crate
# carried by the sdist so the C library exports the symbols the crate uses.
# The lock files may name several zstd-sys releases. One library serves them
# all when they carry the same zstd, whose version follows "+zstd." in the name.
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
shopt -s nullglob
zstd_crates=("$project"/subprojects/cargo-home/registry/cache/*/zstd-sys-*.crate)
if [ "${#zstd_crates[@]}" -eq 0 ]; then
    printf 'No vendored zstd-sys crate found\n' >&2
    exit 1
fi
zstd_versions=$(printf '%s\n' "${zstd_crates[@]##*+zstd.}" | sort -Vu)
if [ "$(wc -l <<< "$zstd_versions")" -ne 1 ]; then
    printf 'The vendored zstd-sys crates carry different zstd versions:\n' >&2
    printf '  %s\n' "${zstd_crates[@]##*/}" >&2
    exit 1
fi
zstd_build=$(mktemp -d)
tar -xzf "${zstd_crates[0]}" -C "$zstd_build" --strip-components=1
cmake -S "$zstd_build/zstd/build/cmake" -B "$zstd_build/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/zstd \
    -DCMAKE_INSTALL_LIBDIR=lib -DZSTD_BUILD_SHARED=ON -DZSTD_BUILD_STATIC=OFF \
    -DZSTD_BUILD_PROGRAMS=OFF -DZSTD_BUILD_TESTS=OFF
cmake --build "$zstd_build/build" --parallel
cmake --install "$zstd_build/build"

rust_version=$(<"$(dirname "${BASH_SOURCE[0]}")/rust-version")
if ! /root/.cargo/bin/rustc --version 2>/dev/null | grep -Fq "rustc $rust_version "; then
    rustup_ok=0
    for attempt in 1 2 3 4; do
        if curl --proto '=https' --tlsv1.2 --retry 5 --retry-delay 5 -sSf https://sh.rustup.rs \
            | sh -s -- -y --default-toolchain "$rust_version" --profile minimal; then
            rustup_ok=1
            break
        fi
        sleep $((attempt * 5))
    done
    [[ "$rustup_ok" == 1 ]]
fi

# rgmin is required. anneal's meson file requires cbindgen >= 0.29 at
# configure time. auto follows rgmin and requires the wrap, so a missing
# cbindgen fails configure instead of dropping the stage.
CARGO_NET_OFFLINE=false /root/.cargo/bin/cargo install cbindgen --locked --version 0.29.4

install -d /usr/local/bin
ln -sfn /root/.cargo/bin/cbindgen /usr/local/bin/cbindgen
cat > /usr/local/bin/cargo << 'EOF'
#!/bin/sh
# Meson runs cargo with the build directory as cwd, so a crate's
# .cargo/config.toml (the vendor source replacement) is not on the
# directory walk. Run from the manifest directory, where that file is.
export PATH="/root/.cargo/bin:${PATH}"
export RUSTUP_HOME="${RUSTUP_HOME:-/root/.rustup}"
manifest=""
prev=""
for arg in "$@"; do
    if [ "$prev" = "--manifest-path" ]; then
        manifest=$arg
    fi
    case "$arg" in
        --manifest-path=*) manifest=${arg#--manifest-path=} ;;
    esac
    prev=$arg
done
if [ -n "$manifest" ]; then
    cd "$(dirname "$manifest")" || exit 1
    root=$(pwd)
    while [ "$root" != "/" ]; do
        if [ -d "$root/subprojects/cargo-home" ]; then
            export CARGO_HOME="$root/subprojects/cargo-home"
            break
        fi
        root=$(dirname "$root")
    done
fi
export CARGO_HOME="${CARGO_HOME:-/root/.cargo}"
exec /root/.cargo/bin/cargo "$@"
EOF
cat > /usr/local/bin/rustc << 'EOF'
#!/bin/sh
export PATH="/root/.cargo/bin:${PATH}"
export RUSTUP_HOME="${RUSTUP_HOME:-/root/.rustup}"
export CARGO_HOME="${CARGO_HOME:-/root/.cargo}"
exec /root/.cargo/bin/rustc "$@"
EOF
chmod 755 /usr/local/bin/cargo /usr/local/bin/rustc
cargo --version
rustc --version
