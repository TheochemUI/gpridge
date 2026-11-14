#!/bin/bash
# Toolchain for the manylinux wheel. The sdist already contains the wraps
# and the cargo vendor trees; this only installs the compilers and libraries
# the link needs. auditwheel, run by cibuildwheel, copies OpenBLAS, libgomp
# and libgfortran into the wheel.
set -euo pipefail

dnf install -y dnf-plugins-core
dnf config-manager --set-enabled powertools
dnf install -y \
    openblas-devel \
    gcc-gfortran \
    cmake \
    ninja-build \
    pkgconf-pkg-config \
    clang-devel \
    curl \
    ca-certificates

if ! /root/.cargo/bin/rustc --version 2>/dev/null | grep -q ' 1\.88\.'; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --default-toolchain 1.88.0 --profile minimal
fi

install -d /usr/local/bin
cat > /usr/local/bin/cargo << 'EOF'
#!/bin/sh
export PATH="/root/.cargo/bin:${PATH}"
export RUSTUP_HOME="${RUSTUP_HOME:-/root/.rustup}"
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
