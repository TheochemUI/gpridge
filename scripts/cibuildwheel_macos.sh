#!/bin/bash
# OpenBLAS, libomp and libclang for the macOS wheel, and rustc 1.89.
# The cargo wrapper runs in the crate directory and uses the sdist's
# subprojects/cargo-home, so the fetch does not touch the network.
set -euo pipefail

# Avoid source-rebuilding preinstalled Tier-3 formulas (e.g. openssl/llvm on
# macos-15-intel) and lockfile races when installing build prerequisites.
export HOMEBREW_NO_AUTO_UPDATE=1
export HOMEBREW_NO_INSTALL_UPGRADE=1
export HOMEBREW_NO_INSTALLED_DEPENDENTS_CHECK=1

brew install openblas libomp llvm zstd capnp
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --default-toolchain 1.89.0 --profile minimal

install -d "${HOME}/.local/bin"
cat > "${HOME}/.local/bin/cargo" << EOF
#!/bin/sh
export PATH="\${HOME}/.cargo/bin:\${PATH}"
manifest=""
prev=""
for arg in "\$@"; do
    if [ "\$prev" = "--manifest-path" ]; then
        manifest=\$arg
    fi
    case "\$arg" in
        --manifest-path=*) manifest=\${arg#--manifest-path=} ;;
    esac
    prev=\$arg
done
if [ -n "\$manifest" ]; then
    cd "\$(dirname "\$manifest")" || exit 1
    root=\$(pwd)
    while [ "\$root" != "/" ]; do
        if [ -d "\$root/subprojects/cargo-home" ]; then
            export CARGO_HOME="\$root/subprojects/cargo-home"
            break
        fi
        root=\$(dirname "\$root")
    done
fi
export CARGO_HOME="\${CARGO_HOME:-\${HOME}/.cargo}"
exec "\${HOME}/.cargo/bin/cargo" "\$@"
EOF
chmod 755 "${HOME}/.local/bin/cargo"
export PATH="${HOME}/.cargo/bin:${PATH}"
# anneal's meson file requires cbindgen >= 0.29 at configure time.
CARGO_NET_OFFLINE=false cargo install cbindgen --locked --version 0.29.4
cargo --version
rustc --version
cbindgen --version
