#!/bin/bash
# OpenBLAS, libomp and libclang for the macOS wheel, and rustc 1.88.
# The cargo wrapper runs in the crate directory so the vendored
# .cargo/config.toml is the one cargo reads.
set -euo pipefail

brew install openblas libomp llvm
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --default-toolchain 1.88.0 --profile minimal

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
fi
exec "\${HOME}/.cargo/bin/cargo" "\$@"
EOF
chmod 755 "${HOME}/.local/bin/cargo"
export PATH="${HOME}/.cargo/bin:${PATH}"
# anneal's meson file requires cbindgen >= 0.29 at configure time.
cargo install cbindgen --version 0.29.4
cargo --version
rustc --version
cbindgen --version
