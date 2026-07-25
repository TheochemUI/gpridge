#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "CONDA_PREFIX is unset; run through pixi run -e scalapack" >&2
    exit 2
fi

target="$CONDA_PREFIX/bin/cbindgen"
mkdir -p "$CONDA_PREFIX/bin"

if [[ -x "$target" ]]; then
    exit 0
fi

if command -v cbindgen >/dev/null 2>&1; then
    ln -sf "$(command -v cbindgen)" "$target"
    exit 0
fi

if [[ -x "${HOME}/.cargo/bin/cbindgen" ]]; then
    ln -sf "${HOME}/.cargo/bin/cbindgen" "$target"
    exit 0
fi

cargo install cbindgen --version 0.29.2 --root "$CONDA_PREFIX"
