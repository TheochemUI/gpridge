#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "CONDA_PREFIX is unset; run through pixi run" >&2
    exit 2
fi

version=0.29.4
target="$CONDA_PREFIX/bin/cbindgen"
mkdir -p "$CONDA_PREFIX/bin"

if [[ -x "$target" ]] && [[ $("$target" --version) == "cbindgen $version" ]]; then
    exit 0
fi

for candidate in "$(command -v cbindgen || true)" "${HOME}/.cargo/bin/cbindgen"; do
    if [[ -x "$candidate" ]] && [[ $("$candidate" --version) == "cbindgen $version" ]]; then
        install -m 755 "$candidate" "$target"
        exit 0
    fi
done

cargo install --locked cbindgen --version "$version" --root "$CONDA_PREFIX" --force
