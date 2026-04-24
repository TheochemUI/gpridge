#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${PIXI_PROJECT_ROOT:-}" ]]; then
    ROOT="${PIXI_PROJECT_ROOT}"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi

resolve_pixi() {
    if [[ -n "${PIXI_EXE:-}" ]]; then
        printf '%s\n' "${PIXI_EXE}"
        return
    fi
    if command -v pixi >/dev/null 2>&1; then
        command -v pixi
        return
    fi
    if [[ -x "${HOME}/.pixi/bin/pixi" ]]; then
        printf '%s\n' "${HOME}/.pixi/bin/pixi"
        return
    fi

    echo "pixi executable not found; set PIXI_EXE or install pixi" >&2
    exit 1
}

PIXI_BIN="$(resolve_pixi)"
export PIXI_EXE="${PIXI_BIN}"

"${PIXI_BIN}" run -e petmad-assets prepare-petmad-assets
"${PIXI_BIN}" run -e scalapack bash "${ROOT}/scripts/bench_scalapack_real_scaling.sh"
