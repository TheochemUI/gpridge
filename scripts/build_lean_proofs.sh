#!/usr/bin/env bash
# Build the GprOptim Lean package + run its proof modules through
# `lake build`. Companion to install-lean: assumes elan + lake are
# already in .pixi/lean-tools/bin.
#
# Pixi task: pixi run -e proofs lean-build
set -euo pipefail

if [[ -n "${PIXI_PROJECT_ROOT:-}" ]]; then
    ROOT="${PIXI_PROJECT_ROOT}"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi

ELAN_BIN="${GPR_LEAN_PREFIX:-${ROOT}/.pixi/lean-tools}/bin"
LEAN_PROJECT="${ROOT}/proofs/lean"

if [[ ! -x "${ELAN_BIN}/lake" ]]; then
    echo "lake not found at ${ELAN_BIN}/lake; run 'pixi run -e proofs install-lean' first" >&2
    exit 1
fi

export PATH="${ELAN_BIN}:${PATH}"
export ELAN_HOME="${GPR_LEAN_PREFIX:-${ROOT}/.pixi/lean-tools}"

cd "${LEAN_PROJECT}"

# First-time build: pull Mathlib via lake update + cache its olean
# files. Subsequent builds skip this step.
if [[ ! -d ".lake/build" ]]; then
    echo ":: lake update (first build pulls Mathlib v4.15.0; ~5 min on a workstation)..."
    lake update
    if command -v lake >/dev/null 2>&1; then
        lake exe cache get >/dev/null 2>&1 || true
    fi
fi

echo ":: lake build GprOptim..."
lake build GprOptim

echo "GprOptim Lean modules built successfully."
echo "  CacheFreePosterior: $(grep -c '^theorem ' GprOptim/CacheFreePosterior.lean) theorems"
