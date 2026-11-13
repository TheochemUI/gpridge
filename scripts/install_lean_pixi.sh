#!/usr/bin/env bash
# Install elan + the pinned Lean toolchain into .pixi/lean-tools.
# Mirrors the install-mpip pattern: source-build into .pixi/, no
# system writes, idempotent (skips when toolchain already in place).
#
# Pixi task: pixi run -e proofs install-lean
#
# After install, build the GprOptim Lean package via lake from
# proofs/lean/. lakefile.toml pulls Mathlib v4.15.0 as a require; the
# first build seeds Mathlib's cache (~5 minutes on a workstation) and
# every subsequent build is incremental.
set -euo pipefail

if [[ -n "${PIXI_PROJECT_ROOT:-}" ]]; then
    ROOT="${PIXI_PROJECT_ROOT}"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi

ELAN_PREFIX="${GPR_LEAN_PREFIX:-${ROOT}/.pixi/lean-tools}"
ELAN_BIN="${ELAN_PREFIX}/bin"
LEAN_PROJECT="${ROOT}/proofs/lean"

mkdir -p "${ELAN_PREFIX}"

if [[ -x "${ELAN_BIN}/elan" && -x "${ELAN_BIN}/lake" ]]; then
    echo "elan + lake already installed at ${ELAN_PREFIX}"
else
    echo ":: installing elan into ${ELAN_PREFIX}..."
    INSTALLER="${ELAN_PREFIX}/elan-init.sh"
    curl -fsSL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
        -o "${INSTALLER}"
    chmod +x "${INSTALLER}"
    ELAN_HOME="${ELAN_PREFIX}" "${INSTALLER}" -y --no-modify-path \
        --default-toolchain none
    rm -f "${INSTALLER}"
fi

# Make elan-managed tools visible to subsequent commands.
export PATH="${ELAN_BIN}:${PATH}"
export ELAN_HOME="${ELAN_PREFIX}"

# Install (or no-op if already present) the toolchain pinned by
# proofs/lean/lean-toolchain. elan exits non-zero if the toolchain
# is already installed; we treat that as success.
echo ":: ensuring toolchain pin from ${LEAN_PROJECT}/lean-toolchain..."
(cd "${LEAN_PROJECT}" && elan toolchain install $(cat lean-toolchain) >/dev/null 2>&1) || true

echo "elan installed at ${ELAN_PREFIX}"
echo "toolchain: $(cat ${LEAN_PROJECT}/lean-toolchain)"
echo "  $(${ELAN_BIN}/lean --version 2>&1 | head -1)"
