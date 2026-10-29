#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${PIXI_PROJECT_ROOT:-}" ]]; then
  echo "build_scalapack_real.sh must run inside the Scalapack Pixi environment" >&2
  exit 2
fi

if [[ -n "${PIXI_EXE:-}" ]]; then
  PIXI_BIN="$PIXI_EXE"
elif command -v pixi >/dev/null 2>&1; then
  PIXI_BIN="$(command -v pixi)"
elif [[ -x "${HOME}/.pixi/bin/pixi" ]]; then
  PIXI_BIN="${HOME}/.pixi/bin/pixi"
else
  echo "pixi executable not found; set PIXI_EXE or install pixi" >&2
  exit 1
fi

exec "$PIXI_BIN" run -m "$PIXI_PROJECT_ROOT/pixi.toml" -e scalapack build-scalapack-real
