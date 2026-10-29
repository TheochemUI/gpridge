#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${PIXI_PROJECT_ROOT:-}" ]]; then
  echo "build_scalapack_real.sh must run inside the Scalapack Pixi environment" >&2
  exit 2
fi

exec pixi run -m "$PIXI_PROJECT_ROOT/pixi.toml" -e scalapack build-scalapack-real
