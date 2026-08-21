#!/usr/bin/env bash
# Submit the exact array described by a pinned Hermes campaign manifest.
set -euo pipefail

: "${CAMPAIGN_MANIFEST:?set CAMPAIGN_MANIFEST to the pinned JSON manifest}"
: "${CONTROLLER:?set CONTROLLER to published-classic or corrected-trust}"
: "${HERMES_PYTHON:=python3}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
read -r HERMES_THREADS_PER_CELL CELLS_PER_SHARD CELL_WALL_S SHARD_COUNT < <(
  "$HERMES_PYTHON" "$SCRIPT_DIR/../../repro/campaign_integrity.py" emit-launch-plan \
    --manifest "$CAMPAIGN_MANIFEST" --expected-controller "$CONTROLLER"
)
ALLOCATION_CPUS=$((HERMES_THREADS_PER_CELL * CELLS_PER_SHARD))
SHARD_LAST=$((SHARD_COUNT - 1))
export CAMPAIGN_MANIFEST CONTROLLER
export HERMES_PYTHON
export HERMES_SCRIPT_DIR=$SCRIPT_DIR
export OUT SIF_SRC BINOVER ORACLE_OVERLAY
sbatch --array="0-$SHARD_LAST" --cpus-per-task="$ALLOCATION_CPUS" \
  "$SCRIPT_DIR/hermes500_shard.sbatch"
