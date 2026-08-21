#!/usr/bin/env bash
# Hermes 500 under NWChem HF/3-21G, sharded across Elja.
#
# The controller name selects the sole arm difference. The campaign manifest
# pins every other option, artifact, input, environment value, and resource.
#SBATCH --job-name=h5
#SBATCH --partition=128cpu_256mem
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=128
#SBATCH --time=10:00:00
set -uo pipefail
: "${CAMPAIGN_MANIFEST:?set CAMPAIGN_MANIFEST to the pinned JSON manifest}"
: "${CONTROLLER:?set CONTROLLER to published-classic or corrected-trust}"
: "${HERMES_PYTHON:=python3}"
: "${OUT:=$HOME/h500run}"
: "${SIF_SRC:=$HOME/gprd8.sif}"
: "${BINOVER:=$HOME/binoverZ}"
SCRIPT_DIR=${HERMES_SCRIPT_DIR:-"${SLURM_SUBMIT_DIR:?set HERMES_SCRIPT_DIR when launching outside Slurm}"}
if [[ ! -f "$SCRIPT_DIR/../../repro/campaign_integrity.py" ]]; then
  echo "Hermes source directory does not contain campaign_integrity.py" >&2
  exit 2
fi
read -r HERMES_THREADS_PER_CELL CELLS_PER_SHARD CELL_WALL_S SHARD_COUNT < <(
  "$HERMES_PYTHON" "$SCRIPT_DIR/../../repro/campaign_integrity.py" emit-launch-plan \
    --manifest "$CAMPAIGN_MANIFEST" --expected-controller "$CONTROLLER"
) || exit 2
PLAN_CELLS_PER_SHARD=$CELLS_PER_SHARD
ALLOCATION_CPUS=${SLURM_CPUS_PER_TASK:?FINAL5 requires a Slurm CPU allocation}
if (( ALLOCATION_CPUS % HERMES_THREADS_PER_CELL != 0 )); then
  echo "allocation CPUs must be divisible by threads per cell" >&2
  exit 2
fi
CELLS_PER_SHARD=$((ALLOCATION_CPUS / HERMES_THREADS_PER_CELL))
if (( CELLS_PER_SHARD != PLAN_CELLS_PER_SHARD )); then
  echo "allocation concurrency does not match the campaign manifest" >&2
  exit 2
fi
SHARD_ID=${SLURM_ARRAY_TASK_ID:?submit the manifest-derived Slurm array}
if (( SHARD_ID < 0 || SHARD_ID >= SHARD_COUNT )); then
  echo "array index is outside the campaign shard plan" >&2
  exit 2
fi
export OMP_NUM_THREADS=$HERMES_THREADS_PER_CELL
export OPENBLAS_NUM_THREADS=$HERMES_THREADS_PER_CELL
export MKL_NUM_THREADS=$HERMES_THREADS_PER_CELL
export OMP_DYNAMIC=false MKL_DYNAMIC=false
# Optional oracle overlay: bind a rebuilt libnwchemc over the image's
# baked engine, the same way BINOVER overlays the gprd binary.
: "${ORACLE_OVERLAY:=}"
ORACLE_BIND=""
[ -n "$ORACLE_OVERLAY" ] && \
    ORACLE_BIND="-B $ORACLE_OVERLAY:/opt/engine/libnwchemc.so"
export OUT SIF_SRC BINOVER CELL_WALL_S CELLS_PER_SHARD
export HERMES_THREADS_PER_CELL
export ORACLE_BIND
RUNTIME_VERIFY_ARGS=(
  --runtime-artifact "libgpr_optim=$BINOVER/libgpr_optim.so"
  --runtime-artifact "container_image=$SIF_SRC"
)
if [ -n "$ORACLE_OVERLAY" ]; then
  RUNTIME_VERIFY_ARGS+=(--runtime-artifact "oracle_overlay=$ORACLE_OVERLAY")
fi
MANIFEST_SHA256=$("$HERMES_PYTHON" "$SCRIPT_DIR/../../repro/campaign_integrity.py" verify \
  --manifest "$CAMPAIGN_MANIFEST" \
  --executable "$BINOVER/gprd" \
  "${RUNTIME_VERIFY_ARGS[@]}" \
  --expected-controller "$CONTROLLER") || exit 2
EXECUTABLE_SHA256=$(sha256sum "$BINOVER/gprd" | awk '{print $1}')
export MANIFEST_SHA256 EXECUTABLE_SHA256
export CAMPAIGN_MANIFEST CONTROLLER SCRIPT_DIR
mkdir -p "$OUT"
RES=$OUT/results_shard${SHARD_ID}.txt; : > "$RES"
export TMPDIR="${SLURM_TMPDIR:-/tmp/${USER}_${SLURM_JOB_ID}}"; mkdir -p "$TMPDIR"
SIF=$TMPDIR/gprd.sif; cp "$SIF_SRC" "$SIF" || exit 1
run_cell() {
  IFS=: read -r spin id <<< "$1"
  result=$OUT/${spin}_${id}.result
  if [ -f "$result" ] && grep -q 'conv=1' "$result"; then
    return 0
  fi
  CELL_FLAGS=$("$HERMES_PYTHON" "$SCRIPT_DIR/../../repro/campaign_integrity.py" emit-cell-argv \
    --manifest "$CAMPAIGN_MANIFEST" \
    --expected-controller "$CONTROLLER" --cell "$spin/$id") || return 2
  d=$SCRATCH/${spin}_${id}; rm -rf "$d"; mkdir -p "$d"
  t0=$SECONDS
  ( cd "$d" && timeout "$CELL_WALL_S" singularity exec \
      -B $BINOVER/gprd:/opt/gprbuild/gprd \
      -B $BINOVER/libgpr_optim.so:/opt/gprbuild/libgpr_optim.so \
      $ORACLE_BIND \
      "$SIF" /opt/gprbuild/gprd $CELL_FLAGS \
      > o.log 2>&1 )
  rc=$?; secs=$((SECONDS-t0))
  ev=$(grep -oE 'image evaluations: [0-9]+' "$d/o.log"|grep -oE '[0-9]+'|tail -1)
  ph=$(grep -c 'Outer relaxation iteration:' "$d/o.log")
  result=$OUT/${spin}_${id}.result
  printf '%s\n' "$spin/$id rc=$rc evals=${ev:-NA} conv=$(grep -c 'Final convergence obtained' "$d/o.log") phases=${ph:-NA} secs=$secs manifest_sha256=$MANIFEST_SHA256 executable_sha256=$EXECUTABLE_SHA256" > "$result.tmp.$$"
  mv "$result.tmp.$$" "$result"
  gzip -c "$d/o.log" > "$OUT/${spin}_${id}.o.log.gz" 2>/dev/null
  rm -rf "$d"
}
export -f run_cell; export SIF RES
export SCRATCH=$TMPDIR/cells; mkdir -p "$SCRATCH"
{ for i in $(seq -w 0 264); do echo "singlet:$i"; done
  for i in $(seq -w 0 234); do echo "doublet:$i"; done; } \
  | awk -v s="$SHARD_ID" -v n="$SHARD_COUNT" 'NR % n == s' \
  | xargs -P "$CELLS_PER_SHARD" -n 1 bash -c 'run_cell "$@"' _
{ for i in $(seq -w 0 264); do echo "singlet:$i"; done
  for i in $(seq -w 0 234); do echo "doublet:$i"; done; } \
  | awk -v s="$SHARD_ID" -v n="$SHARD_COUNT" 'NR % n == s' \
  | while IFS=: read -r spin id; do cat "$OUT/${spin}_${id}.result"; done > "$RES"
echo "RSHARD_${SHARD_ID}_DONE $(wc -l < "$RES")"
touch "$OUT/RSHARD_${SHARD_ID}_DONE"
