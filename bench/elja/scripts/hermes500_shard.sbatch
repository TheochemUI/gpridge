#!/usr/bin/env bash
# Hermes 500 under NWChem HF/3-21G, sharded four ways across Elja.
#
# Cell flags beyond the fixed surface come from DIMER_FLAGS so an arm can be
# selected without editing the recipe. OUT is exported: the xargs subshells
# gzip each cell log through it, and an unexported OUT sends every log to an
# unwritable path and loses the whole run's diagnostics.
#SBATCH --job-name=h5
#SBATCH --partition=128cpu_256mem
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=128
#SBATCH --time=10:00:00
#SBATCH --array=0-3
set -uo pipefail
# One core per cell. Without this each concurrent cell opens a BLAS thread
# pool sized to the whole node, so the cells fight for the same cores and the
# per-phase cost rises by roughly six times -- enough to push cells that
# converge in two minutes past a one-hour wall.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_DYNAMIC=false
: "${CELLS_PER_SHARD:=32}"
: "${OUT:=$HOME/h500run}"
: "${SIF_SRC:=$HOME/gprd8.sif}"
: "${BINOVER:=$HOME/binoverZ}"
: "${DIMER_FLAGS:=--dimer-walk-mode classic}"
: "${MODEL_FLAGS:=--gp-model-profile gprd_zbl --gp-zbl-prior-mean true}"
: "${CELL_WALL_S:=3600}"
# Optional oracle overlay: bind a rebuilt libnwchemc over the image's
# baked engine, the same way BINOVER overlays the gprd binary.
: "${ORACLE_OVERLAY:=}"
ORACLE_BIND=""
[ -n "$ORACLE_OVERLAY" ] && \
    ORACLE_BIND="-B $ORACLE_OVERLAY:/opt/engine/libnwchemc.so"
export OUT SIF_SRC BINOVER DIMER_FLAGS MODEL_FLAGS CELL_WALL_S CELLS_PER_SHARD
export ORACLE_BIND
mkdir -p "$OUT"
RES=$OUT/results_shard${SLURM_ARRAY_TASK_ID}.txt; : > "$RES"
export TMPDIR="${SLURM_TMPDIR:-/tmp/rog32_${SLURM_JOB_ID}}"; mkdir -p "$TMPDIR"
SIF=$TMPDIR/gprd.sif; cp "$SIF_SRC" "$SIF" || exit 1
run_cell() {
  IFS=: read -r spin id mult scf <<< "$1"
  d=$SCRATCH/${spin}_${id}; rm -rf "$d"; mkdir -p "$d"
  t0=$SECONDS
  ( cd "$d" && timeout "$CELL_WALL_S" singularity exec \
      -B $BINOVER/gprd:/opt/gprbuild/gprd \
      -B $BINOVER/libgpr_optim.so:/opt/gprbuild/libgpr_optim.so \
      $ORACLE_BIND \
      "$SIF" /opt/gprbuild/gprd \
      --pos /opt/fixtures/$spin/$id/pos.con --orient /opt/fixtures/$spin/$id/direction.dat \
      --config /opt/fixtures/$spin/$id/params.bin \
      --potential nwchem --nwchem-basis 3-21G --nwchem-theory scf \
      --nwchem-charge 0 --nwchem-multiplicity $mult --nwchem-scf-type $scf \
      --nwchem-scf-thresh 1e-8 --nwchem-maxiter 200 \
      --uncertainty-mode map --hyperparameter-mode scg \
      $MODEL_FLAGS \
      --gp-barrier-floor 0 --gp-full-refits true \
      $DIMER_FLAGS \
      > o.log 2>&1 )
  rc=$?; secs=$((SECONDS-t0))
  ev=$(grep -oE 'image evaluations: [0-9]+' "$d/o.log"|grep -oE '[0-9]+'|tail -1)
  ph=$(grep -c 'Outer relaxation iteration:' "$d/o.log")
  echo "$spin/$id rc=$rc evals=${ev:-NA} conv=$(grep -c 'Final convergence obtained' "$d/o.log") phases=${ph:-NA} secs=$secs" >> "$RES"
  gzip -c "$d/o.log" > "$OUT/${spin}_${id}.o.log.gz" 2>/dev/null
  rm -rf "$d"
}
export -f run_cell; export SIF RES
export SCRATCH=$TMPDIR/cells; mkdir -p "$SCRATCH"
{ for i in $(seq -w 0 264); do echo "singlet:$i:1:rhf"; done
  for i in $(seq -w 0 234); do echo "doublet:$i:2:uhf"; done; } \
  | awk -v s=$SLURM_ARRAY_TASK_ID -v n=4 'NR % n == s' \
  | xargs -P "$CELLS_PER_SHARD" -n 1 bash -c 'run_cell "$@"' _
echo "RSHARD_${SLURM_ARRAY_TASK_ID}_DONE $(wc -l < "$RES")"
touch "$OUT/RSHARD_${SLURM_ARRAY_TASK_ID}_DONE"
