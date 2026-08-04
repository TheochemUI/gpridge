#!/usr/bin/env bash
# Re-run a named list of cells with a wall the reference itself would need.
#
# The 500-cell recipe caps a cell at one hour, but the published reference has
# a 95th percentile of 3390 s and a maximum of 6948 s, so that cap cuts off
# cells the reference is also slow on. Every cell that hit it here was still
# descending -- singlet/019 reached 0.0319 and singlet/027 0.0244 against a
# 0.01 criterion -- so the wall, not the search, ended them. Give each cell a
# long wall and several cores, since the per-phase cost on these is dominated
# by dense linear algebra that threads.
#SBATCH --job-name=h5rr
#SBATCH --partition=128cpu_256mem
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=128
#SBATCH --time=24:00:00
#SBATCH --array=0-3
set -uo pipefail
: "${CELL_LIST:=$HOME/fail_cells.txt}"
: "${OUT:=$HOME/h500rerun}"
: "${SIF_SRC:=$HOME/gprd8.sif}"
: "${BINOVER:=$HOME/binoverR}"
: "${MODEL_FLAGS:=--gp-model-profile gprd_zbl --gp-zbl-prior-mean false}"
: "${DIMER_FLAGS:=--dimer-walk-mode classic}"
: "${CELL_WALL_S:=43200}"
: "${THREADS_PER_CELL:=4}"
: "${CELLS_PER_SHARD:=8}"
: "${ORACLE_OVERLAY:=}"
ORACLE_BIND=""
[ -n "$ORACLE_OVERLAY" ] && \
    ORACLE_BIND="-B $ORACLE_OVERLAY:/opt/engine/libnwchemc.so"
export ORACLE_BIND
export OMP_NUM_THREADS=$THREADS_PER_CELL
export OPENBLAS_NUM_THREADS=$THREADS_PER_CELL
export MKL_NUM_THREADS=$THREADS_PER_CELL
export OMP_DYNAMIC=false
export OUT SIF_SRC BINOVER MODEL_FLAGS DIMER_FLAGS CELL_WALL_S
mkdir -p "$OUT"
RES=$OUT/results_shard${SLURM_ARRAY_TASK_ID}.txt; : > "$RES"
export TMPDIR="${SLURM_TMPDIR:-/tmp/rog32_${SLURM_JOB_ID}}"; mkdir -p "$TMPDIR"
SIF=$TMPDIR/gprd.sif; cp "$SIF_SRC" "$SIF" || exit 1
run_cell() {
  IFS=/ read -r spin id <<< "$1"
  local mult=1 scf=rhf
  [ "$spin" = doublet ] && { mult=2; scf=uhf; }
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
      --gp-barrier-floor 0 --gp-full-refits true \
      $MODEL_FLAGS $DIMER_FLAGS \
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
awk -v s=$SLURM_ARRAY_TASK_ID -v n=4 'NR % n == s' "$CELL_LIST" \
  | xargs -P "$CELLS_PER_SHARD" -n 1 bash -c 'run_cell "$@"' _
echo "RRSHARD_${SLURM_ARRAY_TASK_ID}_DONE $(wc -l < "$RES")"
touch "$OUT/RRSHARD_${SLURM_ARRAY_TASK_ID}_DONE"
