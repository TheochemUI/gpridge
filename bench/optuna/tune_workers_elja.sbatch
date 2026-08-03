#!/usr/bin/env bash
# Elja worker for the Optuna GPRD study. One node per array task; cells
# run through the gprd8 image with the binoverTUNE binary (built on the
# devbox, carries --dimer-honesty-scale) bound over /opt/gprbuild and the
# fixtures baked into the image. All 24 cells of a trial run in one batch.
#
#   sbatch --array=0-1 tune_workers_elja.sbatch
#
#SBATCH --job-name=gprdtune
#SBATCH --partition=128cpu_256mem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=/users/home/rog32/tune/gprdtune_%A_%a.log
source /etc/profile
ml GCCcore/14.2.0 Python/3.13.1
set -uo pipefail

W=/tmp/rog32_tune_${SLURM_ARRAY_TASK_ID:-0}
rm -rf "$W"; mkdir -p "$W"
cp "$HOME/gprd8.sif" "$W/gprd.sif"
cp -r "$HOME/nwbasis" "$W/nwbasis"
export SINGULARITY_BIND="$W/nwbasis:/opt/nwchem/src/basis/libraries,$HOME/binoverTUNE:/opt/gprbuild"
export SINGULARITYENV_NWCHEM_BASIS_LIBRARY=/opt/nwchem/src/basis/libraries/

TRIALS=${TRIALS:-40}
JOBS=${JOBS:-24}
STUDY=${STUDY:-gprd-tune-v1}
CELLS=${CELLS:-$HOME/tune/tune_cells.txt}
TIMEOUT=${TIMEOUT:-1800}
exec python3 "$HOME/tune/tune_gprd.py" \
    --study "$STUDY" \
    --workdir "$HOME/tune" \
    --cells "$CELLS" \
    --storage "$HOME/tune/$STUDY.journal" \
    --fixtures /opt/fixtures \
    --bin /opt/gprbuild/gprd \
    --wrap "singularity exec $W/gprd.sif" \
    --timeout "$TIMEOUT" \
    --trials "$TRIALS" --jobs "$JOBS"
