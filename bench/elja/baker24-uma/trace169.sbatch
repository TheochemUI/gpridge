#!/usr/bin/env bash
#SBATCH --job-name=tr169
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=04:00:00
#SBATCH --partition=any_cpu
#SBATCH --output=/users/home/rog32/tr169-%j.out
set -uo pipefail
H=$HOME/var/scratch/2026-08/hermes-uma
source $H/env.sh
export LD_LIBRARY_PATH="$H_LIBS:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
W=$HOME/trace_169; rm -rf $W; mkdir -p $W/torch-scratch; cd $W
export TMPDIR=$W/torch-scratch
export TORCHINDUCTOR_CACHE_DIR=$W/torch-scratch/inductor
export TRITON_CACHE_DIR=$W/torch-scratch/triton
L=singlet_169
stdbuf -oL -eL $H_DRIVER \
  --pos $H/inputs/$L/pos.con \
  --orient $H/inputs/$L/direction.dat \
  --config $H/inputs/$L/params.bin \
  --potential uma --model $H/pkg_box/$L.pt2 \
  --task-name omol --uma-charge 0 --uma-spin 1 \
  --uncertainty-mode map --hyperparameter-mode scg \
  --gp-hssvd true --gp-no-output-norm true \
  --gp-observation-archive auto > trace.log 2>&1
echo "RC=$?"
tail -5 trace.log
