#!/usr/bin/env bash
#SBATCH --job-name=herm-fix5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --partition=any_cpu
#SBATCH --output=/users/home/rog32/hermfix5-%j.out
set -uo pipefail
H=$HOME/var/scratch/2026-08/hermes-uma
source $H/env.sh
export LD_LIBRARY_PATH="$H_LIBS:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
for L in singlet_169 singlet_207 singlet_236 singlet_243 singlet_252; do
(
  D=$H/cells/gp_dimer/$L
  rm -rf "$D"; mkdir -p "$D"
  $H_PYTHON $H_RUNNER --cell "$D" --arm gp_dimer --kind gp \
    --driver $H_DRIVER \
    --pos $H/inputs/$L/pos.con \
    --direction $H/inputs/$L/direction.dat \
    --params $H/inputs/$L/params.bin \
    --model $H/pkg_box/$L.pt2 --task omol --charge 0 --spin 1 \
    --fmax 0.01 --timeout 5400 --out "$D/result.json"
  echo "CELL $L rc=$?"
) &
done
wait
echo "ALL DONE"
for L in singlet_169 singlet_207 singlet_236 singlet_243 singlet_252; do
  f=$H/cells/gp_dimer/$L/result.json
  [ -f "$f" ] && echo "$L OK" || echo "$L MISSING"
done
