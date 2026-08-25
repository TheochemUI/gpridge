#!/bin/bash
#SBATCH --job-name=h2co-sym
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=12 --time=2:00:00
#SBATCH --partition=any_cpu
#SBATCH --output=/users/home/rog32/h2sym-%j.out
R=/users/home/rog32/wt/gpr_optim/elja-final
E=/users/home/rog32/wt/gpr_optim/uma-ua/.pixi/envs/scalapack
export PATH=$HOME/.cxxshim:$E/bin:$PATH
export LD_LIBRARY_PATH=$R/build-fix:$R/build-fix/subprojects/readcon-core/cargo-target/release:$R/build-fix/subprojects/readcon-db/cargo-target/release:$E/lib:$E/lib/python3.12/site-packages/torch/lib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$HOME/uma_h2sym; mkdir -p "$OUT"
RES=$HOME/h2sym_results.txt; : > "$RES"
sys=03_h2co
m=$R/bench_data/uma-md/uma-s-1p1-omol-$sys.elja.pt2
run_one() {
  NIM=$1
  W=$OUT/n$NIM; rm -rf "$W"; mkdir -p "$W"; cd "$W" || return
  S=$(date +%s)
  timeout 1500 $R/build-fix/gprn \
    --reactant $R/bench_data/baker/endpoints-irc/$sys/reactant.con \
    --product  $R/bench_data/baker/endpoints-irc/$sys/product.con \
    --nimages $NIM --converged-force 0.0514221 --max-iterations 1000 \
    --climbing-image true --idpp true --sidpp true --sidpp-geodesic true \
    --geometric-spring false --potential uma --model "$m" --task-name omol \
    --uma-charge 0 --uma-spin 1 \
    --gp-model-profile gprd_zbl --gp-zbl-prior-mean true \
    --gp-learn-noise true --seed-full-chain true --use-mmf false \
    --gp-observation-archive auto > run.log 2>&1
  rc=$?
  printf "nimages=%-4s rc=%-3s wall=%-6ss bar=%-11s %-16s outers=%s\n" "$NIM" "$rc" \
    "$(( $(date +%s) - S ))" \
    "$(grep -hoE "Barrier energy \(eV\): [0-9.eE+-]+" run.log | tail -1 | awk "{print \$4}")" \
    "$(grep -h "^Converged:" run.log | tail -1 | cut -c1-16)" \
    "$(grep -oE "Outer relaxation iterations: [0-9]+" run.log | tail -1 | awk "{print \$4}")" >> "$RES"
}
for NIM in 11 17 19; do run_one $NIM & done
wait
sort "$RES"
