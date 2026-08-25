#!/bin/bash
#SBATCH --job-name=uma-hcn
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --time=1:30:00
#SBATCH --partition=any_cpu
#SBATCH --output=/users/home/rog32/hcn-%j.out
R=/users/home/rog32/wt/gpr_optim/elja-final
E=/users/home/rog32/wt/gpr_optim/uma-ua/.pixi/envs/scalapack
export PATH=$HOME/.cxxshim:$E/bin:$PATH
export LD_LIBRARY_PATH=$R/build-fix:$R/build-fix/subprojects/readcon-core/cargo-target/release:$R/build-fix/subprojects/readcon-db/cargo-target/release:$E/lib:$E/lib/python3.12/site-packages/torch/lib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=$HOME/uma_rest/01_hcn; rm -rf "$W"; mkdir -p "$W"; cd "$W"
S=$(date +%s)
timeout 2700 $R/build-fix/gprn \
  --reactant $R/bench_data/baker/endpoints-irc/01_hcn/reactant.con \
  --product  $R/bench_data/baker/endpoints-irc/01_hcn/product.con \
  --nimages 18 --converged-force 0.0514221 --max-iterations 1000 \
  --climbing-image true --idpp true --sidpp true --sidpp-geodesic true \
  --geometric-spring false --potential uma \
  --model $R/bench_data/uma-md/uma-s-1p1-omol-hcn.elja.pt2 --task-name omol \
  --uma-charge 0 --uma-spin 1 \
  --gp-model-profile gprd_zbl --gp-zbl-prior-mean true \
  --gp-learn-noise true --seed-full-chain true --use-mmf false \
  --gp-observation-archive auto > run.log 2>&1
rc=$?
printf "%-26s rc=%-3s wall=%-6ss bar=%-11s %-22s oracled=%-4s calls=%s\n" "01_hcn" "$rc" \
  "$(( $(date +%s) - S ))" \
  "$(grep -hoE "Barrier energy \(eV\): [0-9.-]+" run.log | tail -1 | awk "{print \$4}")" \
  "$(grep -h "^Converged:" run.log | tail -1 | cut -c1-22)" \
  "$(grep -h "Saddle oracled" run.log | tail -1 | awk "{print \$3}")" \
  "$(grep -oE "oracle_calls=[0-9]+" run.log | tail -1 | cut -d= -f2)" >> $HOME/rest_results.txt
