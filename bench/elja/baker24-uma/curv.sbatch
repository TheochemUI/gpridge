#!/bin/bash
#SBATCH --job-name=curv
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --time=0:40:00
#SBATCH --partition=any_cpu
#SBATCH --output=/users/home/rog32/curv-%j.out
R=/users/home/rog32/wt/gpr_optim/elja-final
E=/users/home/rog32/wt/gpr_optim/uma-ua/.pixi/envs/scalapack
export PATH=$HOME/.cxxshim:$E/bin:$PATH
export LD_LIBRARY_PATH=$R/build-fix:$R/build-fix/subprojects/readcon-core/cargo-target/release:$R/build-fix/subprojects/readcon-db/cargo-target/release:$E/lib:$E/lib/python3.12/site-packages/torch/lib
export OMP_NUM_THREADS=1
m=$R/bench_data/uma-md/uma-s-1p1-omol-03_h2co.elja.pt2
for tag in oie aie; do
  W=$HOME/curv_$tag; rm -rf $W; mkdir -p $W; cd $W
  cp $HOME/h2co_${tag}_saddle.con ./pos.con
  timeout 900 $R/build-fix/gprd --pos pos.con --potential uma --model "$m" \
    --task-name omol --uma-charge 0 --uma-spin 1 \
    --gp-model-profile gprd_zbl --gp-zbl-prior-mean true > run.log 2>&1
  echo "=== $tag rc=$? ==="
  grep -iE "curvature|converged|eigen|lowest|Saddle|energy" run.log | tail -8
done
