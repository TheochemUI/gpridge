#!/bin/bash
#SBATCH --job-name=uma-aie2
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=18 --time=2:00:00
#SBATCH --partition=any_cpu
#SBATCH --output=/users/home/rog32/aie2-%j.out
#
# Same working configuration, run six cells at a time instead of one.
# Width is held to six because the refit is memory-bandwidth bound: a
# 24-wide run was measured at about 4x slower per cell with only four
# cells resident, so more width buys nothing and costs the per-cell cap.
R=/users/home/rog32/wt/gpr_optim/elja-final
E=/users/home/rog32/wt/gpr_optim/uma-ua/.pixi/envs/scalapack
export PATH=$HOME/.cxxshim:$E/bin:$PATH
export LD_LIBRARY_PATH=$R/build-fix:$R/build-fix/subprojects/readcon-core/cargo-target/release:$R/build-fix/subprojects/readcon-db/cargo-target/release:$E/lib:$E/lib/python3.12/site-packages/torch/lib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$HOME/uma_aie; mkdir -p "$OUT"
RES=$HOME/aie_results.txt; : > "$RES"

cell() {
  sys=$1
  case "$sys" in *anion*) ch=-1;; *cation*) ch=1;; *) ch=0;; esac
  m=$R/bench_data/uma-md/uma-s-1p1-omol-$sys.elja.pt2
  [ "$sys" = 01_hcn ] && m=$R/bench_data/uma-md/uma-s-1p1-omol-hcn.elja.pt2
  W=$OUT/$sys; rm -rf "$W"; mkdir -p "$W"; cd "$W" || return
  S=$(date +%s)
  timeout 1200 $R/build-fix/gprn \
    --reactant $R/bench_data/baker/endpoints-irc/$sys/reactant.con \
    --product  $R/bench_data/baker/endpoints-irc/$sys/product.con \
    --nimages 18 --converged-force 0.0514221 --max-iterations 1000 \
    --climbing-image true --idpp true --sidpp true --sidpp-geodesic true \
    --geometric-spring false --potential uma --model "$m" --task-name omol \
    --uma-charge $ch --uma-spin 1 \
    --nebmode gp_aie --gp-model-profile gprd_zbl --gp-zbl-prior-mean true \
    --gp-learn-noise true --seed-full-chain true --use-mmf false \
    --gp-observation-archive auto \
    > run.log 2>&1
  rc=$?
  printf "%-26s rc=%-3s wall=%-6ss bar=%-11s %-22s oracled=%-4s calls=%s\n" "$sys" "$rc" \
    "$(( $(date +%s) - S ))" \
    "$(grep -hoE 'Barrier energy \(eV\): [0-9.-]+' run.log | tail -1 | awk '{print $4}')" \
    "$(grep -h '^Converged:' run.log | tail -1 | cut -c1-22)" \
    "$(grep -h 'Saddle oracled' run.log | tail -1 | awk '{print $3}')" \
    "$(grep -oE 'oracle_calls=[0-9]+' run.log | tail -1 | cut -d= -f2)" >> "$RES"
}

n=0
for sys in 01_hcn 08_formyloxyethyl 11_trans_butadiene 13_hf_abstraction 14_vinyl_alcohol 15_hocl 16_h2po4_anion 17_claisen 18_silylene_insertion 19_hnccs 20_hconh3_cation 21_acrolein_rot 22_hconhoh 23_hcn_h2 24_h2cnh 25_hcnh2 09_parentdielsalder 12_ethane_h2_abstraction; do
  cell "$sys" &
  n=$((n+1))
  if [ $(( n % 6 )) -eq 0 ]; then wait; fi
done
wait
sort "$RES"
