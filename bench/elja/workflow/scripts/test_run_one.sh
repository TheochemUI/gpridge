#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
WRAPPER="$ROOT/workflow/scripts/run_one.sh"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

REPO="$TMP/repo"
mkdir -p "$REPO/.pixi/envs/scalapack/lib/python3.12/site-packages"
SP="$REPO/.pixi/envs/scalapack/lib/python3.12/site-packages"
mkdir -p "$SP/torch" "$SP/torch/lib" "$SP/metatensor/lib" "$SP/vesin/lib"
for pkg in metatensor metatomic; do
    for torch_abi in 2.7 2.8 2.10; do
        mkdir -p "$SP/$pkg/torch/torch-$torch_abi/lib"
    done
done
printf "__version__ = '2.8.0+cpu'\n" > "$SP/torch/version.py"
mkdir -p "$REPO/build"
: > "$REPO/pixi.toml"
{
    printf '#!/usr/bin/env bash\n'
    printf 'set -euo pipefail\n'
    printf 'case "${FAKE_RUN_MODE:-success}" in\n'
    printf '  dimerpaper)\n'
    printf '    printf "Final convergence obtained after 37 relaxation phases (total number of image evaluations: 40).\\n"\n'
    printf '    printf "Elapsed time: 2777.33s\\n"\n'
    printf '    printf "Saddle energy (eV): -6232.319769\\n"\n'
    printf '    printf "Converged: yes\\n"\n'
    printf '    printf "Outer relaxation iteration: 36\\n"\n'
    printf '    ;;\n'
    printf '  success)\n'
    printf '    printf "PWD:%%s\\n" "$PWD"\n'
    printf '    printf "LD_LIBRARY_PATH:%%s\\n" "$LD_LIBRARY_PATH"\n'
    printf '    : > gpr_optim_out.h5\n'
    printf '    printf "Elapsed time: 1.25s\\n"\n'
    printf '    printf "Phase timing summary:\\n"\n'
    printf '    printf " Accurate potential: 0.77s across 19 calls\\n"\n'
    printf '    printf " GP optimize: 0.31s across 5 calls\\n"\n'
    printf '    printf " GP fixed-theta refresh: 0.04s across 2 calls\\n"\n'
    printf '    printf " GP predict: 0.08s across 11 calls\\n"\n'
    printf '    printf " GP mode: 0.02s across 2 calls\\n"\n'
    printf '    printf " mean: 0.07s across 11 calls\\n"\n'
    printf '    printf " variance: 0.01s across 11 calls\\n"\n'
    printf '    printf " Search control / geometry: 0.03s\\n"\n'
    printf '    printf "Oracle calls: 17 (neb=17, dimer=0)\\n"\n'
    printf '    printf "Outer relaxation iteration: 16\\n"\n'
    printf '    printf "Barrier energy (eV): 2.26\\n"\n'
    printf '    printf "Converged: yes\\n"\n'
    printf '    ;;\n'
    printf '  dimerrefined)\n'
    printf '    printf "Elapsed time: 3.50s\\n"\n'
    printf '    printf "Final convergence obtained after 1 relaxation phases (total number of image evaluations: 15).\\n"\n'
    printf '    printf -- "-0.590321\\n"\n'
    printf '    printf "Oracle calls: 41 (neb=37, dimer=4)\\n"\n'
    printf '    printf "Outer relaxation iteration: 18\\n"\n'
    printf '    printf "Barrier energy (eV): 2.41\\n"\n'
    printf '    printf "Converged: yes (dimer-refined)\\n"\n'
    printf '    ;;\n'
    printf '  nonconverged)\n'
    printf '    printf "Elapsed time: 2.00s\\n"\n'
    printf '    printf "Oracle calls: 4 (neb=4, dimer=0)\\n"\n'
    printf '    printf "Outer relaxation iteration: 2\\n"\n'
    printf '    printf "Barrier energy (eV): 3.05\\n"\n'
    printf '    printf "Converged: no\\n"\n'
    printf '    exit 2\n'
    printf '    ;;\n'
    printf '  negativebarrier)\n'
    printf '    printf "Elapsed time: 2.25s\\n"\n'
    printf '    printf "Oracle calls: 6 (neb=6, dimer=0)\\n"\n'
    printf '    printf "Outer relaxation iteration: 3\\n"\n'
    printf '    printf "Barrier energy (eV): -0.04\\n"\n'
    printf '    printf "Reverse barrier (eV): -0.31\\n"\n'
    printf '    printf "Converged: yes\\n"\n'
    printf '    ;;\n'
    printf '  dimerrefinedabs)\n'
    printf '    printf "Elapsed time: 3.50s\\n"\n'
    printf '    printf "Oracle calls: 131 (neb=108, dimer=23)\\n"\n'
    printf '    printf "Outer relaxation iteration: 9\\n"\n'
    printf '    printf "Saddle energy (eV): -4182.89\\n"\n'
    printf '    printf "Saddle energy zero-level (eV): -4182.89\\n"\n'
    printf '    printf "Barrier energy (eV): 2.96291\\n"\n'
    printf '    printf "Reverse barrier (eV): 2.53533\\n"\n'
    printf '    printf "Converged: yes\\n"\n'
    printf '    ;;\n'
    printf '  overparity)\n'
    printf '    printf "Accurate potential: 1.50s across 27 calls\\n"\n'
    printf '    printf "Oracle calls: 25 (neb=25, dimer=0)\\n"\n'
    printf '    printf "Outer relaxation iteration: 13\\n"\n'
    printf '    sleep 60\n'
    printf '    ;;\n'
    printf '  livedimerobservations)\n'
    printf '    printf "Full-data rebuild: assemble observations n=54 dim=69.\\n"\n'
    printf '    sleep 60\n'
    printf '    ;;\n'
    printf '  finaloverparity)\n'
    printf '    sleep 1\n'
    printf '    printf "Elapsed time: 1.75s\\n"\n'
    printf '    printf "Accurate potential: 1.50s across 28 calls\\n"\n'
    printf '    printf "total number of image evaluations: 28\\n"\n'
    printf '    printf "Outer relaxation iteration: 13\\n"\n'
    printf '    ;;\n'
    printf '  walloverparity)\n'
    printf '    sleep 1\n'
    printf '    printf "Elapsed time: 6.00s\\n"\n'
    printf '    printf "Accurate potential: 2.50s across 26 calls\\n"\n'
    printf '    printf "total number of image evaluations: 23\\n"\n'
    printf '    printf "Outer relaxation iteration: 12\\n"\n'
    printf '    ;;\n'
    printf '  livewalloverparity)\n'
    printf '    printf "[gp_oie] outer=3 ntrain=6\\n"\n'
    printf '    sleep 60\n'
    printf '    ;;\n'
    printf '  staleelapsedoverparity)\n'
    printf '    printf "[gp_oie] outer=3 ntrain=6\\n"\n'
    printf '    printf "Elapsed time: 0.27s\\n"\n'
    printf '    sleep 60\n'
    printf '    ;;\n'
    printf '  sleep)\n'
    printf '    printf "[gp_oie] outer=3 ntrain=6\\n"\n'
    printf '    sleep 60\n'
    printf '    ;;\n'
    printf '  nestedtimeout)\n'
    printf '    printf "[gp_oie] outer=3 ntrain=6\\n"\n'
    printf '    printf "Elapsed time: 0.27s\\n"\n'
    printf '    printf "Outer relaxation iteration: 0\\n"\n'
    printf '    sleep 60\n'
    printf '    ;;\n'
    printf '  fail)\n'
    printf '    printf "boom\\n"\n'
    printf '    exit 7\n'
    printf '    ;;\n'
    printf '  undefinedbarrier)\n'
    printf '    printf "Elapsed time: 1.00s\\n"\n'
    printf '    printf "Oracle calls: 2 (neb=2, dimer=0)\\n"\n'
    printf '    printf "Outer relaxation iteration: 0\\n"\n'
    printf '    printf -- "-4182.89\\n"\n'
    printf '    printf "Saddle energy (eV): -4182.89\\n"\n'
    printf '    printf "Barrier energy (eV): nan  (forward: E_saddle - E_reactant)\\n"\n'
    printf '    printf "Reverse barrier (eV): nan  (E_saddle - E_product)\\n"\n'
    printf '    printf "Converged: yes\\n"\n'
    printf '    ;;\n'
    printf '  printedbarrier)\n'
    printf '    printf "Elapsed time: 1.00s\\n"\n'
    printf '    printf "Oracle calls: 2 (neb=2, dimer=0)\\n"\n'
    printf '    printf "Outer relaxation iteration: 0\\n"\n'
    printf '    printf -- "-4182.89\\n"\n'
    printf '    printf "Saddle energy (eV): -4182.89\\n"\n'
    printf '    printf "Barrier energy (eV): %%s  (forward: E_saddle - E_reactant)\\n" "$FAKE_BARRIER"\n'
    printf '    if [[ -n "${FAKE_REVERSE:-}" ]]; then\n'
    printf '      printf "Reverse barrier (eV): %%s  (E_saddle - E_product)\\n" "$FAKE_REVERSE"\n'
    printf '    fi\n'
    printf '    printf "Converged: yes\\n"\n'
    printf '    ;;\n'
    printf 'esac\n'
} > "$REPO/build/gprn"
chmod +x "$REPO/build/gprn"
cp "$REPO/build/gprn" "$REPO/build/gprd"

FAKE_MPI="$TMP/mpirun"
{
    printf '#!/usr/bin/env bash\n'
    printf 'set -euo pipefail\n'
    printf 'printf "mpirun used for ranks=1\\n" >&2\n'
    printf 'exit 91\n'
} > "$FAKE_MPI"
chmod +x "$FAKE_MPI"

run_wrapper() {
    local mode=$1
    local log=$2
    local json=$3
    FAKE_RUN_MODE="$mode" MPI_RUN="$FAKE_MPI" "$WRAPPER" \
        --repo "$REPO" \
        --build-dir build \
        --pixi-env scalapack \
        --bin-name gprn \
        --ranks 1 \
        --system baker_02_hcch \
        --cfg map_scg \
        --trial 1 \
        --log "$log" \
        --json "$json" \
        --sys-args "--reactant r --product p" \
        --cfg-flags "--uncertainty-mode map --hyperparameter-mode scg"
}

SUCCESS_LOG="$TMP/success/run.log"
SUCCESS_JSON="$TMP/success/run.json"
run_wrapper success "$SUCCESS_LOG" "$SUCCESS_JSON"
grep -q '"rc":0' "$SUCCESS_JSON"
grep -q '"evals":17' "$SUCCESS_JSON"
grep -q '"accurate_calls":19' "$SUCCESS_JSON"
grep -q '"accurate_wall_s":0.77' "$SUCCESS_JSON"
grep -q '"gp_optimize_wall_s":0.31' "$SUCCESS_JSON"
grep -q '"gp_optimize_calls":5' "$SUCCESS_JSON"
grep -q '"gp_fixed_theta_refresh_wall_s":0.04' "$SUCCESS_JSON"
grep -q '"gp_fixed_theta_refresh_calls":2' "$SUCCESS_JSON"
grep -q '"gp_predict_wall_s":0.08' "$SUCCESS_JSON"
grep -q '"gp_predict_calls":11' "$SUCCESS_JSON"
grep -q '"gp_mean_wall_s":0.07' "$SUCCESS_JSON"
grep -q '"gp_mean_calls":11' "$SUCCESS_JSON"
grep -q '"gp_variance_wall_s":0.01' "$SUCCESS_JSON"
grep -q '"gp_variance_calls":11' "$SUCCESS_JSON"
grep -q '"gp_mode_wall_s":0.02' "$SUCCESS_JSON"
grep -q '"gp_mode_calls":2' "$SUCCESS_JSON"
grep -q '"other_control_wall_s":0.03' "$SUCCESS_JSON"
grep -q '"endpoint_eV":2.26' "$SUCCESS_JSON"
grep -q '"converged":"yes"' "$SUCCESS_JSON"
grep -q '"outer_iters":16' "$SUCCESS_JSON"
grep -q "PWD:$TMP/success/work" "$SUCCESS_LOG"
grep -q "metatensor/torch/torch-2.8/lib" "$SUCCESS_LOG"
grep -q "metatomic/torch/torch-2.8/lib" "$SUCCESS_LOG"
! grep -q "torch-2.7/lib" "$SUCCESS_LOG"
! grep -q "torch-2.10/lib" "$SUCCESS_LOG"
[[ -f "$TMP/success/work/gpr_optim_out.h5" ]]
[[ ! -f "$REPO/gpr_optim_out.h5" ]]

DIMER_PAPER_LOG="$TMP/dimer-paper/run.log"
DIMER_PAPER_JSON="$TMP/dimer-paper/run.json"
FAKE_RUN_MODE=dimerpaper MPI_RUN="$FAKE_MPI" "$WRAPPER" \
    --repo "$REPO" \
    --build-dir build \
    --pixi-env scalapack \
    --bin-name gprd \
    --ranks 1 \
    --system hermes_doublet_163 \
    --cfg map_scg_hssvd_nonorm \
    --trial 1 \
    --log "$DIMER_PAPER_LOG" \
    --json "$DIMER_PAPER_JSON" \
    --sys-args "--init i --mode dimer" \
    --cfg-flags "--uncertainty-mode map --hyperparameter-mode scg"
grep -q '"rc":0' "$DIMER_PAPER_JSON"
grep -q '"evals":40' "$DIMER_PAPER_JSON"
grep -q '"endpoint_eV":-6232.319769' "$DIMER_PAPER_JSON"
grep -q '"converged":"yes"' "$DIMER_PAPER_JSON"
grep -q '"outer_iters":36' "$DIMER_PAPER_JSON"

DIMER_REFINED_LOG="$TMP/dimer-refined/run.log"
DIMER_REFINED_JSON="$TMP/dimer-refined/run.json"
run_wrapper dimerrefined "$DIMER_REFINED_LOG" "$DIMER_REFINED_JSON"
grep -q '"rc":0' "$DIMER_REFINED_JSON"
grep -q '"evals":41' "$DIMER_REFINED_JSON"
grep -q '"endpoint_eV":2.41' "$DIMER_REFINED_JSON"
grep -q '"converged":"yes"' "$DIMER_REFINED_JSON"
grep -q '"outer_iters":18' "$DIMER_REFINED_JSON"

NONCONV_LOG="$TMP/nonconverged.log"
NONCONV_JSON="$TMP/nonconverged.json"
run_wrapper nonconverged "$NONCONV_LOG" "$NONCONV_JSON"
grep -q '"rc":2' "$NONCONV_JSON"
grep -q '"evals":4' "$NONCONV_JSON"
grep -q '"endpoint_eV":3.05' "$NONCONV_JSON"
grep -q '"converged":"no"' "$NONCONV_JSON"
grep -q '"outer_iters":2' "$NONCONV_JSON"

NEGATIVE_BARRIER_LOG="$TMP/negative-barrier/run.log"
NEGATIVE_BARRIER_JSON="$TMP/negative-barrier/run.json"
FAKE_RUN_MODE=negativebarrier MPI_RUN="$FAKE_MPI" "$WRAPPER" \
    --repo "$REPO" \
    --build-dir build \
    --pixi-env scalapack \
    --bin-name gprn \
    --ranks 1 \
    --system baker_14_vinyl_alcohol \
    --cfg map_scg \
    --trial 1 \
    --log "$NEGATIVE_BARRIER_LOG" \
    --json "$NEGATIVE_BARRIER_JSON" \
    --sys-args "--reactant r --product p" \
    --cfg-flags "--uncertainty-mode map --hyperparameter-mode scg" \
    --require-nonnegative-barriers
grep -q '"rc":125' "$NEGATIVE_BARRIER_JSON"
grep -q '"endpoint_eV":-0.04' "$NEGATIVE_BARRIER_JSON"
grep -q '"parity_reason":"negative_barrier' "$NEGATIVE_BARRIER_JSON"

# A gprn run that finishes through dimer refinement prints an absolute
# "Saddle energy (eV)" as well as its barrier. The absolute energy is
# negative for every real system, so reading it as the forward barrier
# rejects exactly the cells that converged.
DIMER_REFINED_LOG="$TMP/dimer-refined/run.log"
DIMER_REFINED_JSON="$TMP/dimer-refined/run.json"
FAKE_RUN_MODE=dimerrefinedabs MPI_RUN="$FAKE_MPI" "$WRAPPER" \
    --repo "$REPO" \
    --build-dir build \
    --pixi-env scalapack \
    --bin-name gprn \
    --ranks 1 \
    --system baker_14_vinyl_alcohol \
    --cfg map_scg \
    --trial 1 \
    --log "$DIMER_REFINED_LOG" \
    --json "$DIMER_REFINED_JSON" \
    --sys-args "--reactant r --product p" \
    --cfg-flags "--uncertainty-mode map --hyperparameter-mode scg" \
    --require-nonnegative-barriers
grep -q '"endpoint_eV":2.96291' "$DIMER_REFINED_JSON"
grep -q '"rc":0' "$DIMER_REFINED_JSON"
if grep -q 'negative_barrier' "$DIMER_REFINED_JSON"; then
    echo "dimer-refined run wrongly rejected as negative_barrier" >&2
    exit 1
fi

# A printed nan barrier is missing. The absolute saddle energy on the
# same log must not be recorded in its place.
UNDEFINED_LOG="$TMP/undefined-barrier/run.log"
UNDEFINED_JSON="$TMP/undefined-barrier/run.json"
FAKE_RUN_MODE=undefinedbarrier MPI_RUN="$FAKE_MPI" "$WRAPPER" \
    --repo "$REPO" \
    --build-dir build \
    --pixi-env scalapack \
    --bin-name gprn \
    --ranks 1 \
    --system baker_14_vinyl_alcohol \
    --cfg map_scg \
    --trial 1 \
    --log "$UNDEFINED_LOG" \
    --json "$UNDEFINED_JSON" \
    --sys-args "--reactant r --product p" \
    --cfg-flags "--uncertainty-mode map --hyperparameter-mode scg" \
    --require-nonnegative-barriers
grep -q '"rc":0' "$UNDEFINED_JSON"
grep -q '"endpoint_eV":null' "$UNDEFINED_JSON"
if grep -q '4182.89' "$UNDEFINED_JSON"; then
    echo "undefined barrier substituted the saddle energy" >&2
    exit 1
fi
if grep -q 'negative_barrier' "$UNDEFINED_JSON"; then
    echo "undefined barrier rejected as negative_barrier" >&2
    exit 1
fi

FAIL_LOG="$TMP/fail.log"
FAIL_JSON="$TMP/fail.json"
set +e
run_wrapper fail "$FAIL_LOG" "$FAIL_JSON"
FAIL_STATUS=$?
set -e
[[ "$FAIL_STATUS" -eq 7 ]]
grep -q '"rc":7' "$FAIL_JSON"
grep -q '"evals":null' "$FAIL_JSON"
grep -q '"endpoint_eV":null' "$FAIL_JSON"

TIMEOUT_LOG="$TMP/timeout.log"
TIMEOUT_JSON="$TMP/timeout.json"
set +e
FAKE_RUN_MODE=sleep MPI_RUN="$FAKE_MPI" timeout 2s "$WRAPPER" \
    --repo "$REPO" \
    --build-dir build \
    --pixi-env scalapack \
    --bin-name gprn \
    --ranks 1 \
    --system baker_01_hcn \
    --cfg map_scg \
    --trial 1 \
    --log "$TIMEOUT_LOG" \
    --json "$TIMEOUT_JSON" \
    --sys-args "--reactant r --product p" \
    --cfg-flags "--uncertainty-mode map --hyperparameter-mode scg"
TIMEOUT_STATUS=$?
set -e
[[ "$TIMEOUT_STATUS" -eq 124 ]]
grep -q '"rc":124' "$TIMEOUT_JSON"
grep -q '"evals":null' "$TIMEOUT_JSON"
grep -q '"endpoint_eV":null' "$TIMEOUT_JSON"

NESTED_TIMEOUT_LOG="$TMP/nested-timeout.log"
NESTED_TIMEOUT_JSON="$TMP/nested-timeout.json"
set +e
FAKE_RUN_MODE=nestedtimeout MPI_RUN="$FAKE_MPI" timeout 2s "$WRAPPER" \
    --repo "$REPO" \
    --build-dir build \
    --pixi-env scalapack \
    --bin-name gprn \
    --ranks 1 \
    --system baker_02_hcch \
    --cfg map_scg \
    --trial 1 \
    --log "$NESTED_TIMEOUT_LOG" \
    --json "$NESTED_TIMEOUT_JSON" \
    --sys-args "--reactant r --product p" \
    --cfg-flags "--uncertainty-mode map --hyperparameter-mode scg"
NESTED_TIMEOUT_STATUS=$?
set -e
[[ "$NESTED_TIMEOUT_STATUS" -eq 124 ]]
grep -q '"rc":124' "$NESTED_TIMEOUT_JSON"
grep -q '"outer_iters":4' "$NESTED_TIMEOUT_JSON"
! grep -q '"wall_internal_s":0.27' "$NESTED_TIMEOUT_JSON"

PARITY_LOG="$TMP/parity.log"
PARITY_JSON="$TMP/parity.json"
set +e
FAKE_RUN_MODE=overparity MPI_RUN="$FAKE_MPI" timeout 10s "$WRAPPER" \
    --repo "$REPO" \
    --build-dir build \
    --pixi-env scalapack \
    --bin-name gprn \
    --ranks 1 \
    --system baker_01_hcn \
    --cfg map_lbfgs_hssvd_rrr_preemd \
    --trial 1 \
    --log "$PARITY_LOG" \
    --json "$PARITY_JSON" \
    --sys-args "--reactant r --product p" \
    --cfg-flags "--uncertainty-mode map --hyperparameter-mode map_lbfgs" \
    --max-accurate-calls 26 \
    --max-outer-iters 12
PARITY_STATUS=$?
set -e
[[ "$PARITY_STATUS" -eq 0 ]]
grep -q '"rc":125' "$PARITY_JSON"
grep -q '"evals":25' "$PARITY_JSON"
grep -q '"accurate_calls":27' "$PARITY_JSON"
grep -q '"outer_iters":13' "$PARITY_JSON"
grep -q '"parity_reason":".*exceeds max_' "$PARITY_JSON"
grep -q 'parity guard:' "$PARITY_LOG"

LIVE_DIMER_PARITY_LOG="$TMP/live-dimer-parity.log"
LIVE_DIMER_PARITY_JSON="$TMP/live-dimer-parity.json"
set +e
FAKE_RUN_MODE=livedimerobservations MPI_RUN="$FAKE_MPI" PARITY_POLL_SECONDS=0.1 timeout 10s "$WRAPPER" \
    --repo "$REPO" \
    --build-dir build \
    --pixi-env scalapack \
    --bin-name gprd \
    --ranks 1 \
    --system hermes_doublet_137 \
    --cfg map_scg_hssvd_nonorm \
    --trial 1 \
    --log "$LIVE_DIMER_PARITY_LOG" \
    --json "$LIVE_DIMER_PARITY_JSON" \
    --sys-args "--pos p --orient o --config c" \
    --cfg-flags "--uncertainty-mode map --hyperparameter-mode scg" \
    --max-evals 44 \
    --max-accurate-calls 44
LIVE_DIMER_PARITY_STATUS=$?
set -e
[[ "$LIVE_DIMER_PARITY_STATUS" -eq 0 ]]
grep -q '"rc":125' "$LIVE_DIMER_PARITY_JSON"
grep -q '"evals":54' "$LIVE_DIMER_PARITY_JSON"
grep -q '"parity_reason":"evals=54 exceeds max_evals=44"' "$LIVE_DIMER_PARITY_JSON"
grep -q 'parity guard:' "$LIVE_DIMER_PARITY_LOG"

FINAL_PARITY_LOG="$TMP/final-parity.log"
FINAL_PARITY_JSON="$TMP/final-parity.json"
FAKE_RUN_MODE=finaloverparity MPI_RUN="$FAKE_MPI" PARITY_POLL_SECONDS=2 "$WRAPPER" \
    --repo "$REPO" \
    --build-dir build \
    --pixi-env scalapack \
    --bin-name gprd \
    --ranks 1 \
    --system d016 \
    --cfg map_lbfgs_hssvd_rrr_preemd \
    --trial 1 \
    --log "$FINAL_PARITY_LOG" \
    --json "$FINAL_PARITY_JSON" \
    --sys-args "--pos p --orient o --config c" \
    --cfg-flags "--uncertainty-mode map --hyperparameter-mode map_lbfgs" \
    --max-evals 25 \
    --max-accurate-calls 26 \
    --max-outer-iters 12
grep -q '"rc":125' "$FINAL_PARITY_JSON"
grep -q '"evals":28' "$FINAL_PARITY_JSON"
grep -q '"accurate_calls":28' "$FINAL_PARITY_JSON"
grep -q '"outer_iters":13' "$FINAL_PARITY_JSON"
grep -q '"parity_reason":".*exceeds max_' "$FINAL_PARITY_JSON"
grep -q 'parity guard:' "$FINAL_PARITY_LOG"

WALL_PARITY_LOG="$TMP/wall-parity.log"
WALL_PARITY_JSON="$TMP/wall-parity.json"
FAKE_RUN_MODE=walloverparity MPI_RUN="$FAKE_MPI" PARITY_POLL_SECONDS=2 "$WRAPPER" \
    --repo "$REPO" \
    --build-dir build \
    --pixi-env scalapack \
    --bin-name gprd \
    --ranks 1 \
    --system d016 \
    --cfg map_lbfgs_hssvd_rrr_preemd \
    --trial 1 \
    --log "$WALL_PARITY_LOG" \
    --json "$WALL_PARITY_JSON" \
    --sys-args "--pos p --orient o --config c" \
    --cfg-flags "--uncertainty-mode map --hyperparameter-mode map_lbfgs" \
    --max-evals 23 \
    --max-accurate-calls 26 \
    --max-outer-iters 12 \
    --max-internal-wall-s 5.10591
grep -q '"rc":125' "$WALL_PARITY_JSON"
grep -q '"evals":23' "$WALL_PARITY_JSON"
grep -q '"accurate_calls":26' "$WALL_PARITY_JSON"
grep -q '"outer_iters":12' "$WALL_PARITY_JSON"
grep -q '"parity_reason":"internal_wall_s=6.00 exceeds max_internal_wall_s=5.10591"' "$WALL_PARITY_JSON"
grep -q 'parity guard:' "$WALL_PARITY_LOG"

LIVE_WALL_PARITY_LOG="$TMP/live-wall-parity.log"
LIVE_WALL_PARITY_JSON="$TMP/live-wall-parity.json"
set +e
FAKE_RUN_MODE=livewalloverparity MPI_RUN="$FAKE_MPI" PARITY_POLL_SECONDS=0.1 timeout 5s "$WRAPPER" \
    --repo "$REPO" \
    --build-dir build \
    --pixi-env scalapack \
    --bin-name gprn \
    --ranks 1 \
    --system baker_02_hcch \
    --cfg map_scg \
    --trial 1 \
    --log "$LIVE_WALL_PARITY_LOG" \
    --json "$LIVE_WALL_PARITY_JSON" \
    --sys-args "--reactant r --product p" \
    --cfg-flags "--uncertainty-mode map --hyperparameter-mode scg" \
    --max-internal-wall-s 0.25
LIVE_WALL_PARITY_STATUS=$?
set -e
[[ "$LIVE_WALL_PARITY_STATUS" -eq 0 ]]
grep -q '"rc":125' "$LIVE_WALL_PARITY_JSON"
grep -q '"outer_iters":4' "$LIVE_WALL_PARITY_JSON"
grep -q '"parity_reason":"wall_external_s=.*exceeds max_internal_wall_s=0.25"' "$LIVE_WALL_PARITY_JSON"
grep -q 'parity guard:' "$LIVE_WALL_PARITY_LOG"

STALE_WALL_PARITY_LOG="$TMP/stale-wall-parity.log"
STALE_WALL_PARITY_JSON="$TMP/stale-wall-parity.json"
set +e
FAKE_RUN_MODE=staleelapsedoverparity MPI_RUN="$FAKE_MPI" PARITY_POLL_SECONDS=0.1 timeout 5s "$WRAPPER" \
    --repo "$REPO" \
    --build-dir build \
    --pixi-env scalapack \
    --bin-name gprn \
    --ranks 1 \
    --system baker_02_hcch \
    --cfg map_scg \
    --trial 1 \
    --log "$STALE_WALL_PARITY_LOG" \
    --json "$STALE_WALL_PARITY_JSON" \
    --sys-args "--reactant r --product p" \
    --cfg-flags "--uncertainty-mode map --hyperparameter-mode scg" \
    --max-internal-wall-s 0.75
STALE_WALL_PARITY_STATUS=$?
set -e
[[ "$STALE_WALL_PARITY_STATUS" -eq 0 ]]
grep -q '"rc":125' "$STALE_WALL_PARITY_JSON"
grep -q '"outer_iters":4' "$STALE_WALL_PARITY_JSON"
grep -q '"parity_reason":"wall_external_s=.*exceeds max_internal_wall_s=0.75"' "$STALE_WALL_PARITY_JSON"
grep -q 'parity guard:' "$STALE_WALL_PARITY_LOG"

# iostream defaultfloat prints whole numbers and scientific barriers.
# A token miss records the saddle total, or null when that line is absent.
run_printed_barrier() {
    local printed=$1
    local slug=$2
    local log="$TMP/printed-$slug/run.log"
    local json="$TMP/printed-$slug/run.json"
    FAKE_RUN_MODE=printedbarrier FAKE_BARRIER="$printed" MPI_RUN="$FAKE_MPI" "$WRAPPER" \
        --repo "$REPO" \
        --build-dir build \
        --pixi-env scalapack \
        --bin-name gprn \
        --ranks 1 \
        --system baker_14_vinyl_alcohol \
        --cfg map_scg \
        --trial 1 \
        --log "$log" \
        --json "$json" \
        --sys-args "--reactant r --product p" \
        --cfg-flags "--uncertainty-mode map --hyperparameter-mode scg" \
        --require-nonnegative-barriers
    printf '%s\n' "$json"
}

assert_printed_barrier() {
    local json=$1
    local endpoint=$2
    local rc=$3
    local body
    body=$(cat "$json")
    if ! grep -q "\"endpoint_eV\":${endpoint}," "$json"; then
        echo "endpoint ${endpoint} missing: ${body}" >&2
        exit 1
    fi
    if ! grep -q "\"rc\":${rc}" "$json"; then
        echo "rc ${rc} missing: ${body}" >&2
        exit 1
    fi
    if grep -q '4182.89' "$json"; then
        echo "printed barrier substituted the saddle energy: ${body}" >&2
        exit 1
    fi
}

WHOLE_JSON=$(run_printed_barrier 2 whole)
assert_printed_barrier "$WHOLE_JSON" 2 0
if grep -q 'negative_barrier' "$WHOLE_JSON"; then
    echo "whole barrier rejected as negative_barrier" >&2
    exit 1
fi

ZERO_JSON=$(run_printed_barrier 0 zero)
assert_printed_barrier "$ZERO_JSON" 0 0

TINY_JSON=$(run_printed_barrier 9e-05 tiny)
assert_printed_barrier "$TINY_JSON" 9e-05 0

TINIER_JSON=$(run_printed_barrier 1e-05 tinier)
assert_printed_barrier "$TINIER_JSON" 1e-05 0

NEG_JSON=$(run_printed_barrier -0.5 negative)
assert_printed_barrier "$NEG_JSON" -0.5 125
grep -q '"parity_reason":"negative_barrier' "$NEG_JSON"

NAN_JSON=$(run_printed_barrier nan missing)
assert_printed_barrier "$NAN_JSON" null 0
if grep -q 'negative_barrier' "$NAN_JSON"; then
    echo "nan barrier rejected as negative_barrier" >&2
    exit 1
fi

# The reverse barrier uses the forward reader. A decimal-only read makes
# 2, 0, 9e-05, -2, and -1e-05 null, so the nonnegative check skips them.
# 9e-05 and -1e-05 must stay those tokens and must not become the saddle
# total. Every literal below is checked even when an earlier one missed.
LITERAL_MISSES=0
miss() {
    echo "$1" >&2
    LITERAL_MISSES=1
}
run_printed_reverse() {
    local forward=$1
    local reverse=$2
    local slug=$3
    local log="$TMP/printed-rev-$slug/run.log"
    local json="$TMP/printed-rev-$slug/run.json"
    FAKE_RUN_MODE=printedbarrier FAKE_BARRIER="$forward" FAKE_REVERSE="$reverse" \
        MPI_RUN="$FAKE_MPI" "$WRAPPER" \
        --repo "$REPO" \
        --build-dir build \
        --pixi-env scalapack \
        --bin-name gprn \
        --ranks 1 \
        --system baker_14_vinyl_alcohol \
        --cfg map_scg \
        --trial 1 \
        --log "$log" \
        --json "$json" \
        --sys-args "--reactant r --product p" \
        --cfg-flags "--uncertainty-mode map --hyperparameter-mode scg" \
        --require-nonnegative-barriers
    printf '%s\n' "$json"
}

assert_reverse_token() {
    local json=$1
    local forward=$2
    local reverse=$3
    local rc=$4
    local body
    body=$(cat "$json")
    if ! grep -q "\"endpoint_eV\":${forward}," "$json"; then
        miss "forward ${forward} missing: ${body}"
    fi
    if ! grep -q "\"rc\":${rc}" "$json"; then
        miss "rc ${rc} missing: ${body}"
    fi
    if ! grep -Fq "reverse_eV=${reverse}\"" "$json"; then
        miss "reverse ${reverse} missing: ${body}"
    fi
    if grep -q '4182.89' "$json"; then
        miss "reverse barrier substituted the saddle energy: ${body}"
    fi
}

REV_WHOLE=$(run_printed_reverse -0.25 2 rev-whole)
assert_reverse_token "$REV_WHOLE" -0.25 2 125

REV_ZERO=$(run_printed_reverse -0.25 0 rev-zero)
assert_reverse_token "$REV_ZERO" -0.25 0 125

REV_TINY=$(run_printed_reverse -0.25 9e-05 rev-tiny)
assert_reverse_token "$REV_TINY" -0.25 9e-05 125

REV_TINIER=$(run_printed_reverse -0.25 1e-05 rev-tinier)
assert_reverse_token "$REV_TINIER" -0.25 1e-05 125

REV_NEG_INT=$(run_printed_reverse 1.5 -2 rev-neg-int)
assert_reverse_token "$REV_NEG_INT" 1.5 -2 125

REV_NEG_EXP=$(run_printed_reverse 1.5 -9e-05 rev-neg-exp)
assert_reverse_token "$REV_NEG_EXP" 1.5 -9e-05 125

REV_TRUNC=$(run_printed_reverse -0.25 1.2345e-05 rev-trunc)
assert_reverse_token "$REV_TRUNC" -0.25 1.2345e-05 125

REV_NEG_TRUNC=$(run_printed_reverse 1.5 -1.5e-05 rev-neg-trunc)
assert_reverse_token "$REV_NEG_TRUNC" 1.5 -1.5e-05 125

# A converged forward barrier of 2 with a negative reverse integer or
# exponent is rejected, the same way a forward barrier of -0.5 is.
# inf and nan are missing, so they do not reject the run.
assert_forward2_rejected() {
    local json=$1
    local reverse=$2
    local body
    body=$(cat "$json")
    if ! grep -q '"endpoint_eV":2,' "$json"; then
        miss "forward 2 missing: ${body}"
    fi
    if ! grep -Eq '"rc":(125|[1-9][0-9]*)' "$json"; then
        miss "nonzero rc missing for reverse ${reverse}: ${body}"
    fi
    if ! grep -Fq "negative_barrier forward_eV=2 reverse_eV=${reverse}\"" "$json"; then
        miss "reverse ${reverse} was not rejected: ${body}"
    fi
    if grep -q '4182.89' "$json"; then
        miss "reverse ${reverse} substituted the saddle energy: ${body}"
    fi
}

FWD2_NEG2=$(run_printed_reverse 2 -2 fwd2-neg2)
assert_forward2_rejected "$FWD2_NEG2" -2

FWD2_NEG1E=$(run_printed_reverse 2 -1e-05 fwd2-neg1e)
assert_forward2_rejected "$FWD2_NEG1E" -1e-05

FWD2_NEG9E=$(run_printed_reverse 2 -9e-05 fwd2-neg9e)
assert_forward2_rejected "$FWD2_NEG9E" -9e-05

assert_forward2_nonfinite() {
    local json=$1
    local spelling=$2
    local body
    body=$(cat "$json")
    if ! grep -q '"endpoint_eV":2,' "$json"; then
        miss "forward 2 missing for reverse ${spelling}: ${body}"
    fi
    if ! grep -q '"rc":0,' "$json"; then
        miss "reverse ${spelling} changed rc: ${body}"
    fi
    if grep -q 'negative_barrier' "$json"; then
        miss "reverse ${spelling} rejected: ${body}"
    fi
    if grep -q '4182.89' "$json"; then
        miss "reverse ${spelling} substituted the saddle energy: ${body}"
    fi
}

assert_printed_kept() {
    local json=$1
    local endpoint=$2
    local rc=$3
    local label=$4
    local body
    body=$(cat "$json")
    if ! grep -q "\"endpoint_eV\":${endpoint}," "$json"; then
        miss "${label}: endpoint ${endpoint} missing: ${body}"
    fi
    if ! grep -q "\"rc\":${rc}," "$json"; then
        miss "${label}: rc ${rc} missing: ${body}"
    fi
    if grep -q '4182.89' "$json"; then
        miss "${label}: substituted the saddle energy: ${body}"
    fi
}

# Forward 9e-05 and -1e-05 stay those tokens. The saddle total must not
# stand in for either of them.
KEEP_TINY=$(run_printed_barrier 9e-05 keep-9e-05)
assert_printed_kept "$KEEP_TINY" 9e-05 0 "forward 9e-05"
KEEP_NEG=$(run_printed_barrier -1e-05 keep-neg1e)
assert_printed_kept "$KEEP_NEG" -1e-05 125 "forward -1e-05"

# Same pair on the two lines: forward kept, reverse not skipped.
BOTH=$(run_printed_reverse 9e-05 -1e-05 both-exponents)
assert_reverse_token "$BOTH" 9e-05 -1e-05 125

FWD2_INF=$(run_printed_reverse 2 inf fwd2-inf)
assert_forward2_nonfinite "$FWD2_INF" inf

FWD2_NEGINF=$(run_printed_reverse 2 -inf fwd2-neginf)
assert_forward2_nonfinite "$FWD2_NEGINF" -inf

FWD2_NAN=$(run_printed_reverse 2 nan fwd2-nan)
assert_forward2_nonfinite "$FWD2_NAN" nan

if [[ "$LITERAL_MISSES" -ne 0 ]]; then
    exit 1
fi
