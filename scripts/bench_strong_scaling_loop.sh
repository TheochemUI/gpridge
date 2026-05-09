#!/usr/bin/env bash
# Continuous strong-scaling bench loop for the d016 PET-MAD saddle search.
# Runs np=1, 4, 8 every cycle, appending one row per (cycle, rank count)
# to ${GPR_SCALING_HIST:-/tmp/scaling_history.tsv} so the strong-scaling
# wall time can be tracked across commits and cosmolab load conditions.
#
# Cycle does git fetch + reset + incremental rebuild + bench. Roughly
# 7 minutes per cycle on rg.cosmolab depending on how much the rebuild
# has to do.
#
# Usage (run on rg.cosmolab from anywhere):
#   setsid bash scripts/bench_strong_scaling_loop.sh </dev/null \
#     >${GPR_SCALING_LOG:-/tmp/scaling_loop.log} 2>&1 & disown
#
# The header row is written once at TSV creation; subsequent runs append.
set -e

cd "${GPR_OPTIM_ROOT:-/home/goswami/gpr_optim}"

HIST="${GPR_SCALING_HIST:-/tmp/scaling_history.tsv}"
BUILD_DIR="${GPR_SCALAPACK_REAL_BUILD_DIR:-build-scalapack-real}"
PIXI="${PIXI_BIN:-/home/goswami/.pixi/bin/pixi}"

[[ -f "$HIST" ]] || \
    printf 'ts\tcommit\tranks\telapsed_s\twall_s\touter_iters\n' > "$HIST"

while :; do
    git fetch origin feat/gprn-neb-driver -q
    git reset --hard origin/feat/gprn-neb-driver -q 2>&1 | tail -1

    SP="$PWD/.pixi/envs/scalapack/lib/python3.12/site-packages"
    LIBRARY_PATH="$SP/vesin/lib:${LIBRARY_PATH:-}" \
        "$PIXI" run -e scalapack meson compile -C "$BUILD_DIR" -j 24 gprd \
        2>&1 | tail -3

    COMMIT=$(git rev-parse --short HEAD)
    TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)

    for r in 1 4 8 ; do
        OUT=/tmp/loop_np${r}
        rm -rf "$OUT" && mkdir -p "$OUT"
        GPR_SCALAPACK_PETMAD_RANKS="$r" \
        GPR_SCALAPACK_CUH2_RANKS="" \
        GPR_SCALAPACK_SYNTH_NOBS_LIST="" \
        GPR_SCALAPACK_REAL_OUT_DIR="$OUT" \
        "$PIXI" run -e scalapack \
            bash scripts/bench_scalapack_real_scaling.sh \
            > /tmp/loop_${r}.log 2>&1 || true

        ELAPSED=$(grep '^Elapsed time:' "$OUT/petmad.log" 2>/dev/null \
                  | tail -1 | awk '{print $3}' | tr -d s)
        WALL=$(grep '^WALL ' "$OUT/petmad.log" 2>/dev/null \
               | tail -1 | awk '{print $2}')
        ITERS=$(grep 'Final convergence' "$OUT/petmad.log" 2>/dev/null \
                | tail -1 | sed -E 's/.*after ([0-9]+) relaxation.*/\1/')

        printf '%s\t%s\t%d\t%s\t%s\t%s\n' \
            "$TS" "$COMMIT" "$r" \
            "${ELAPSED:-FAIL}" "${WALL:-FAIL}" "${ITERS:-FAIL}" >> "$HIST"
    done

    sleep 5
done
