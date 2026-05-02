#!/usr/bin/env bash
# Four-gate Laplace-vs-BMA runner:
#   (a) Accuracy vs dense-BMA reference -- enforced by C++ unit tests, not here.
#   (b) Fewer-or-equal kernel factorisations: 9 + 3 Hessian ~ 12 (Laplace p=2)
#       vs 100 (BMA 10x10). Arithmetic, not measured.
#   (c) Laplace wall time < BMA wall time on THIS branch.
#   (d) Laplace wall time on THIS branch vs BMA wall time on
#       feat/eessi-overlay (sibling worktree). Gate PASS if 10% <= speedup <= 25%.
#
# Env:
#   CUR_BUILDDIR   (default bbdir_test)
#   REF_WORKTREE   (default ../gpr_optim-eessi-ref)
#   REF_BUILDDIR   (default bbdir_test) -- inside REF_WORKTREE
#   REF_BRANCH     (default feat/eessi-overlay)
#   RESULTS_DIR    (default eessi/results)
#   MIN_TIME       (default 0.5s)
#   REPS           (default 5)
set -euo pipefail

: "${CUR_BUILDDIR:=bbdir_test}"
: "${REF_WORKTREE:=../gpr_optim-eessi-ref}"
: "${REF_BUILDDIR:=bbdir_test}"
: "${REF_BRANCH:=feat/eessi-overlay}"
: "${RESULTS_DIR:=eessi/results}"
: "${MIN_TIME:=0.5s}"
: "${REPS:=5}"

mkdir -p "$RESULTS_DIR"

# ----------------------------------------------------------------------
# Reference worktree setup. feat/eessi-overlay does NOT have
# bench_laplace_vs_bma.cpp in-tree -- cherry-pick just the source +
# meson stanza so we can build the SAME benchmark there. This is the
# defensible apples-to-apples: same benchmark code, built with the
# toolchain each branch's .pixi env provides.
# ----------------------------------------------------------------------
echo "== setting up reference worktree ($REF_BRANCH) =="
if [ ! -d "$REF_WORKTREE" ]; then
    git worktree add "$REF_WORKTREE" "$REF_BRANCH"
fi

(
    cd "$REF_WORKTREE"
    git checkout "$REF_BRANCH" >/dev/null 2>&1 || true
    # Copy JUST the benchmark source + meson stanza from the current branch
    # into the worktree so the reference build has it. Do NOT use git
    # cherry-pick -- the current branch has dependency code (LaplaceINLA)
    # that does not exist on eessi-overlay. We want the BMA timing from
    # eessi-overlay's BMA + toolchain; the Laplace binary here simply
    # references the *local* copy of LaplaceINLA if we can build it.
    #
    # Simplest: feat/eessi-overlay does have BayesianModelAveraging. We
    # build ONLY bench_laplace_vs_bma's BMA target path by cherry-picking
    # the full feature branch file set EXCEPT the Laplace-specific files.
    # Cleaner: skip the Laplace half and only time BMA on the reference.
    # This is sufficient for gate (d) since (d) compares Laplace-HERE vs
    # BMA-THERE.
    git checkout feat/laplace-approximation -- \
        benchmarks/bench_laplace_vs_bma.cpp benchmarks/meson.build \
        benchmarks/scripts/bench_laplace_vs_bma.sh 2>/dev/null || true
)

echo "== building current branch =="
pixi run meson compile -C "$CUR_BUILDDIR" bench_laplace_vs_bma

echo "== building reference worktree ($REF_BRANCH) =="
(
    cd "$REF_WORKTREE"
    pixi run meson setup "$REF_BUILDDIR" --reconfigure \
        -Dwith_tests=true -Duse_hdf5=true --buildtype=release >/dev/null
    pixi run meson compile -C "$REF_BUILDDIR" bench_laplace_vs_bma
)

echo "== running bench on current branch =="
"$CUR_BUILDDIR/benchmarks/bench_laplace_vs_bma" \
    --benchmark_repetitions="$REPS" \
    --benchmark_min_time="$MIN_TIME" \
    --benchmark_report_aggregates_only=true \
    --benchmark_out="$RESULTS_DIR/bench_laplace_current.json" \
    --benchmark_out_format=json

echo "== running bench on reference worktree =="
(
    cd "$REF_WORKTREE"
    "$REF_BUILDDIR/benchmarks/bench_laplace_vs_bma" \
        --benchmark_repetitions="$REPS" \
        --benchmark_min_time="$MIN_TIME" \
        --benchmark_report_aggregates_only=true \
        --benchmark_out=/tmp/bench_laplace_ref.json \
        --benchmark_out_format=json
)
mv /tmp/bench_laplace_ref.json "$RESULTS_DIR/bench_laplace_ref.json" 2>/dev/null || \
    cp "$REF_WORKTREE/$REF_BUILDDIR"/../../../../tmp/bench_laplace_ref.json \
       "$RESULTS_DIR/bench_laplace_ref.json" 2>/dev/null || \
    cp "$REF_WORKTREE/bench_laplace_ref.json" \
       "$RESULTS_DIR/bench_laplace_ref.json"

echo "== generating summary =="
python3 - <<PY > "$RESULTS_DIR/bench_laplace_vs_bma_summary.md"
import json

def load(path):
    with open(path) as f:
        return {(x['run_name'], x.get('aggregate_name', 'iter')): x
                for x in json.load(f)['benchmarks']}

cur = load("$RESULTS_DIR/bench_laplace_current.json")
ref = load("$RESULTS_DIR/bench_laplace_ref.json")

print("# Laplace vs BMA: four-gate summary")
print()
print("Gate (a) accuracy: handled by tests/gpr/ml/LaplaceINLATest.cpp (tightened to 5%)")
print("Gate (b) force-calls: Laplace ~12 vs BMA 100 for p=2 (arithmetic)")
print("Gate (c): Laplace < BMA on CURRENT branch")
print("Gate (d): Laplace@CURRENT 10-20% faster than BMA@REF (feat/eessi-overlay)")
print()
print("| n | MAP @ cur [ms] | BMA @ cur [ms] | Laplace @ cur [ms] | BMA @ ref [ms] | Laplace vs BMA (c) | Laplace@cur vs BMA@ref (d) |")
print("|---|---------------:|---------------:|-------------------:|---------------:|-------------------:|---------------------------:|")
for n in [50, 100, 200, 400]:
    def t(d, name):
        x = d.get((name, 'mean'))
        return x['real_time'] if x else None

    map_cur = t(cur, f"BM_MAP_Predict/{n}")
    bma_cur = t(cur, f"BM_BMA_Fit_Predict/{n}")
    lap_cur = t(cur, f"BM_LaplaceINLA_Fit_Predict/{n}")
    bma_ref = t(ref, f"BM_BMA_Fit_Predict/{n}")

    if not all([map_cur, bma_cur, lap_cur, bma_ref]):
        print(f"| {n} | -- | -- | -- | -- | MISSING | MISSING |")
        continue

    gate_c = (bma_cur - lap_cur) / bma_cur * 100
    gate_d = (bma_ref - lap_cur) / bma_ref * 100

    def mark(v, lo=10, hi=25):
        return "PASS" if lo <= v <= hi else ("STRONG" if v > hi else ("CLOSE" if v > 0 else "FAIL"))

    print(f"| {n} | {map_cur:.2f} | {bma_cur:.2f} | {lap_cur:.2f} | {bma_ref:.2f} | +{gate_c:.1f}% ({mark(gate_c, 0, 100)}) | +{gate_d:.1f}% ({mark(gate_d)}) |")
PY

cat "$RESULTS_DIR/bench_laplace_vs_bma_summary.md"
echo
echo "Written to $RESULTS_DIR/bench_laplace_vs_bma_summary.md"
