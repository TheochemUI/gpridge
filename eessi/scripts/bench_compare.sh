#!/usr/bin/env bash
# Side-by-side benchmark comparison: EESSI-tuned vs. conda-forge-generic.
#
# Both build trees must be release + identical flags before running this.
# Expected layout:
#   $EESSI_BUILDDIR/benchmarks/bench_distance  (built under cvmfsexec + eessi/pixi)
#   $PIXI_BUILDDIR/benchmarks/bench_distance   (built under the top-level pixi)
#
# Usage (from the eessi/ subdirectory, inside a cvmfsexec shell):
#   bash scripts/bench_compare.sh
#
# Env overrides:
#   EESSI_BUILDDIR   default: $PIXI_PROJECT_ROOT/build
#   PIXI_BUILDDIR    default: $PIXI_PROJECT_ROOT/../bench-pixi-release
#   RESULTS_DIR      default: $PIXI_PROJECT_ROOT/results
#   MIN_TIME         default: 0.5s (google-benchmark --benchmark_min_time)
#   REPS             default: 5   (--benchmark_repetitions)
#
# Produces:
#   $RESULTS_DIR/bench_distance_eessi.json
#   $RESULTS_DIR/bench_distance_pixi.json
#   $RESULTS_DIR/bench_distance_summary.md  (mean ± σ, delta %, noise flag)
set -euo pipefail

: "${EESSI_BUILDDIR:=${PIXI_PROJECT_ROOT:-.}/build}"
: "${PIXI_BUILDDIR:=${PIXI_PROJECT_ROOT:-.}/../bench-pixi-release}"
: "${RESULTS_DIR:=${PIXI_PROJECT_ROOT:-.}/results}"
: "${MIN_TIME:=0.5s}"
: "${REPS:=5}"

mkdir -p "$RESULTS_DIR"

eessi_bin="$EESSI_BUILDDIR/benchmarks/bench_distance"
pixi_bin="$PIXI_BUILDDIR/benchmarks/bench_distance"
[ -x "$eessi_bin" ] || { echo "missing: $eessi_bin" >&2; exit 1; }
[ -x "$pixi_bin" ]  || { echo "missing: $pixi_bin"  >&2; exit 1; }

echo "=== EESSI: $eessi_bin ==="
"$eessi_bin" \
    --benchmark_min_time="$MIN_TIME" \
    --benchmark_repetitions="$REPS" \
    --benchmark_report_aggregates_only=true \
    --benchmark_out="$RESULTS_DIR/bench_distance_eessi.json" \
    --benchmark_out_format=json

echo
echo "=== pixi default: $pixi_bin ==="
"$pixi_bin" \
    --benchmark_min_time="$MIN_TIME" \
    --benchmark_repetitions="$REPS" \
    --benchmark_report_aggregates_only=true \
    --benchmark_out="$RESULTS_DIR/bench_distance_pixi.json" \
    --benchmark_out_format=json

echo
echo "=== Generating summary ==="
python3 - <<PY > "$RESULTS_DIR/bench_distance_summary.md"
import json

def load(path):
    with open(path) as f:
        b = json.load(f)['benchmarks']
    return ({x['run_name']: x for x in b if x.get('aggregate_name') == 'mean'},
            {x['run_name']: x for x in b if x.get('aggregate_name') == 'stddev'})

em, es = load("$RESULTS_DIR/bench_distance_eessi.json")
pm, ps = load("$RESULTS_DIR/bench_distance_pixi.json")

print("# bench_distance: EESSI vs. default pixi")
print()
print("| benchmark | pixi mean plus-minus sigma [us] | EESSI mean plus-minus sigma [us] | delta | classification |")
print("|-----------|---------------------------------|----------------------------------|-------|----------------|")
for k in em:
    if k not in pm: continue
    ev, pv = em[k]['real_time'], pm[k]['real_time']
    esd, psd = es[k]['real_time'], ps[k]['real_time']
    delta = (pv - ev) / pv * 100
    noise = max(esd / ev, psd / pv) * 100
    if abs(delta) < noise:
        cls = "noise"
    elif delta > 0:
        cls = "EESSI faster"
    else:
        cls = "pixi faster"
    print(f"| {k} | {pv:.0f} +- {psd:.0f} | {ev:.0f} +- {esd:.0f} | {delta:+.1f}% | {cls} |")
PY

cat "$RESULTS_DIR/bench_distance_summary.md"

echo
echo "Results written to:"
echo "  $RESULTS_DIR/bench_distance_eessi.json"
echo "  $RESULTS_DIR/bench_distance_pixi.json"
echo "  $RESULTS_DIR/bench_distance_summary.md"
