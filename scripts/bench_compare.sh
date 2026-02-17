#!/usr/bin/env bash
# Compare ASV benchmarks between main and the current branch.
# Mirrors the CI workflow in .github/workflows/ci_benchmark.yml.
#
# Usage:
#   pixi run -e python bench          # from pixi task
#   ./scripts/bench_compare.sh         # directly (inside pixi -e python shell)
#   ./scripts/bench_compare.sh other   # compare against a different base branch
set -euo pipefail

BASE_BRANCH="${1:-main}"
REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

# ── Preflight ───────────────────────────────────────────────────────
if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "ERROR: working tree is dirty — commit or stash first." >&2
    exit 1
fi

PYTHON="$(which python)"
PR_SHA="$(git rev-parse HEAD)"
PR_REF="$(git rev-parse --abbrev-ref HEAD)"
BASE_SHA="$(git rev-parse "$BASE_BRANCH")"

echo "=== Benchmark comparison ==="
echo "  base : $BASE_BRANCH ($BASE_SHA)"
echo "  head : $PR_REF ($PR_SHA)"
echo "  python: $PYTHON"
echo ""

pip install -q pypotlib asv asv-spyglass 2>/dev/null
asv machine --yes 2>/dev/null

# Save the PR's benchmark suite so both runs use the same benchmarks.
STASH="$(mktemp -d)"
trap 'rm -rf "$STASH"; git checkout -f "$PR_REF" --quiet 2>/dev/null' EXIT
cp -r benchmarks "$STASH/benchmarks"
cp asv.conf.json "$STASH/asv.conf.json"

restore_bench() {
    rm -rf benchmarks asv.conf.json
    cp -r "$STASH/benchmarks" benchmarks
    cp "$STASH/asv.conf.json" asv.conf.json
}

# Clean meson-python build cache between checkouts to avoid stale state.
clean_build() {
    rm -rf build/cp*
}

# ── Benchmark base branch ──────────────────────────────────────────
echo ">>> Building and benchmarking $BASE_BRANCH ..."
git checkout -f "$BASE_SHA" --quiet
clean_build
pixi run -e python build 2>&1 | tail -1

restore_bench
asv run -E "existing:$PYTHON" \
    --set-commit-hash "$BASE_SHA" \
    --record-samples --quick 2>&1 | grep -E '^\[|··'

# ── Benchmark current branch ──────────────────────────────────────
echo ""
echo ">>> Building and benchmarking $PR_REF ..."
git checkout -f "$PR_SHA" --quiet
clean_build
pixi run -e python build 2>&1 | tail -1

restore_bench
asv run -E "existing:$PYTHON" \
    --set-commit-hash "$PR_SHA" \
    --record-samples --quick 2>&1 | grep -E '^\[|··'

# ── Compare ────────────────────────────────────────────────────────
echo ""
echo ">>> Comparing results ..."
MACHINE="$(ls .asv/results/ | grep -v benchmarks.json | head -1)"
BEFORE="$(ls ".asv/results/$MACHINE/${BASE_SHA:0:8}"* 2>/dev/null | head -1)"
AFTER="$(ls ".asv/results/$MACHINE/${PR_SHA:0:8}"* 2>/dev/null | head -1)"

if [[ -z "$BEFORE" || -z "$AFTER" ]]; then
    echo "Comparison skipped: missing result files"
    echo "  before: ${BEFORE:-<empty>}"
    echo "  after:  ${AFTER:-<empty>}"
    exit 1
fi

echo ""
asv-spyglass compare "$BEFORE" "$AFTER" .asv/results/benchmarks.json 2>&1 || true
echo ""
echo "Done. Results in .asv/results/"
