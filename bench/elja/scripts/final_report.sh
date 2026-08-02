#!/usr/bin/env bash
# One-shot final report: merge the fleet with its re-runs, compare against
# the published reference, and emit the paper table.
#
# Usage: final_report.sh <fleet_dir> [rerun_dir ...]
# Runs anywhere the result files are visible; expects the repo layout for
# the baseline CSV and the sibling scripts.
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
repo=$(cd "$here/../../.." && pwd)
merged=$(mktemp)
files=()
for d in "$@"; do
    for f in "$d"/results_shard*.txt; do
        [ -f "$f" ] && files+=("$f")
    done
done
if [ "${#files[@]}" -eq 0 ]; then
    echo "no result files under: $*" >&2
    exit 2
fi
python3 "$here/merge_fleet_results.py" "${files[@]}" > "$merged"
echo "=== vs published reference ==="
python3 "$here/vs_reference.py" "$merged" \
    "$repo/bench/elja/baselines/otgp_cpc.csv"
echo
echo "=== paper table (tab:nwchem-dimer) ==="
python3 "$here/nwchem_dimer_table.py" "$merged"
rm -f "$merged"
