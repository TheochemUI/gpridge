#!/usr/bin/env bash
# Run the same PET-MAD fixture and command path used by the ASV benchmark.
# Usage: run_petmad_bench.sh [exact|finite_difference] [nprocs] [backend] [uncertainty]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -gt 4 ]]; then
    echo "Usage: run_petmad_bench.sh [exact|finite_difference] [nprocs] [backend] [uncertainty]" >&2
    exit 2
fi
exec python "${ROOT}/benchmarks/bench_petmad.py" \
    --curvature-mode "${1:-exact}" --nprocs "${2:-1}" \
    --backend "${3:-scalapack}" --uncertainty-mode "${4:-map}"
