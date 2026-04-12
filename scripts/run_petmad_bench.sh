#!/bin/bash
# Run PET-MAD benchmark with specified curvature mode and MPI rank count.
# Usage: run_petmad_bench.sh <exact|finite_difference> [nprocs]
set -euo pipefail

MODE="${1:-exact}"
NPROCS="${2:-1}"
BACKEND="${BACKEND:-scalapack}"
BUILD_DIR="petbuild-${BACKEND}"

SP=$(python3 -c 'import site; print(site.getsitepackages()[0])')
TV=$(python3 -c 'import torch; v=torch.__version__.split(".")[:2]; print(f"{v[0]}.{v[1]}")')

export LD_LIBRARY_PATH="$SP/vesin/lib:$SP/torch/lib:$SP/metatensor/lib:$SP/metatensor/torch/torch-$TV/lib:$SP/metatomic/torch/torch-$TV/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1

BINARY="./${BUILD_DIR}/gprd"
ARGS=(
    --pos bench_data/petmad/pos.con
    --potential metatomic
    --model bench_data/petmad/pet-mad.pt
    --curvature-mode "$MODE"
)

echo "=== PET-MAD benchmark: curvature_mode=$MODE, nprocs=$NPROCS, backend=$BACKEND ==="
echo "Start: $(date -Iseconds)"

if [ "$NPROCS" -gt 1 ]; then
    time mpirun -n "$NPROCS" "$BINARY" "${ARGS[@]}"
else
    time "$BINARY" "${ARGS[@]}"
fi

echo "End: $(date -Iseconds)"
