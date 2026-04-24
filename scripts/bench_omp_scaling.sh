#!/usr/bin/env bash
# Single-rank OpenMP thread-scaling bench for the eigen backend.
#
# OpenMP and the ScaLAPACK backend are mutually exclusive at the project level
# (see the build-time error in meson.build); this script targets the
# `linalg_backend=eigen` build so the OpenMP wins from
# - SexpatCF gradient kernel inner loop,
# - ARDGridSearch hyperparameter grid evaluation,
# - BayesianModelAveraging fit
# can be measured against a single-rank baseline without MPI oversubscription.
#
# Compares HEAD (with -Duse_openmp=true) against a base ref (default `main`,
# also with -Duse_openmp=true) at thread counts 1/2/4/8 by default.
#
# Tunables (env):
#   GPR_OMP_BENCH_THREADS  - thread counts to sweep (default "1 2 4 8")
#   GPR_OMP_BENCH_BASE     - base ref to compare against (default "main")
#   GPR_OMP_BENCH_NOBS     - synthetic n_obs (default 200)
#   GPR_OMP_BENCH_LOCK     - flock path (default ~/.cache/gpr_optim-omp-bench.lock)

set -euo pipefail

THREADS="${GPR_OMP_BENCH_THREADS:-1 2 4 8}"
BASE_REF="${GPR_OMP_BENCH_BASE:-main}"
NOBS="${GPR_OMP_BENCH_NOBS:-200}"
LOCK_PATH="${GPR_OMP_BENCH_LOCK:-${HOME}/.cache/gpr_optim-omp-bench.lock}"

# Pin BLAS to single thread so OpenMP threads don't compete with internal
# BLAS threading (this is the same convention bench-mpi-scaling-self uses).
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export BLIS_NUM_THREADS="${BLIS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"

if git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
else
    ROOT="$(pwd)"
fi
HEAD_BUILD="${ROOT}/.bench-omp-head"
BASE_WORKTREE="${ROOT}/.bench-omp-${BASE_REF}"
BASE_BUILD="${BASE_WORKTREE}/build-omp"

mkdir -p "$(dirname "${LOCK_PATH}")"
exec 9>"${LOCK_PATH}"
flock 9

cleanup() {
    if [[ "${GPR_OMP_BENCH_KEEP_WORKTREE:-0}" == "1" ]]; then
        return
    fi
    if [[ -d "${BASE_WORKTREE}" ]]; then
        git worktree remove --force "${BASE_WORKTREE}" >/dev/null 2>&1 || true
        rm -rf "${BASE_WORKTREE}"
    fi
}
trap cleanup EXIT

rm -rf "${HEAD_BUILD}"

echo "=== OpenMP thread-scaling comparison ==="
echo "  base    : ${BASE_REF}"
echo "  head    : $(git rev-parse --short=8 HEAD 2>/dev/null || echo workspace)"
echo "  threads : ${THREADS}"
echo "  nobs    : ${NOBS}"
echo "  backend : eigen (OpenMP, no MPI)"

if [[ -d "${BASE_WORKTREE}" ]]; then
    git worktree remove --force "${BASE_WORKTREE}" >/dev/null 2>&1 || true
    rm -rf "${BASE_WORKTREE}"
fi
git worktree add --detach "${BASE_WORKTREE}" "${BASE_REF}" >/dev/null

configure_build() {
    local repo_dir="$1"
    local build_dir="$2"
    if ! meson setup "${build_dir}" \
        -Dlinalg_backend=eigen \
        -Duse_openmp=true \
        -Dwith_tests=true \
        -Duse_hdf5=false \
        -Duse_capnp=false \
        -Duse_readcon=false \
        -Dwith_python=false \
        -Ddo_install=false \
        --buildtype=release \
        --wipe \
        "${repo_dir}" >/dev/null; then
        echo "Meson setup failed for ${repo_dir}" >&2
        return 1
    fi
    if ! ninja -C "${build_dir}" benchmarks/bench_scg_curvature >/tmp/gpr-omp-build.log 2>&1; then
        echo "Build failed for ${repo_dir}" >&2
        cat /tmp/gpr-omp-build.log >&2
        return 1
    fi
}

echo ">>> Building ${BASE_REF} and head (eigen + OpenMP)"
configure_build "${ROOT}" "${HEAD_BUILD}"
configure_build "${BASE_WORKTREE}" "${BASE_BUILD}"

# Use bench_scg_curvature (Google Benchmark) - works on the eigen backend
# and exercises the SexpatCF gradient kernel + SCG optimization that the
# cherry-picked OpenMP pragmas live in.
run_one() {
    local build_dir="$1"
    local nthreads="$2"
    OMP_NUM_THREADS="${nthreads}" \
        "${build_dir}/benchmarks/bench_scg_curvature" \
        --benchmark_filter='BM_SCGOptimization|BM_EnergyAndGradient|BM_DirectionalCurvature' \
        --benchmark_min_time=0.5s \
        --benchmark_format=csv \
        2>/dev/null \
        | grep -aE 'BM_(SCGOptimization|EnergyAndGradient|DirectionalCurvature)' \
        | head -10
}

printf '%-7s %-30s %-15s %-15s %-10s\n' \
    Threads Benchmark "Base (us)" "Head (us)" "Ratio"

extract_us() {
    # CSV: name, iterations, real_time, cpu_time, time_unit, ...
    # third column is real_time, fifth is time_unit
    awk -F, -v name="$1" '$1 ~ name { print $3 ":" $5 }' <<<"$2" | head -1
}

normalize_us() {
    # Convert "<value>:<unit>" to microseconds
    local raw="$1"
    local val="${raw%:*}"
    local unit="${raw#*:}"
    case "${unit}" in
        ns) awk "BEGIN{printf \"%.3f\", ${val}/1000.0}" ;;
        us) printf '%s' "${val}" ;;
        ms) awk "BEGIN{printf \"%.3f\", ${val}*1000.0}" ;;
        s)  awk "BEGIN{printf \"%.3f\", ${val}*1000000.0}" ;;
        *)  printf '%s' "${val}" ;;
    esac
}

print_row() {
    local nt="$1" name="$2" base_lines="$3" head_lines="$4"
    local base_us head_us
    base_us=$(normalize_us "$(extract_us "${name}" "${base_lines}")")
    head_us=$(normalize_us "$(extract_us "${name}" "${head_lines}")")
    if [[ -z "${base_us}" || -z "${head_us}" ]]; then
        return
    fi
    local ratio
    ratio=$(awk "BEGIN{printf \"%.3f\", ${head_us}/${base_us}}")
    printf '%-7s %-30s %-15s %-15s %-10s\n' \
        "${nt}" "${name}" "${base_us}" "${head_us}" "${ratio}"
}

for nt in ${THREADS}; do
    echo ">>> threads=${nt} on ${BASE_REF}" >&2
    base_lines=$(run_one "${BASE_BUILD}" "${nt}")
    echo ">>> threads=${nt} on head" >&2
    head_lines=$(run_one "${HEAD_BUILD}" "${nt}")

    print_row "${nt}" "BM_EnergyAndGradient" "${base_lines}" "${head_lines}"
    print_row "${nt}" "BM_DirectionalCurvature" "${base_lines}" "${head_lines}"
    print_row "${nt}" "BM_SCGOptimization" "${base_lines}" "${head_lines}"
done
