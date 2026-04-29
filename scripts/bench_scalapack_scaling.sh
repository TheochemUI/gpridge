#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-compare}"
BASE_REF="${2:-main}"
RANKS="${GPR_SCALAPACK_BENCH_RANKS:-2 4 8 16}"
NOBS="${GPR_SCALAPACK_SCALING_NOBS:-40}"
OPT_REPEATS="${GPR_SCALAPACK_SCALING_OPT_REPEATS:-3}"
PRED_REPEATS="${GPR_SCALAPACK_SCALING_PRED_REPEATS:-20}"
HYPERPARAMETER_MODE="${GPR_HYPERPARAMETER_MODE:-scg}"
UNCERTAINTY_MODE="${GPR_UNCERTAINTY_MODE:-map}"
APPROX_MODE="${GPR_APPROX_MODE:-none}"
NYSTROM_RANK="${GPR_NYSTROM_RANK:-0}"
MPI_PRELOAD="${GPR_MPI_LD_PRELOAD:-}"
MPI_PROFILE_OPTS="${GPR_MPIP:-}"
LOCK_PATH="${GPR_SCALAPACK_BENCH_LOCK:-${HOME}/.cache/gpr_optim-scalapack-bench.lock}"

case "${APPROX_MODE}" in
    none|nystrom) ;;
    *)
        echo "Unsupported GPR_APPROX_MODE='${APPROX_MODE}'. Supported values: none, nystrom." >&2
        exit 2
        ;;
esac

export OMP_NUM_THREADS="${GPR_SCALAPACK_OMP_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export BLIS_NUM_THREADS="${BLIS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export GPR_HYPERPARAMETER_MODE="${HYPERPARAMETER_MODE}"
export GPR_UNCERTAINTY_MODE="${UNCERTAINTY_MODE}"
export GPR_APPROX_MODE="${APPROX_MODE}"
export GPR_NYSTROM_RANK="${NYSTROM_RANK}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if git -C "${SCRIPT_DIR}/.." rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git -C "${SCRIPT_DIR}/.." rev-parse --show-toplevel)"
    HEAD_SHA="$(git -C "${ROOT}" rev-parse --short=8 HEAD)"
    HEAD_BRANCH="$(git -C "${ROOT}" branch --show-current)"
elif git rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git rev-parse --show-toplevel)"
    HEAD_SHA="$(git -C "${ROOT}" rev-parse --short=8 HEAD)"
    HEAD_BRANCH="$(git -C "${ROOT}" branch --show-current)"
else
    ROOT="$(pwd)"
    HEAD_SHA="nogit"
    HEAD_BRANCH="${GPR_BENCH_HEAD_LABEL:-workspace}"
fi
HEAD_BUILD="${ROOT}/.bench-scalapack-head"
BASE_WORKTREE="${ROOT}/.bench-scalapack-${BASE_REF}"
BASE_BUILD="${BASE_WORKTREE}/build-scalapack"

mkdir -p "$(dirname "${LOCK_PATH}")"
exec 9>"${LOCK_PATH}"
flock 9

cleanup() {
    if [[ "${GPR_SCALAPACK_BENCH_KEEP_WORKTREE:-0}" == "1" ]]; then
        return
    fi
    if [[ -d "${BASE_WORKTREE}" ]]; then
        git worktree remove --force "${BASE_WORKTREE}" >/dev/null 2>&1 || true
        rm -rf "${BASE_WORKTREE}"
    fi
}
trap cleanup EXIT

rm -rf "${HEAD_BUILD}"

if [[ "${MODE}" == "--self" ]]; then
    echo "=== MPI scaling sweep ==="
    echo "  head : ${HEAD_BRANCH} (${HEAD_SHA})"
    echo "  nobs : ${NOBS}"
    echo "  ranks: 1 ${RANKS}"
    echo "  hopt : ${HYPERPARAMETER_MODE}"
    echo "  uq   : ${UNCERTAINTY_MODE}"
    echo "  approx: ${APPROX_MODE}"
    echo "  nystrom-rank: ${NYSTROM_RANK}"
else
    BASE_SHA="$(git -C "${ROOT}" rev-parse --short=8 "${BASE_REF}")"
    echo "=== MPI scaling comparison ==="
    echo "  base : ${BASE_REF} (${BASE_SHA})"
    echo "  head : ${HEAD_BRANCH} (${HEAD_SHA})"
    echo "  nobs : ${NOBS}"
    echo "  ranks: ${RANKS}"
    echo "  hopt : ${HYPERPARAMETER_MODE}"
    echo "  uq   : ${UNCERTAINTY_MODE}"
    echo "  approx: ${APPROX_MODE}"
    echo "  nystrom-rank: ${NYSTROM_RANK}"
    rm -rf "${BASE_WORKTREE}"
    git -C "${ROOT}" worktree add --detach "${BASE_WORKTREE}" "${BASE_REF}" >/dev/null
fi

configure_build() {
    local repo_dir="$1"
    local build_dir="$2"
    if ! meson setup "${build_dir}" \
        -Dlinalg_backend=scalapack \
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
    if ! ninja -C "${build_dir}" >/tmp/gpr-scalapack-build.log 2>&1; then
        echo "Build failed for ${repo_dir}" >&2
        cat /tmp/gpr-scalapack-build.log >&2
        return 1
    fi
}

if [[ "${MODE}" == "--self" ]]; then
    echo ">>> Building head"
    configure_build "${ROOT}" "${HEAD_BUILD}"
else
    echo ">>> Building ${BASE_REF} and head"
    configure_build "${ROOT}" "${HEAD_BUILD}"
    configure_build "${BASE_WORKTREE}" "${BASE_BUILD}"
fi

run_case() {
    local build_dir="$1"
    local rank="$2"
    local mpirun_args=()
    if [[ -n "${MPI_PRELOAD}" ]]; then
        mpirun_args+=(-x "LD_PRELOAD=${MPI_PRELOAD}")
    fi
    if [[ -n "${MPI_PROFILE_OPTS}" ]]; then
        mpirun_args+=(-x "MPIP=${MPI_PROFILE_OPTS}")
    fi
    mpirun_args+=(-x PATH)
    if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
        mpirun_args+=(-x LD_LIBRARY_PATH)
    fi
    mpirun_args+=(-x OMP_NUM_THREADS -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x BLIS_NUM_THREADS -x VECLIB_MAXIMUM_THREADS -x NUMEXPR_NUM_THREADS -x GPR_HYPERPARAMETER_MODE -x GPR_UNCERTAINTY_MODE -x GPR_APPROX_MODE -x GPR_NYSTROM_RANK)
    GPR_SCALAPACK_SCALING_NOBS="${NOBS}" \
    GPR_SCALAPACK_SCALING_OPT_REPEATS="${OPT_REPEATS}" \
    GPR_SCALAPACK_SCALING_PRED_REPEATS="${PRED_REPEATS}" \
    mpirun "${mpirun_args[@]}" -np "${rank}" --oversubscribe \
        "${build_dir}/tests/test_scalapack_scaling" \
        --gtest_filter="ScalapackScalingTest.TrainingStepTimingScales:ScalapackScalingTest.PredictionTimingScales:ScalapackScalingTest.VarianceTimingScales"
}

extract_metric() {
    local output="$1"
    local metric="$2"
    printf '%s\n' "${output}" | sed -n "s/.*${metric}=\([0-9.][0-9.]*\)ms.*/\1/p" | tail -1
}

if [[ "${MODE}" == "--self" ]]; then
    printf "\n%-6s %-14s %-14s %-14s\n" \
        "Ranks" "Train (ms)" "Pred (ms)" "Var (ms)"
    for rank in 1 ${RANKS}; do
        echo ">>> Running np=${rank} on head" >&2
        head_out="$(run_case "${HEAD_BUILD}" "${rank}")"
        head_opt="$(extract_metric "${head_out}" "trainstep")"
        head_pred="$(extract_metric "${head_out}" "predict")"
        head_var="$(extract_metric "${head_out}" "variance")"
        printf "%-6s %-14s %-14s %-14s\n" \
            "${rank}" "${head_opt}" "${head_pred}" "${head_var}"
    done
else
    printf "\n%-6s %-14s %-14s %-10s %-14s %-14s %-10s %-14s %-14s %-10s\n" \
        "Ranks" "Base train (ms)" "Head train (ms)" "Ratio" \
        "Base pred (ms)" "Head pred (ms)" "Ratio" \
        "Base var (ms)" "Head var (ms)" "Ratio"

    for rank in ${RANKS}; do
        echo ">>> Running np=${rank} on ${BASE_REF}" >&2
        base_out="$(run_case "${BASE_BUILD}" "${rank}")"
        echo ">>> Running np=${rank} on head" >&2
        head_out="$(run_case "${HEAD_BUILD}" "${rank}")"

        base_opt="$(extract_metric "${base_out}" "trainstep")"
        head_opt="$(extract_metric "${head_out}" "trainstep")"
        base_pred="$(extract_metric "${base_out}" "predict")"
        head_pred="$(extract_metric "${head_out}" "predict")"
        base_var="$(extract_metric "${base_out}" "variance")"
        head_var="$(extract_metric "${head_out}" "variance")"

        opt_ratio="$(python - <<PY
base=${base_opt}
head=${head_opt}
print(f"{head/base:.3f}")
PY
)"
        pred_ratio="$(python - <<PY
base=${base_pred}
head=${head_pred}
print(f"{head/base:.3f}")
PY
)"
        var_ratio="$(python - <<PY
base=${base_var}
head=${head_var}
print(f"{head/base:.3f}")
PY
)"

        printf "%-6s %-14s %-14s %-10s %-14s %-14s %-10s %-14s %-14s %-10s\n" \
            "${rank}" "${base_opt}" "${head_opt}" "${opt_ratio}" \
            "${base_pred}" "${head_pred}" "${pred_ratio}" \
            "${base_var}" "${head_var}" "${var_ratio}"
    done
fi
