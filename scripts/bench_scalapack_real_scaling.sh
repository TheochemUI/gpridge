#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(
    git -C "${SCRIPT_DIR}/.." rev-parse --show-toplevel 2>/dev/null ||
        git rev-parse --show-toplevel 2>/dev/null ||
        pwd
)"
OUT_DIR="${GPR_SCALAPACK_REAL_OUT_DIR:-${ROOT}/bench_data/scalapack_scaling/raw}"
BUILD_DIR="${GPR_SCALAPACK_REAL_BUILD_DIR:-${ROOT}/build-scalapack-real}"
PETMAD_DIR="${GPR_SCALAPACK_PETMAD_DIR:-${ROOT}/bench_data/petmad}"
if [[ -v GPR_SCALAPACK_SYNTH_RANKS ]]; then
    SYNTH_RANKS="${GPR_SCALAPACK_SYNTH_RANKS}"
else
    SYNTH_RANKS="1 2 3"
fi
if [[ -v GPR_SCALAPACK_CUH2_RANKS ]]; then
    CUH2_RANKS="${GPR_SCALAPACK_CUH2_RANKS}"
else
    CUH2_RANKS="1 2 3"
fi
if [[ -v GPR_SCALAPACK_PETMAD_RANKS ]]; then
    PETMAD_RANKS="${GPR_SCALAPACK_PETMAD_RANKS}"
else
    PETMAD_RANKS="8 16"
fi
if [[ -v GPR_SCALAPACK_SYNTH_NOBS_LIST ]]; then
    SYNTH_NOBS_LIST="${GPR_SCALAPACK_SYNTH_NOBS_LIST}"
else
    SYNTH_NOBS_LIST="40 200"
fi
OPT_REPEATS="${GPR_SCALAPACK_SCALING_OPT_REPEATS:-3}"
PRED_REPEATS="${GPR_SCALAPACK_SCALING_PRED_REPEATS:-20}"
HYPERPARAMETER_MODE="${GPR_HYPERPARAMETER_MODE:-inla}"
UNCERTAINTY_MODE="${GPR_UNCERTAINTY_MODE:-map}"
CURVATURE_MODE="${GPR_SCALAPACK_CURVATURE_MODE:-}"
LOCK_PATH="${GPR_SCALAPACK_BENCH_LOCK:-${HOME}/.cache/gpr_optim-scalapack-bench.lock}"

PETMAD_POS="${GPR_SCALAPACK_PETMAD_POS:-${PETMAD_DIR}/d016_pos.con}"
PETMAD_ORIENT="${GPR_SCALAPACK_PETMAD_ORIENT:-${PETMAD_DIR}/d016_direction.dat}"
PETMAD_CONFIG="${GPR_SCALAPACK_PETMAD_CONFIG:-${PETMAD_DIR}/d016_params.bin}"
PETMAD_MODEL="${GPR_SCALAPACK_PETMAD_MODEL:-${PETMAD_DIR}/pet-mad-s-v1.5.0.pt}"

GPRD_EXTRA_ARGS=()
if [[ -n "${GPR_SCALAPACK_GPRD_EXTRA_ARGS:-}" ]]; then
    read -r -a GPRD_EXTRA_ARGS <<< "${GPR_SCALAPACK_GPRD_EXTRA_ARGS}"
fi

export OMP_NUM_THREADS="${GPR_SCALAPACK_OMP_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export BLIS_NUM_THREADS="${BLIS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export GPR_HYPERPARAMETER_MODE="${HYPERPARAMETER_MODE}"
export GPR_UNCERTAINTY_MODE="${UNCERTAINTY_MODE}"

# readcon-core expects cbindgen during configure. On shared hosts it is
# often installed with cargo into ~/.cargo/bin without being on PATH in
# non-interactive pixi sessions.
if ! command -v cbindgen >/dev/null 2>&1 && [[ -x "${HOME}/.cargo/bin/cbindgen" ]]; then
    export PATH="${HOME}/.cargo/bin:${PATH}"
fi

mkdir -p "${OUT_DIR}"
mkdir -p "$(dirname "${LOCK_PATH}")"
exec 9>"${LOCK_PATH}"
flock 9

MPI_ENV_ARGS=(-x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x BLIS_NUM_THREADS -x VECLIB_MAXIMUM_THREADS -x NUMEXPR_NUM_THREADS -x GPR_HYPERPARAMETER_MODE -x GPR_UNCERTAINTY_MODE)
if [[ -n "${GPR_MPI_LD_PRELOAD:-}" ]]; then
    MPI_ENV_ARGS+=(-x "LD_PRELOAD=${GPR_MPI_LD_PRELOAD}")
fi
if [[ -n "${GPR_MPIP:-}" ]]; then
    MPI_ENV_ARGS+=(-x "MPIP=${GPR_MPIP}")
fi

MPI_LAUNCH_ARGS=()
if [[ -n "${GPR_SCALAPACK_MPI_BIND_TO:-}" ]]; then
    MPI_LAUNCH_ARGS+=(--bind-to "${GPR_SCALAPACK_MPI_BIND_TO}")
fi
if [[ -n "${GPR_SCALAPACK_MPI_MAP_BY:-}" ]]; then
    MPI_LAUNCH_ARGS+=(--map-by "${GPR_SCALAPACK_MPI_MAP_BY}")
fi

sha256_file() {
    local path="$1"
    sha256sum "${path}" | awk '{print $1}'
}

write_header() {
    local log_path="$1"
    local label="$2"
    cat > "${log_path}" <<EOF
# benchmark ${label}
# host $(hostname)
# commit $(git -C "${ROOT}" rev-parse HEAD)
# block_size config
# nprow config
# omp_threads ${OMP_NUM_THREADS}
# openblas_threads ${OPENBLAS_NUM_THREADS}
# mkl_threads ${MKL_NUM_THREADS}
# hyperparameter_mode ${HYPERPARAMETER_MODE}
# uncertainty_mode ${UNCERTAINTY_MODE}
# curvature_mode ${CURVATURE_MODE:-default}
# meson_extra_args ${GPR_SCALAPACK_EXTRA_MESON_ARGS:-}
# gprd_extra_args ${GPR_SCALAPACK_GPRD_EXTRA_ARGS:-}
EOF
    if [[ "${label}" == "petmad" ]]; then
        cat >> "${log_path}" <<EOF
# petmad_dir ${PETMAD_DIR}
# petmad_pos ${PETMAD_POS}
# petmad_orient ${PETMAD_ORIENT}
# petmad_config ${PETMAD_CONFIG}
# petmad_model ${PETMAD_MODEL}
# petmad_pos_sha256 $(sha256_file "${PETMAD_POS}")
# petmad_orient_sha256 $(sha256_file "${PETMAD_ORIENT}")
# petmad_config_sha256 $(sha256_file "${PETMAD_CONFIG}")
# petmad_model_sha256 $(sha256_file "${PETMAD_MODEL}")
EOF
    fi
}

write_torch_native_file() {
    local native_file="$1"
    python3 "${ROOT}/scripts/write_torch_native_file.py" "${native_file}" --require-metatomic
}

TORCH_NATIVE_FILE="${ROOT}/.bench-scalapack-real-native.ini"
TORCH_LIBRARY_PATH_ADD=""

prepare_torch_runtime_env() {
    local lib_dir_output=""
    local -a _lib_dirs=()
    lib_dir_output="$(write_torch_native_file "${TORCH_NATIVE_FILE}")"
    if [[ -n "${lib_dir_output}" ]]; then
        mapfile -t _lib_dirs <<< "${lib_dir_output}"
    fi
    if (( ${#_lib_dirs[@]} == 0 )); then
        TORCH_LIBRARY_PATH_ADD=""
        return
    fi

    TORCH_LIBRARY_PATH_ADD="$(IFS=:; printf '%s' "${_lib_dirs[*]}")"
    export LD_LIBRARY_PATH="${TORCH_LIBRARY_PATH_ADD}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    export LIBRARY_PATH="${TORCH_LIBRARY_PATH_ADD}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
}

configure_build() {
    prepare_torch_runtime_env

    if [[ "${GPR_SCALAPACK_SKIP_BUILD:-0}" == "1" ]]; then
        return
    fi

    local meson_args=()
    if [[ -n "${TORCH_LIBRARY_PATH_ADD}" ]]; then
        meson_args+=(--native-file "${TORCH_NATIVE_FILE}")
    fi
    local extra_meson_args=("-Duse_highway=enabled")
    if [[ -n "${GPR_SCALAPACK_EXTRA_MESON_ARGS:-}" ]]; then
        local _user_extra=()
        read -r -a _user_extra <<< "${GPR_SCALAPACK_EXTRA_MESON_ARGS}"
        extra_meson_args+=("${_user_extra[@]}")
    fi
    # Highway needs pkg-config to find libhwy.pc inside the pixi env.
    # The conda env's lib/pkgconfig is not on PKG_CONFIG_PATH by default
    # under `pixi run`, so prepend it before meson setup.
    local _pixi_pkgconfig="${ROOT}/.pixi/envs/scalapack/lib/pkgconfig"
    if [[ -d "${_pixi_pkgconfig}" ]]; then
        export PKG_CONFIG_PATH="${_pixi_pkgconfig}${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
    fi

    # wrap-git dest persists across --wipe. Pin the wrap revision so
    # set_box / step_hess_fg land, and pass enabled so wipe cannot drop dest.
    if [[ -d "${ROOT}/subprojects/rgmin/.git" ]]; then
        local rg_rev rg_url rg_commit
        rg_rev=$(sed -n "s/^revision = //p" "${ROOT}/subprojects/rgmin.wrap")
        rg_url=$(sed -n "s/^url = //p" "${ROOT}/subprojects/rgmin.wrap")
        if [[ -n "$rg_rev" && -n "$rg_url" ]]; then
            if ! rg_commit=$(git -C "${ROOT}/subprojects/rgmin" rev-parse --verify "${rg_rev}^{commit}" 2>/dev/null); then
              git -C "${ROOT}/subprojects/rgmin" fetch -q "$rg_url" "$rg_rev" || exit
              rg_commit=$(git -C "${ROOT}/subprojects/rgmin" rev-parse --verify "FETCH_HEAD^{commit}") || exit
            fi
            git -C "${ROOT}/subprojects/rgmin" checkout -q --detach "$rg_commit" || exit
        fi
    fi

    if [[ -n "${TORCH_LIBRARY_PATH_ADD}" ]]; then
        LIBRARY_PATH="${TORCH_LIBRARY_PATH_ADD}${LIBRARY_PATH:+:${LIBRARY_PATH}}" \
        meson setup "${BUILD_DIR}" \
        "${meson_args[@]}" \
        -Dlinalg_backend=scalapack \
        -Dwith_tests=true \
        -Duse_hdf5=false \
        -Duse_capnp=true \
        -Duse_readcon=true \
        -Duse_rgpot_metatomic=true \
        -Duse_rgmin=enabled \
        -Dwith_python=false \
        -Ddo_install=false \
        --buildtype=release \
        "${extra_meson_args[@]}" \
        --wipe \
        "${ROOT}"
    else
        meson setup "${BUILD_DIR}" \
        -Dlinalg_backend=scalapack \
        -Dwith_tests=true \
        -Duse_hdf5=false \
        -Duse_capnp=true \
        -Duse_readcon=true \
        -Duse_rgpot_metatomic=true \
        -Duse_rgmin=enabled \
        -Dwith_python=false \
        -Ddo_install=false \
        --buildtype=release \
        "${extra_meson_args[@]}" \
        --wipe \
        "${ROOT}"
    fi

    if [[ -n "${TORCH_LIBRARY_PATH_ADD}" ]]; then
        LIBRARY_PATH="${TORCH_LIBRARY_PATH_ADD}${LIBRARY_PATH:+:${LIBRARY_PATH}}" \
        ninja -C "${BUILD_DIR}"
    else
        ninja -C "${BUILD_DIR}"
    fi
}

extract_metric() {
    local output="$1"
    local metric="$2"
    printf '%s\n' "${output}" | sed -n "s/.*${metric}=\([0-9.][0-9.]*\)ms.*/\1/p" | tail -1
}

run_synthetic_case() {
    local nobs="$1"
    local log_path="${OUT_DIR}/synth_n${nobs}.log"
    write_header "${log_path}" "synthetic_n${nobs}"
    printf '# ranks optimize_ms train_ms predict_ms variance_ms\n' >> "${log_path}"

    for rank in ${SYNTH_RANKS}; do
        echo ">>> synthetic n_obs=${nobs} np=${rank}" >&2
        local output
        output="$(
            GPR_SCALAPACK_SCALING_NOBS="${nobs}" \
            GPR_SCALAPACK_SCALING_OPT_REPEATS="${OPT_REPEATS}" \
            GPR_SCALAPACK_SCALING_PRED_REPEATS="${PRED_REPEATS}" \
            mpirun "${MPI_LAUNCH_ARGS[@]}" "${MPI_ENV_ARGS[@]}" -np "${rank}" \
            "${BUILD_DIR}/tests/test_scalapack_scaling" \
            --gtest_filter="ScalapackScalingTest.OptimizeTimingScales:ScalapackScalingTest.TrainingStepTimingScales:ScalapackScalingTest.PredictionTimingScales:ScalapackScalingTest.VarianceTimingScales" \
            2>&1
        )"
        while IFS= read -r line; do
            printf '# %s\n' "${line}" >> "${log_path}"
        done <<< "${output}"
        printf '%s %s %s %s %s\n' \
            "${rank}" \
            "$(extract_metric "${output}" "optimize")" \
            "$(extract_metric "${output}" "trainstep")" \
            "$(extract_metric "${output}" "predict")" \
            "$(extract_metric "${output}" "variance")" \
            >> "${log_path}"
    done
}

run_real_case() {
    local log_path="$1"
    local rank="$2"
    shift 2
    local curvature_args=()
    if [[ -n "${CURVATURE_MODE}" ]]; then
        curvature_args=(--curvature-mode "${CURVATURE_MODE}")
    fi

    printf 'np=%s\n' "${rank}" >> "${log_path}"
    /usr/bin/time -f 'WALL %e' \
        mpirun "${MPI_LAUNCH_ARGS[@]}" "${MPI_ENV_ARGS[@]}" -np "${rank}" \
        "$@" "${curvature_args[@]}" "${GPRD_EXTRA_ARGS[@]}" \
        >> "${log_path}" 2>&1
}

run_cuh2_cases() {
    local log_path="${OUT_DIR}/cuh2.log"
    write_header "${log_path}" "cuh2"
    for rank in ${CUH2_RANKS}; do
        echo ">>> cuh2 np=${rank}" >&2
        run_real_case "${log_path}" "${rank}" \
            "${BUILD_DIR}/gprd" \
            --potential cuh2 \
            --uncertainty-mode "${UNCERTAINTY_MODE}" \
            --hyperparameter-mode "${HYPERPARAMETER_MODE}"
    done
}

require_petmad_input() {
    local name="$1"
    local value="$2"
    if [[ -z "${value}" ]]; then
        echo "Missing PET-MAD input: ${name}" >&2
        exit 1
    fi
}

run_petmad_cases() {
    local log_path="${OUT_DIR}/petmad.log"
    if [[ -z "${PETMAD_RANKS// }" ]]; then
        return
    fi

    require_petmad_input "GPR_SCALAPACK_PETMAD_POS" "${PETMAD_POS}"
    require_petmad_input "GPR_SCALAPACK_PETMAD_ORIENT" "${PETMAD_ORIENT}"
    require_petmad_input "GPR_SCALAPACK_PETMAD_CONFIG" "${PETMAD_CONFIG}"
    require_petmad_input "GPR_SCALAPACK_PETMAD_MODEL" "${PETMAD_MODEL}"

    write_header "${log_path}" "petmad"
    for rank in ${PETMAD_RANKS}; do
        echo ">>> petmad np=${rank}" >&2
        run_real_case "${log_path}" "${rank}" \
            "${BUILD_DIR}/gprd" \
            --pos "${PETMAD_POS}" \
            --orient "${PETMAD_ORIENT}" \
            --config "${PETMAD_CONFIG}" \
            --potential metatomic \
            --model "${PETMAD_MODEL}" \
            --uncertainty-mode "${UNCERTAINTY_MODE}" \
            --hyperparameter-mode "${HYPERPARAMETER_MODE}"
    done
}

configure_build

if [[ ! -x "${BUILD_DIR}/tests/test_scalapack_scaling" ]]; then
    echo "Missing synthetic benchmark executable: ${BUILD_DIR}/tests/test_scalapack_scaling" >&2
    exit 1
fi
if [[ ! -x "${BUILD_DIR}/gprd" ]]; then
    echo "Missing gprd executable: ${BUILD_DIR}/gprd" >&2
    exit 1
fi

for nobs in ${SYNTH_NOBS_LIST}; do
    run_synthetic_case "${nobs}"
done
run_cuh2_cases
run_petmad_cases
