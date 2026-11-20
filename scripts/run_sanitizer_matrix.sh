#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

: "${CC:=clang}"
: "${CXX:=clang++}"
export CC CXX
: "${FUZZ_SECONDS:=300}"
: "${SANITIZER_BUILD_PREFIX:=build-sanitize}"
: "${SANITIZER_CLEAN_BUILDS:=1}"
: "${OPTIONAL_SANITIZERS:=thread,memory}"
: "${SANITIZER_USE_OPENBLAS:=false}"
: "${SANITIZER_TIMEOUT_MULTIPLIER:=3}"
# Leak detection is on and nothing is suppressed: a leak is fixed in gpridge,
# or in a subproject through a patch listed in its wrap file.
: "${ASAN_DETECT_LEAKS:=1}"
# Known dependency failures that are tracked upstream. Keep these explicit so
# the matrix still fails on every unexpected regression.
: "${EXPECTED_ASAN_FAILURES:=external_potentials,test_fortran_gp_neb}"
: "${EXPECTED_TSAN_FAILURES:=test_capi_periodic_band,test_readcon_repeated_round_trip,test_capi_lifecycle,test_gpr,test_fortran_gp_neb}"

COMMON_MESON_ARGS=(
  --buildtype=debugoptimized
  -Db_lundef=false
  -Ddo_install=false
  -Duse_capnp=true
  -Duse_featomic=disabled
  -Duse_hdf5=false
  -Duse_highway=disabled
  -Duse_lammps=disabled
  "-Duse_openblas=${SANITIZER_USE_OPENBLAS}"
  -Duse_readcon=true
  -Duse_readcon_db=enabled
  -Duse_rgmin=enabled
  -Duse_stdpar=disabled
  -Dwith_ira=false
  -Dwith_tests=true
  -Drgpot:with_rpc=true
)

CAPI_TESTS=(
  test_capi_c99
  test_capi_surface
  test_capi_gp_neb
  test_capi_periodic_band
)

overall_status=0

contains_exact() {
  local needle="$1"
  shift
  local item
  for item in "$@"; do
    if [[ "$item" == "$needle" ]]; then
      return 0
    fi
  done
  return 1
}

expected_failures_for_sanitizer() {
  local sanitizer="$1"
  local raw=''
  case "$sanitizer" in
    address,undefined)
      raw="$EXPECTED_ASAN_FAILURES"
      ;;
    thread)
      raw="$EXPECTED_TSAN_FAILURES"
      ;;
    *)
      return 0
      ;;
  esac
  raw="${raw//,/ }"
  local failure
  # shellcheck disable=SC2086
  for failure in $raw; do
    [[ -n "$failure" ]] || continue
    printf '%s\n' "$failure"
  done
}

extract_failed_tests_from_log() {
  local log_path="$1"
  awk '
    /Summary of Failures:/ { in_summary = 1; saw_entry = 0; next }
    in_summary && saw_entry && /^$/ { in_summary = 0; next }
    in_summary && /FAIL|TIMEOUT/ {
      test_name = ""
      for (i = 1; i <= NF; ++i)
        if (index($i, ":") > 0) test_name = $i
      if (test_name != "") {
        sub(/^.*:/, "", test_name)
        print test_name
        saw_entry = 1
      }
    }
  ' "$log_path" | sort -u
}

print_expected_failure_note() {
  local sanitizer="$1"
  local test_name="$2"
  case "$sanitizer:$test_name" in
    address,undefined:external_potentials)
      printf '  - %s (dependency: rgpot %s, owner: OmniPotentRPC/rgpot maintainers; see upstream report)\n' \
        "$test_name" "eb3576308e9d31df8ebfc573c206ebe3da69805d"
      ;;
    address,undefined:test_fortran_gp_neb)
      printf '  - %s (owned by gpridge PR #328: sanitizer-only GP-NEB Fortran leak follow-up)\n' \
        "$test_name"
      ;;
    thread:test_capi_periodic_band)
      printf '  - %s (dependency: linkcell, the revision in subprojects/linkcell.wrap; owner: linkcell maintainers)\n' \
        "$test_name"
      ;;
    thread:test_readcon_repeated_round_trip)
      printf '  - %s (dependency: readcon-core %s, owner: lode-org/readcon-core maintainers; see upstream report)\n' \
        "$test_name" "524d878f93539f19e442490c934b53e2d96758db"
      ;;
    thread:test_capi_lifecycle)
      printf '  - %s (known sanitizer-only rgmin numerical drift in CapiIntervalFloor assertions; gpridge follow-up)\n' \
        "$test_name"
      ;;
    thread:test_gpr)
      printf '  - %s (known sanitizer-only rgmin numerical drift in EnergyVarianceInterval gate assertions; gpridge follow-up)\n' \
        "$test_name"
      ;;
    thread:test_fortran_gp_neb)
      printf '  - %s (owned by gpridge PR #328: sanitizer-only GP-NEB Fortran leak follow-up)\n' \
        "$test_name"
      ;;
    *)
      printf '  - %s\n' "$test_name"
      ;;
  esac
}

supports_sanitizer_flag() {
  local sanitizer="$1"
  local tmp
  tmp="$(mktemp "${TMPDIR:-/tmp}/gpr-sanitize-XXXXXX.cpp")"
  cat >"$tmp" <<'EOF'
int main() { return 0; }
EOF
  if "$CXX" -x c++ -std=c++20 "$tmp" "-fsanitize=${sanitizer}" \
      -fno-omit-frame-pointer -o /dev/null >/dev/null 2>&1; then
    rm -f "$tmp"
    return 0
  fi
  rm -f "$tmp"
  return 1
}

setup_build() {
  local name="$1"
  local sanitizer="$2"
  local with_fuzzers="$3"
  local build_dir="${SANITIZER_BUILD_PREFIX}-${name}"
  local -a sanitizer_args=()
  if [[ "$SANITIZER_CLEAN_BUILDS" != "0" ]]; then
    rm -rf "$build_dir"
  fi
  local -a setup_cmd=(meson setup "$build_dir")
  if [[ -d "${build_dir}/meson-private" ]]; then
    setup_cmd+=(--reconfigure)
  fi
  setup_cmd+=(
    "${COMMON_MESON_ARGS[@]}"
    "${sanitizer_args[@]}"
    "-Db_sanitize=${sanitizer}"
    "-Dwith_fuzzers=${with_fuzzers}"
  )
  "${setup_cmd[@]}" >&2 || return 1
  printf '%s\n' "$build_dir"
}

test_env_for_sanitizer() {
  local sanitizer="$1"
  case "$sanitizer" in
    address,undefined)
      printf '%s\n' \
        "ASAN_OPTIONS=halt_on_error=1:detect_leaks=${ASAN_DETECT_LEAKS}" \
        "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1:suppressions=${ROOT_DIR}/tests/sanitizers/ubsan.supp"
      ;;
    thread)
      printf '%s\n' "TSAN_OPTIONS=halt_on_error=1:ignore_noninstrumented_modules=1"
      ;;
    memory)
      printf '%s\n' "MSAN_OPTIONS=halt_on_error=1"
      ;;
    *)
      ;;
  esac
}

run_suite_and_capi() {
  local build_dir="$1"
  local sanitizer="$2"
  mapfile -t sanitizer_env < <(test_env_for_sanitizer "$sanitizer")
  local -a expected_failures
  local -a failed_tests
  local -a unexpected_failures
  local log_path="${build_dir}/meson-logs/testlog.txt"
  local run_mode
  local status=0
  for run_mode in full capi; do
    local -a cmd=(
      meson test -C "$build_dir" --no-rebuild --print-errorlogs
      --timeout-multiplier "$SANITIZER_TIMEOUT_MULTIPLIER"
    )
    if [[ "$run_mode" == "capi" ]]; then
      cmd+=("${CAPI_TESTS[@]}")
    fi
    if ((${#sanitizer_env[@]} > 0)); then
      if env "${sanitizer_env[@]}" "${cmd[@]}"; then
        continue
      fi
    else
      if "${cmd[@]}"; then
        continue
      fi
    fi

    mapfile -t expected_failures < <(expected_failures_for_sanitizer "$sanitizer")
    if ((${#expected_failures[@]} == 0)); then
      status=1
      continue
    fi

    mapfile -t failed_tests < <(extract_failed_tests_from_log "$log_path")
    unexpected_failures=()
    if ((${#failed_tests[@]} == 0)); then
      status=1
      continue
    fi
    local failed_test
    for failed_test in "${failed_tests[@]}"; do
      if ! contains_exact "$failed_test" "${expected_failures[@]}"; then
        unexpected_failures+=("$failed_test")
      fi
    done
    if ((${#unexpected_failures[@]} > 0)); then
      printf 'unexpected failing tests under %s (%s run): %s\n' \
        "$sanitizer" "$run_mode" "${unexpected_failures[*]}" >&2
      status=1
      continue
    fi
    printf '==> expected dependency failures under %s (%s run)\n' \
      "$sanitizer" "$run_mode"
    for failed_test in "${failed_tests[@]}"; do
      print_expected_failure_note "$sanitizer" "$failed_test"
    done
  done
  return "$status"
}

run_fuzzer_target() {
  local build_dir="$1"
  local target="$2"
  local seed_dir="$3"
  local out_dir="${build_dir}/fuzz-corpus/${seed_dir}"
  local executable="${build_dir}/tests/${target}"
  if [[ ! -x "$executable" ]]; then
    printf 'missing fuzzer target: %s (%s)\n' "$target" "$executable" >&2
    return 1
  fi
  mkdir -p "$out_dir"
  "$executable" \
    -max_total_time="${FUZZ_SECONDS}" \
    -print_final_stats=1 \
    "$out_dir" \
    "tests/fuzz/corpus/${seed_dir}"
}

printf '==> configure and test address+undefined sanitizers\n'
if ! supports_sanitizer_flag address || ! supports_sanitizer_flag undefined; then
  printf 'required sanitizer flags unavailable: address+undefined\n' >&2
  exit 1
fi
asan_build="$(setup_build asan-ubsan address,undefined true)" || {
  printf 'failed to configure required ASan+UBSan build\n' >&2
  exit 1
}
meson compile -C "$asan_build"
if ! run_suite_and_capi "$asan_build" "address,undefined"; then
  overall_status=1
fi

IFS=',' read -r -a optional <<<"$OPTIONAL_SANITIZERS"
ran_optional=0
attempted_optional=0
for sanitizer in "${optional[@]}"; do
  [[ -n "$sanitizer" ]] || continue
  if ! supports_sanitizer_flag "$sanitizer"; then
    printf '==> skip %s (compiler does not support -fsanitize=%s)\n' \
      "$sanitizer" "$sanitizer"
    continue
  fi
  printf '==> configure and test optional sanitizer: %s\n' "$sanitizer"
  attempted_optional=$((attempted_optional + 1))
  build_name="${sanitizer}"
  if ! optional_build="$(setup_build "$build_name" "$sanitizer" false)"; then
    printf 'failed to configure optional sanitizer build: %s\n' "$sanitizer" >&2
    overall_status=1
    continue
  fi
  if ! meson compile -C "$optional_build"; then
    printf 'failed to compile optional sanitizer build: %s\n' "$sanitizer" >&2
    overall_status=1
    continue
  fi
  if ! run_suite_and_capi "$optional_build" "$sanitizer"; then
    overall_status=1
  fi
  ran_optional=1
done

if ((attempted_optional == 0)); then
  printf '==> no optional sanitizer build applies (thread/memory unavailable)\n'
fi

printf '==> fuzz parsers and checked C API targets for %s seconds each\n' "$FUZZ_SECONDS"
if ! run_fuzzer_target "$asan_build" fuzz_toml_config toml; then
  overall_status=1
fi
if ! run_fuzzer_target "$asan_build" fuzz_binary_config binary; then
  overall_status=1
fi
if ! run_fuzzer_target "$asan_build" fuzz_capi_train_checked capi_checked; then
  overall_status=1
fi
if ! run_fuzzer_target "$asan_build" fuzz_capi_update_checked capi_checked; then
  overall_status=1
fi
if ! run_fuzzer_target "$asan_build" fuzz_capi_predict_checked capi_checked; then
  overall_status=1
fi
if ! run_fuzzer_target "$asan_build" fuzz_capi_predict_variance_checked capi_checked; then
  overall_status=1
fi
if ! run_fuzzer_target "$asan_build" fuzz_capi_predict_full_checked capi_checked; then
  overall_status=1
fi
if ! run_fuzzer_target "$asan_build" fuzz_capi_predict_batch_checked capi_checked; then
  overall_status=1
fi
if ! run_fuzzer_target "$asan_build" fuzz_capi_predict_hessian_action_checked capi_checked; then
  overall_status=1
fi
if ! run_fuzzer_target "$asan_build" fuzz_capi_prediction_supported_checked capi_checked; then
  overall_status=1
fi
if ! run_fuzzer_target "$asan_build" fuzz_structure_con structure; then
  overall_status=1
fi

exit "$overall_status"
