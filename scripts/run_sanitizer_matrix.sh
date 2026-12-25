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
# The parts to run: "address" is the suite under address+undefined, "fuzzers" the
# fuzzers under the same sanitizers, and "optional" the suite under each of
# OPTIONAL_SANITIZERS. Where a job has a time limit, each part can be a job of
# its own.
: "${SANITIZER_PARTS:=address,fuzzers,optional}"
: "${SANITIZER_USE_OPENBLAS:=false}"
: "${SANITIZER_TIMEOUT_MULTIPLIER:=3}"
# Leak detection is on and nothing is suppressed: a leak is fixed in gpridge,
# or in a subproject through a patch listed in its wrap file.
: "${ASAN_DETECT_LEAKS:=1}"
# Per-test-case allowlist only (<meson_test>::<TestSuite.TestCase>). Bare
# executable names, sanitizer reports and process-exit/leak failures are never
# allowlisted so leaks and crashes remain visible.
: "${EXPECTED_ASAN_FAILURES:=}"
: "${EXPECTED_TSAN_FAILURES:=}"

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

# <fuzzer>:<directory of its seeds below tests/fuzz/corpus>
FUZZERS=(
  fuzz_toml_config:toml
  fuzz_binary_config:binary
  fuzz_capi_calls:capi
  fuzz_environment_types:environment
  fuzz_seed_kernel:seed
  fuzz_readcon_frame:readcon
  fuzz_capi_train_checked:capi_checked
  fuzz_capi_update_checked:capi_checked
  fuzz_capi_predict_checked:capi_checked
  fuzz_capi_predict_variance_checked:capi_checked
  fuzz_capi_predict_full_checked:capi_checked
  fuzz_capi_predict_batch_checked:capi_checked
  fuzz_capi_predict_hessian_action_checked:capi_checked
  fuzz_capi_prediction_supported_checked:capi_checked
  fuzz_structure_con:structure
)

overall_status=0
# The number of suites and fuzzers that have run.
checks_run=0
# The address+undefined build tree, once it is configured.
asan_build=''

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

extract_failed_cases_from_json() {
  local json_path="$1"
  python3 - "$json_path" <<'PY'
import json
import re
import sys

json_path = sys.argv[1]
try:
    with open(json_path, "r", encoding="utf-8", errors="replace") as handle:
        raw_lines = handle.readlines()
except OSError:
    sys.exit(0)

gtest_failed = re.compile(
    r"^\[\s*FAILED\s*\]\s+([A-Za-z0-9_./]+(?:\.[A-Za-z0-9_./]+)+)(?:\s*\(|$)"
)
sanitizer_markers = (
    "ERROR: AddressSanitizer",
    "ERROR: LeakSanitizer",
    "WARNING: ThreadSanitizer",
    "ERROR: MemorySanitizer",
    "runtime error:",
)

failures = set()
for line in raw_lines:
    line = line.strip()
    if not line:
        continue
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        continue
    result = record.get("result", "")
    if result in ("OK", "EXPECTEDFAIL", "SKIP"):
        continue
    name = str(record.get("name", "")).strip()
    if " / " in name:
        name = name.rsplit(" / ", 1)[-1].strip()
    elif ":" in name:
        name = name.rsplit(":", 1)[-1].strip()
    if not name:
        continue
    stdout = str(record.get("stdout") or "")
    stderr = str(record.get("stderr") or "")
    combined = stdout + "\n" + stderr
    if any(marker in combined for marker in sanitizer_markers):
        failures.add(f"{name}::<sanitizer_report>")
    cases = set()
    for out_line in stdout.splitlines():
        match = gtest_failed.match(out_line.strip())
        if match:
            cases.add(match.group(1))
    if cases:
        for case_name in cases:
            failures.add(f"{name}::{case_name}")
    elif f"{name}::<sanitizer_report>" not in failures:
        failures.add(f"{name}::<process_exit>")

for item in sorted(failures):
    print(item)
PY
}

validate_allowlist_entries() {
  local entry
  for entry in "$@"; do
    if [[ "$entry" != *"::"* || "$entry" == *"::<sanitizer_report>" || "$entry" == *"::<process_exit>" ]]; then
      printf 'invalid expected-failure allowlist entry (must be <test>::<Suite.Case>): %s\n' \
        "$entry" >&2
      return 1
    fi
  done
  return 0
}

print_expected_failure_note() {
  local sanitizer="$1"
  local test_case="$2"
  printf '  - %s (allowlisted under %s)\n' "$test_case" "$sanitizer"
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
        "ASAN_OPTIONS=halt_on_error=1:detect_leaks=${ASAN_DETECT_LEAKS}:print_stacktrace=1" \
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
  local json_path="${build_dir}/meson-logs/testlog.json"
  local run_mode
  local status=0
  checks_run=$((checks_run + 1))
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
    if ! validate_allowlist_entries "${expected_failures[@]}"; then
      status=1
      continue
    fi

    mapfile -t failed_tests < <(extract_failed_cases_from_json "$json_path")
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
      printf 'unexpected failing test cases under %s (%s run): %s\n' \
        "$sanitizer" "$run_mode" "${unexpected_failures[*]}" >&2
      status=1
      continue
    fi
    printf '==> allowlisted test-case failures under %s (%s run)\n' \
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
  checks_run=$((checks_run + 1))
  mkdir -p "$out_dir"
  env \
    "ASAN_OPTIONS=halt_on_error=1:detect_leaks=${ASAN_DETECT_LEAKS}:print_stacktrace=1" \
    "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1:suppressions=${ROOT_DIR}/tests/sanitizers/ubsan.supp" \
    "$executable" \
    -max_total_time="${FUZZ_SECONDS}" \
    -print_final_stats=1 \
    "$out_dir" \
    "tests/fuzz/corpus/${seed_dir}"
}

# Delete a finished sanitizer tree when SANITIZER_CLEAN_BUILDS is enabled.
# Empty paths, the filesystem root, and directories outside this script's
# build prefix are refused.
remove_sanitizer_build() {
  local build_dir="$1"
  if [[ "$SANITIZER_CLEAN_BUILDS" == "0" ]]; then
    return 0
  fi
  if [[ -z "$build_dir" || "$build_dir" == "/" || "$build_dir" == "." ]]; then
    printf 'refusing to remove sanitizer build dir %q\n' "$build_dir" >&2
    return 1
  fi
  case "$build_dir" in
    *..*)
      printf 'refusing to remove sanitizer build dir %q\n' "$build_dir" >&2
      return 1
      ;;
    "${SANITIZER_BUILD_PREFIX}-"*) ;;
    *)
      printf 'refusing to remove sanitizer build dir %q\n' "$build_dir" >&2
      return 1
      ;;
  esac
  rm -rf -- "$build_dir"
}

# Configure the address+undefined build unless a part has done so already.
configure_address_build() {
  if [[ -n "$asan_build" ]]; then
    return 0
  fi
  if ! supports_sanitizer_flag address || ! supports_sanitizer_flag undefined; then
    printf 'required sanitizer flags unavailable: address+undefined\n' >&2
    exit 1
  fi
  asan_build="$(setup_build asan-ubsan address,undefined true)" || {
    printf 'failed to configure required ASan+UBSan build\n' >&2
    exit 1
  }
}

run_address_part() {
  printf '==> configure and test address+undefined sanitizers\n'
  configure_address_build
  meson compile -C "$asan_build"
  if ! run_suite_and_capi "$asan_build" "address,undefined"; then
    overall_status=1
  fi
}

# Succeed when FUZZERS names every fuzzer of the build, so that none is built but
# never run.
all_fuzzers_listed() {
  local build_dir="$1"
  local status=0
  local name
  local -a built
  mapfile -t built < <(meson introspect "$build_dir" --targets | python3 -c '
import json, sys

for target in json.load(sys.stdin):
    if target["name"].startswith("fuzz_"):
        print(target["name"])')
  if ((${#built[@]} == 0)); then
    printf 'the build has no fuzzer: %s\n' "$build_dir" >&2
    return 1
  fi
  for name in "${built[@]}"; do
    if ! contains_exact "$name" "${FUZZERS[@]%%:*}"; then
      printf 'fuzzer without an entry in FUZZERS: %s\n' "$name" >&2
      status=1
    fi
  done
  return "$status"
}

run_fuzzers_part() {
  local fuzzer
  printf '==> fuzz %d targets for %s seconds each\n' "${#FUZZERS[@]}" "$FUZZ_SECONDS"
  configure_address_build
  if ! all_fuzzers_listed "$asan_build"; then
    overall_status=1
  fi
  meson compile -C "$asan_build" "${FUZZERS[@]%%:*}"
  for fuzzer in "${FUZZERS[@]}"; do
    if ! run_fuzzer_target "$asan_build" "${fuzzer%%:*}" "${fuzzer##*:}"; then
      overall_status=1
    fi
  done
}

run_optional_part() {
  IFS=',' read -r -a optional <<<"$OPTIONAL_SANITIZERS"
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
      remove_sanitizer_build "${SANITIZER_BUILD_PREFIX}-${build_name}"
      continue
    fi
    if ! meson compile -C "$optional_build"; then
      printf 'failed to compile optional sanitizer build: %s\n' "$sanitizer" >&2
      overall_status=1
      remove_sanitizer_build "$optional_build"
      continue
    fi
    if ! run_suite_and_capi "$optional_build" "$sanitizer"; then
      overall_status=1
    fi
    remove_sanitizer_build "$optional_build"
  done

  if ((attempted_optional == 0)); then
    printf '==> no optional sanitizer build applies (thread/memory unavailable)\n'
  fi
}

run_sanitizer_matrix() {
  overall_status=0
  checks_run=0
  local -a parts
  local part
  IFS=',' read -r -a parts <<<"$SANITIZER_PARTS"
  for part in "${parts[@]}"; do
    if ! contains_exact "$part" address fuzzers optional; then
      printf 'unknown part in SANITIZER_PARTS: %q\n' "$part" >&2
      exit 2
    fi
  done

  if contains_exact address "${parts[@]}"; then
    run_address_part
  fi
  if contains_exact fuzzers "${parts[@]}"; then
    run_fuzzers_part
  fi
  # Drop the address+undefined tree before the optional sanitizers.
  if [[ -n "$asan_build" ]]; then
    remove_sanitizer_build "$asan_build"
    asan_build=''
  fi
  if contains_exact optional "${parts[@]}"; then
    run_optional_part
  fi

  if ((checks_run == 0)); then
    printf 'no suite and no fuzzer has run (parts: %s)\n' "$SANITIZER_PARTS" >&2
    overall_status=1
  fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  run_sanitizer_matrix
  exit "$overall_status"
fi
