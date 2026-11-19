#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.
#
# Run python/tests against a sanitized build tree.
#
# Usage: scripts/run_sanitized_pytest.sh BUILD_DIR [pytest arguments...]
#
# BUILD_DIR is configured with -Db_sanitize=address,undefined, -Db_lundef=false
# and -Dwith_python=true and has built the python/_core extension and the gprn
# and gprd drivers:
#   meson compile -C BUILD_DIR python/_core.cpython-3*.so gprn gprd
#
# The interpreter is not instrumented, so the sanitizer runtimes are preloaded
# into it. Tests marked sanitizer_incompatible cannot run that way and are
# left out; scripts/run_sanitizer_matrix.sh and the ordinary pytest run cover
# them. Leak detection is off: the interpreter and NumPy keep allocations until
# exit, and LeakSanitizer cannot tell them from a gpridge leak. The meson
# tests, which are instrumented end to end, run it on.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if (($# < 1)); then
  echo "usage: $0 BUILD_DIR [pytest arguments...]" >&2
  exit 2
fi
build_dir="$(cd "$1" && pwd)"
shift

: "${CXX:=clang++}"

shopt -s nullglob
extensions=("$build_dir"/python/_core*.so)
if ((${#extensions[@]} != 1)); then
  echo "expected one python/_core extension in $build_dir, found ${#extensions[@]}" >&2
  exit 1
fi

package_dir="$(mktemp -d "${TMPDIR:-/tmp}/gpr-sanitized-pytest-XXXXXX")"
log_dir="$build_dir/sanitizer-logs"
trap 'rm -rf "$package_dir"' EXIT
mkdir -p "$package_dir/gpr_optim" "$log_dir"
for source in python/gpr_optim/*; do
  [[ "$source" == *.cpp ]] && continue
  ln -s "$ROOT_DIR/$source" "$package_dir/gpr_optim/$(basename "$source")"
done
ln -s "${extensions[0]}" "$package_dir/gpr_optim/$(basename "${extensions[0]}")"

runtime() {
  local name="$1" fallback="$2" path
  path="$("$CXX" -print-file-name="$name")"
  if [[ ! -f "$path" ]]; then
    path="$("$CXX" -print-file-name="$fallback")"
  fi
  printf '%s' "$path"
}
preload="$(runtime libclang_rt.asan-x86_64.so libasan.so):$(runtime libclang_rt.ubsan_standalone-x86_64.so libubsan.so)"

# The extension finds libgpr_optim and the subproject libraries through its
# RUNPATH, relative to $ORIGIN. The symlink in package_dir moves $ORIGIN, so
# the same directories go on LD_LIBRARY_PATH, in the same order.
runpath="$(readelf -d "${extensions[0]}" | sed -n 's/.*(RUNPATH).*\[\(.*\)\]/\1/p')"
library_path="${runpath//\$ORIGIN/$build_dir/python}"

# A report in a captured stream is lost when the process exits, so the
# sanitizers write to files. The reports are printed when pytest fails.
export ASAN_OPTIONS="halt_on_error=1:detect_leaks=0:log_path=$log_dir/asan"
export UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1:suppressions=$ROOT_DIR/tests/sanitizers/ubsan.supp:log_path=$log_dir/ubsan"
export LD_PRELOAD="$preload"
export LD_LIBRARY_PATH="$library_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$package_dir${PYTHONPATH:+:$PYTHONPATH}"
export GPR_OPTIM_BUILD_DIR="$build_dir"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

rm -f "$log_dir"/asan.* "$log_dir"/ubsan.*
status=0
python3 -m pytest python/tests -m "not sanitizer_incompatible" -p no:cacheprovider "$@" || status=$?
reports=("$log_dir"/asan.* "$log_dir"/ubsan.*)
if ((${#reports[@]} > 0)); then
  echo "==> sanitizer reports in $log_dir" >&2
  cat "${reports[@]}" >&2
  status=1
fi
exit "$status"
