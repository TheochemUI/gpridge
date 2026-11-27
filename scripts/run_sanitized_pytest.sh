#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.
#
# Run python/tests against a sanitized build tree.
#
# Usage: scripts/run_sanitized_pytest.sh BUILD_DIR [pytest arguments...]
#
# A BUILD_DIR that is not configured yet is configured here, with the options
# of scripts/run_sanitizer_matrix.sh that matter (-Db_sanitize=address,undefined,
# -Db_lundef=false, -Dwith_ira=false) and -Dwith_python=true, from CC, CXX and
# FC (clang, clang++, gfortran by default). An existing BUILD_DIR must have been
# configured with the same options; the script stops when it was not. The tree
# is then built, so the python/_core extension and the gprn and gprd drivers
# are current.
#
# -Dwith_ira=false is required: IRA is built with the Fortran compiler and
# links that compiler's sanitizer runtime, which is not the Clang runtime of
# the rest of the build, and gprn then aborts with "linked against
# incompatible ASan runtimes". meson.build refuses the combination.
#
# The interpreter is not instrumented, so the sanitizer runtimes are preloaded
# into it. Tests marked sanitizer_incompatible cannot run that way and are
# left out; scripts/run_sanitizer_matrix.sh and the ordinary pytest run cover
# them. Tests marked installed_distribution start an isolated interpreter that
# needs gpr_optim installed, which this uninstalled build is not, and are left
# out too. Leak detection is off: the interpreter and NumPy keep allocations until
# exit, and LeakSanitizer cannot tell them from a gpridge leak. The meson
# tests, which are instrumented end to end, run it on.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if (($# < 1)); then
  echo "usage: $0 BUILD_DIR [pytest arguments...]" >&2
  exit 2
fi
build_dir="$1"
shift

if [[ ! -f "$build_dir/build.ninja" ]]; then
  CC="${CC:-clang}" CXX="${CXX:-clang++}" FC="${FC:-gfortran}" \
    meson setup "$build_dir" \
    --buildtype=debugoptimized \
    -Db_lundef=false \
    -Db_sanitize=address,undefined \
    -Ddo_install=false \
    -Duse_hdf5=false \
    -Dwith_ira=false \
    -Dwith_python=true \
    -Dwith_tests=true
fi
build_dir="$(cd "$build_dir" && pwd)"

# The scripts under test import these. A missing one is a failure of the run,
# not a reason to skip tests; the "test" extra of pyproject.toml provides them.
for module in click; do
  if ! python3 -c "import $module" 2>/dev/null; then
    echo "run_sanitized_pytest.sh: python module '$module' is not installed;" \
      "install the test extra (pip install 'gpr_optim[test]') or pip install $module" >&2
    exit 1
  fi
done

option_value() {
  meson introspect "$build_dir" --buildoptions |
    python3 -c 'import json, sys
for option in json.load(sys.stdin):
    if option["name"] == sys.argv[1]:
        print(str(option["value"]).lower())' "$1"
}
[[ "$(option_value b_sanitize)" == *address* ]] || {
  echo "$build_dir was not configured with -Db_sanitize=address,undefined" >&2
  exit 1
}
[[ "$(option_value with_python)" == true ]] || {
  echo "$build_dir was not configured with -Dwith_python=true" >&2
  exit 1
}
[[ "$(option_value with_ira)" == false ]] || {
  echo "$build_dir was configured with with_ira=true; reconfigure it with" \
    "-Dwith_ira=false (libira.so links the Fortran compiler's sanitizer" \
    "runtime and gprn aborts with incompatible ASan runtimes)" >&2
  exit 1
}
meson compile -C "$build_dir"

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

# importlib.metadata finds the distribution through a *.dist-info directory on
# sys.path. The tree is not installed, so the package directory carries the
# minimum of one, with the version meson stamps into the build.
version="$(meson introspect "$build_dir" --projectinfo |
  python3 -c 'import json, sys; print(json.load(sys.stdin)["version"])')"
dist_info="$package_dir/gpr_optim-$version.dist-info"
mkdir "$dist_info"
printf 'Metadata-Version: 2.1\nName: gpr_optim\nVersion: %s\n' "$version" \
  >"$dist_info/METADATA"

# The engine bridge and the engine tests locate the library through this
# variable and skip without it, so it is set from the build and must exist.
engine_library="$build_dir/libgpr_engine.so"
if [[ ! -f "$engine_library" ]]; then
  echo "$engine_library is missing; the build did not produce the engine" \
    "library the Python tests load" >&2
  exit 1
fi

cxx_id_and_command="$(meson introspect "$build_dir" --compilers |
  python3 -c 'import json, sys
cpp = json.load(sys.stdin)["host"]["cpp"]
print(cpp["id"], cpp["exelist"][0])')"
cxx_id="${cxx_id_and_command%% *}"
cxx="${cxx_id_and_command#* }"
case "$cxx_id" in
  clang)
    asan_name=libclang_rt.asan-x86_64.so
    ubsan_name=libclang_rt.ubsan_standalone-x86_64.so
    ;;
  gcc)
    asan_name=libasan.so
    ubsan_name=libubsan.so
    ;;
  *)
    echo "no sanitizer runtime known for the $cxx_id C++ compiler" >&2
    exit 1
    ;;
esac

# -print-file-name echoes the bare name when the compiler does not know the
# file, and a preload of a missing runtime fails late and obscurely.
runtime() {
  local path
  path="$("$cxx" -print-file-name="$1")"
  if [[ ! -f "$path" ]]; then
    echo "$cxx has no $1 (-print-file-name gave '$path')" >&2
    exit 1
  fi
  printf '%s' "$path"
}
asan_runtime="$(runtime "$asan_name")"
ubsan_runtime="$(runtime "$ubsan_name")"
preload="$asan_runtime:$ubsan_runtime"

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
export GPR_ENGINE_LIBRARY="$engine_library"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

rm -f "$log_dir"/asan.* "$log_dir"/ubsan.*
status=0
python3 -m pytest python/tests -m "not sanitizer_incompatible and not installed_distribution" -p no:cacheprovider "$@" || status=$?
reports=("$log_dir"/asan.* "$log_dir"/ubsan.*)
if ((${#reports[@]} > 0)); then
  echo "==> sanitizer reports in $log_dir" >&2
  cat "${reports[@]}" >&2
  status=1
fi
exit "$status"
