#!/bin/sh
# Build twice in different directories and compare the SBOM.
# The installed library and the wheel are compared when both builds produce them.
# SOURCE_DATE_EPOCH defaults to 0 so an unset clock does not change the bytes.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
EPOCH=${SOURCE_DATE_EPOCH:-0}
export SOURCE_DATE_EPOCH="$EPOCH"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/gpridge-repro.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

if ! command -v meson >/dev/null 2>&1; then
  echo "meson is required to build and compare the SBOM, library, and wheel" >&2
  exit 1
fi

# Both installs use one prefix. DESTDIR only changes where the files land,
# so an rpath or a cmake prefix string is the same in both trees.
INSTALL_PREFIX=/usr

build_one() {
  label=$1
  build=$WORK/build-$label
  dest=$WORK/dest-$label
  # Cargo records the absolute build directory unless the compiler remaps it.
  # The C and C++ file-prefix maps are added by meson from these same roots.
  export RUSTFLAGS="--remap-path-prefix=${ROOT}=/source --remap-path-prefix=${build}=/build"
  if ! meson setup "$build" "$ROOT" -Dsbom=enabled -Dwith_tests=false -Dwith_python=false -Dwith_drivers=disabled --wrap-mode=nodownload --prefix "$INSTALL_PREFIX"; then
    echo "meson setup failed for $label" >&2
    return 2
  fi
  if ! meson compile -C "$build"; then
    echo "meson compile failed for $label" >&2
    return 2
  fi
  if ! meson install -C "$build" --destdir "$dest"; then
    echo "meson install failed for $label" >&2
    return 2
  fi
  return 0
}

build_one a

source_version=$(meson devenv -C "$WORK/build-a" -- python3 -c \
  "import sys; sys.path.insert(0, '$ROOT/scripts'); from project_version import project_version; print(project_version())")
generate_source_sbom() {
  output=$1
  meson devenv -C "$WORK/build-a" -- python3 "$ROOT/scripts/gen_in_tree_sbom.py" \
    --source-root "$ROOT" \
    --meson-info "$WORK/build-a/meson-info" \
    --name gpr_optim \
    --version "$source_version" \
    --license MIT \
    --cdx "$output/gpridge.cdx.json" \
    --spdx "$output/gpridge.spdx.json" \
    --spdx3 "$output/gpridge.spdx3.json" \
    --sha "$output/gpridge.sbom.sha256" \
    --header "$output/gpr_sbom_digest.h"
}
mkdir -p "$WORK/source-a" "$WORK/source-b"
generate_source_sbom "$WORK/source-a"
generate_source_sbom "$WORK/source-b"
for name in gpridge.cdx.json gpridge.spdx.json gpridge.spdx3.json gpridge.sbom.sha256 gpr_sbom_digest.h; do
  if ! cmp -s "$WORK/source-a/$name" "$WORK/source-b/$name"; then
    echo "source SBOM bytes differ: $name" >&2
    exit 1
  fi
done
echo "source SBOM bytes match at SOURCE_DATE_EPOCH=$EPOCH"

build_one b

status=0
for name in gpridge.cdx.json gpridge.spdx.json gpridge.spdx3.json gpridge.sbom.sha256 gpr_sbom_digest.h; do
  if ! cmp -s "$WORK/build-a/$name" "$WORK/build-b/$name"; then
    echo "SBOM bytes differ: $name" >&2
    status=1
  fi
done
if [ "$status" -ne 0 ]; then
  exit "$status"
fi
echo "SBOM bytes match at SOURCE_DATE_EPOCH=$EPOCH"

lib_a=$(find "$WORK/dest-a" \( -name 'libgpr_optim.so' -o -name 'libgpr_optim.dylib' \) -print -quit)
lib_b=$(find "$WORK/dest-b" \( -name 'libgpr_optim.so' -o -name 'libgpr_optim.dylib' \) -print -quit)
if [ -z "$lib_a" ] || [ -z "$lib_b" ]; then
  echo "installed library not found" >&2
  exit 1
fi
lib_status=0
meson devenv -C "$WORK/build-a" -- python3 - "$lib_a" "$lib_b" <<'PY' || lib_status=$?
import pathlib
import sys

left_path, right_path = sys.argv[1], sys.argv[2]
left = pathlib.Path(left_path).read_bytes()
right = pathlib.Path(right_path).read_bytes()
if left == right:
    print("installed library bytes match")
    sys.exit(0)
print("installed library bytes differ", file=sys.stderr)
print(f"  lengths {len(left)} {len(right)}", file=sys.stderr)
limit = min(len(left), len(right))
for index in range(limit):
    if left[index] != right[index]:
        print(f"  first byte {index}: {left[index]:02x} vs {right[index]:02x}", file=sys.stderr)
        break
sys.exit(1)
PY

sbom_a=$(find "$WORK/dest-a" -path '*/share/gpridge/sbom/gpridge.cdx.json' -print -quit)
sbom_b=$(find "$WORK/dest-b" -path '*/share/gpridge/sbom/gpridge.cdx.json' -print -quit)
if [ -z "$sbom_a" ] || [ -z "$sbom_b" ]; then
  echo "installed SBOM files not found" >&2
  exit 1
fi
sbom_dir_a=$(dirname "$sbom_a")
sbom_dir_b=$(dirname "$sbom_b")
for name in gpridge.cdx.json gpridge.spdx.json gpridge.spdx3.json gpridge.sbom.sha256; do
  if ! cmp -s "$sbom_dir_a/$name" "$sbom_dir_b/$name"; then
    echo "installed SBOM bytes differ: $name" >&2
    exit 1
  fi
done
echo "installed SBOM bytes match"

if ! meson devenv -C "$WORK/build-a" -- python3 -c 'import mesonpy' >/dev/null 2>&1; then
  echo "mesonpy is not installed in the build environment; the wheel was not compared" >&2
  exit 1
fi

build_wheel() {
  label=$1
  dest=$WORK/wheel-$label
  build=$WORK/wheelbuild-$label
  mkdir -p "$dest" "$build"
  # meson-python's build directory has to be known so Rust can remap it to
  # the same prefix the C and C++ file-prefix maps use. A random temp dir
  # would leave a different suffix in each wheel.
  export RUSTFLAGS="--remap-path-prefix=${ROOT}=/source --remap-path-prefix=${build}=/build"
  meson devenv -C "$build" -- python3 -m pip wheel --no-build-isolation --no-deps \
    --config-settings=builddir="$build" \
    -w "$dest" "$ROOT"
}

build_wheel a
build_wheel b
wheel_a=$(find "$WORK/wheel-a" -name '*.whl' -print -quit)
wheel_b=$(find "$WORK/wheel-b" -name '*.whl' -print -quit)
if [ -z "$wheel_a" ] || [ -z "$wheel_b" ]; then
  echo "wheel was not produced" >&2
  exit 1
fi
meson devenv -C "$WORK/build-a" -- python3 - "$wheel_a" "$wheel_b" <<'PY'
import sys
import zipfile

def members(path):
    with zipfile.ZipFile(path) as archive:
        return {info.filename: archive.read(info.filename) for info in archive.infolist()}

left_path, right_path = sys.argv[1], sys.argv[2]
left, right = members(left_path), members(right_path)
names = sorted(set(left) | set(right))
differed = False
for name in names:
    a = left.get(name)
    b = right.get(name)
    if a == b:
        continue
    differed = True
    print(f"wheel member differs: {name}", file=sys.stderr)
    if a is None or b is None:
        print("  present on only one side", file=sys.stderr)
        continue
    print(f"  lengths {len(a)} {len(b)}", file=sys.stderr)
    limit = min(len(a), len(b))
    for index in range(limit):
        if a[index] != b[index]:
            print(f"  first byte {index}: {a[index]:02x} vs {b[index]:02x}", file=sys.stderr)
            break
if differed:
    sys.exit(1)
print("wheel member bytes match")
PY
if [ "$lib_status" -ne 0 ]; then
  exit "$lib_status"
fi
