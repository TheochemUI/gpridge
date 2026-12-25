#!/usr/bin/env bash
# Build and run the program in this directory with gpridge as a subproject.
#
# Usage: run.sh WORKDIR
# WORKDIR must not exist. The parent project is made there; the checkout
# itself is only linked and stays as it is.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source_root=$(cd "$here/../.." && pwd)
mkdir -p "$1"
work=$(cd "$1" && pwd)
cp "$here/meson.build" "$here/main.cpp" "$work/"
mkdir "$work/subprojects"
ln -s "$source_root" "$work/subprojects/gpridge"

# The parent has its own rgpot: the pinned revision, but without the patch of
# gpridge that names the engine header, and without the serial dependency that
# older revisions do not have.
grep -v '^diff_files' "$source_root/subprojects/rgpot.wrap" \
    >"$work/subprojects/rgpot.wrap"
meson subprojects download --sourcedir "$work" rgpot
sed -i 's/rgpot_dep_no_openmp/_rgpot_serial_dep/' \
    "$work/subprojects/rgpot/meson.build" \
    "$work/subprojects/rgpot/CppCore/meson.build"

# Its minimage does not name the library that it compiles, like that of a parent
# with only the headers, which links the crate itself.
cp "$source_root/subprojects/minimage.wrap" "$work/subprojects/"
cp -r "$source_root/subprojects/packagefiles" "$work/subprojects/"
meson subprojects download --sourcedir "$work" minimage
sed -i 's/\bminimage_cargo\b/_minimage_parts/g' \
    "$work/subprojects/minimage/meson.build"

meson setup "$work/build" "$work"
meson compile -C "$work/build"
meson test -C "$work/build" --no-rebuild --verbose uses_gpridge
