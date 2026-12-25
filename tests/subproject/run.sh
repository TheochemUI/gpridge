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

meson setup "$work/build" "$work"
meson compile -C "$work/build"
meson test -C "$work/build" --no-rebuild --verbose uses_gpridge
