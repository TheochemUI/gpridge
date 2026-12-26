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
cp "$here/meson.build" "$here/main.cpp" "$here/parent_library.c" "$work/"
mkdir "$work/subprojects"
ln -s "$source_root" "$work/subprojects/gpridge"

# The parent has its own rgpot: the pinned revision, but without the patch of
# gpridge that names the engine header, without the serial dependency that older
# revisions do not have, and without the vesin that newer ones do not have.
grep -v '^diff_files' "$source_root/subprojects/rgpot.wrap" \
    >"$work/subprojects/rgpot.wrap"
meson subprojects download --sourcedir "$work" rgpot
find "$work/subprojects/rgpot" -name meson.build -exec sed -i \
    's/\brgpot_dep_no_openmp\b/_rgpot_serial_dep/; s/\bvesin_dep\b/_rgpot_vesin/' {} +

# Its minimage does not name the library that it compiles, like that of a parent
# with only the headers, which links the crate itself.
cp "$source_root/subprojects/minimage.wrap" "$work/subprojects/"
cp -r "$source_root/subprojects/packagefiles" "$work/subprojects/"
meson subprojects download --sourcedir "$work" minimage
sed -i 's/\bminimage_cargo\b/_minimage_parts/g' \
    "$work/subprojects/minimage/meson.build"

meson setup "$work/build" "$work" --prefix "$work/prefix" --libdir lib
meson compile -C "$work/build"
meson test -C "$work/build" --no-rebuild --verbose uses_gpridge

# The parent installs linkcell and minimage libraries of its own.
meson install -C "$work/build" --no-rebuild --quiet
for name in liblinkcell.so libminimage.so; do
    cmp "$work/build/$name" "$work/prefix/lib/$name"
done
