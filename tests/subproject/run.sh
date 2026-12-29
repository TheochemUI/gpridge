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

# The parent has its own rgpot: the pinned revision, but without the engine
# header and the serial dependency, which older revisions do not name.
grep -v '^diff_files' "$source_root/subprojects/rgpot.wrap" \
    >"$work/subprojects/rgpot.wrap"
meson subprojects download --sourcedir "$work" rgpot
find "$work/subprojects/rgpot" -name meson.build -exec sed -i \
    's/\brgpot_dep_no_openmp\b/_rgpot_serial_dep/; s/\bengine_abi_header\b/_rgpot_engine_header/' {} +

# It brings the rgsafemath that gpridge needs, since rgpot would fetch an older one.
cp "$source_root/subprojects/rgsafemath.wrap" "$work/subprojects/"

# It has its own minimage as well, without the patch of gpridge that installs it
# from a subproject. It does not name the library that it compiles, like that of
# a parent with only the headers, which links the crate itself.
grep -v '^diff_files' "$source_root/subprojects/minimage.wrap" \
    >"$work/subprojects/minimage.wrap"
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

# A parent with no wrap of its own gets both libraries from gpridge, and the
# header and the pkg-config file that gpridge.pc and the public headers need.
# The install plan shows that without a second build.
plain=$work/plain
mkdir -p "$plain/subprojects"
cp "$here/plain/meson.build" "$plain/"
ln -s "$source_root" "$plain/subprojects/gpridge"
for build in first redirects checkouts; do
    # The second time, Meson has written redirects to the wraps of gpridge, and
    # the third time only their checkouts are left.
    if [ $build = checkouts ]; then
        rm "$plain/subprojects/linkcell.wrap" "$plain/subprojects/minimage.wrap"
    fi
    meson setup "$plain/$build" "$plain" --prefix "$plain/prefix" --libdir lib
    planned=$(meson introspect --installed "$plain/$build")
    for name in lib/liblinkcell.so lib/libminimage.so include/minimage.h \
        lib/pkgconfig/minimage.pc; do
        if ! grep -qF "\"$plain/prefix/$name\"" <<<"$planned"; then
            echo "gpridge does not install $name for a parent without it" >&2
            exit 1
        fi
    done
done
