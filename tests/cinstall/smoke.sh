#!/bin/sh
# Install gpr_optim into a staging root and build the C example, a C++
# consumer and the Fortran example against the installed gpr_optim.pc.
#
# Usage: smoke.sh MESON BUILDDIR SOURCEDIR
# CC, CXX and FC name the compilers (each may carry a wrapper).
set -eu
meson=$1
build=$(CDPATH= cd -- "$2" && pwd)
src=$(CDPATH= cd -- "$3" && pwd)
cc=${CC:-cc}
cxx=${CXX:-c++}
fc=${FC:-gfortran}

# A reinstall overwrites the staging root in place.
stage=$build/cinstall-root
out=$build/cinstall-out
mkdir -p "$stage" "$out"
"$meson" install -C "$build" --no-rebuild --quiet --destdir "$stage"

pc=$(find "$stage" -name gpr_optim.pc -print | head -n 1)
if [ -z "$pc" ]; then
    echo "gpr_optim.pc was not installed under $stage" >&2
    exit 1
fi
# pkg-config --define-prefix stops at the first directory named lib. A
# multiarch layout lib/<triplet>/pkgconfig therefore makes the prefix the
# lib directory, and includedir becomes lib/include. Rewrite prefix to the
# staged directory that actually holds the header, then read the file's
# own includedir and libdir.
staged=$(dirname "$pc")
while [ "$staged" != / ] && [ ! -f "$staged/include/gpr/capi/gpr_optim_c.h" ]; do
    staged=$(dirname "$staged")
done
if [ ! -f "$staged/include/gpr/capi/gpr_optim_c.h" ]; then
    echo "installed tree has no gpr/capi/gpr_optim_c.h under $stage" >&2
    exit 1
fi
sed "s|^prefix=.*|prefix=${staged}|" "$pc" >"$out/gpr_optim.pc"
pkgc() {
    PKG_CONFIG_PATH=$out pkg-config "$@" gpr_optim
}
cflags=$(pkgc --cflags)
libs=$(pkgc --libs)
libdir=$(pkgc --variable=libdir)
includedir=$(pkgc --variable=includedir)

header=$includedir/gpr/capi/gpr_optim_c.h
if [ ! -f "$header" ]; then
    echo "pkg-config includedir has no gpr/capi/gpr_optim_c.h: $header" >&2
    exit 1
fi
if ! cmp "$header" "$src/gpr/capi/gpr_optim_c.h"; then
    echo "the installed header differs from the source" >&2
    exit 1
fi

# The pkg-config ABI variables are the header's.
abi_major=$(sed -n 's/^#define GPR_C_ABI_MAJOR \([0-9]*\)$/\1/p' "$header")
abi_minor=$(sed -n 's/^#define GPR_C_ABI_MINOR \([0-9]*\)$/\1/p' "$header")
if [ "$(pkgc --variable=c_abi_major)" != "$abi_major" ] ||
    [ "$(pkgc --variable=c_abi_minor)" != "$abi_minor" ]; then
    echo "gpr_optim.pc ABI $(pkgc --variable=c_abi_major).$(pkgc --variable=c_abi_minor)" \
        "differs from the header's $abi_major.$abi_minor" >&2
    exit 1
fi

# The installed library resolves before the build tree's copy.
export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# A sanitized library needs its runtime loaded before libc. An unsanitized
# consumer of that library otherwise stops at process start. The preload
# applies only to those consumers. The compiler itself is not instrumented,
# and a leak detector would report the compiler's own allocations.
libso=$(find "$libdir" -name 'libgpr_optim.so' -print | head -n 1)
asan_preload=
if [ -n "$libso" ] && ldd "$libso" | grep -q 'libasan\.so'; then
    asan_rt=$($cc -print-file-name=libasan.so)
    if [ -f "$asan_rt" ]; then
        asan_preload=$asan_rt
    fi
fi
run_sanitized() {
    if [ -n "$asan_preload" ]; then
        LD_PRELOAD="$asan_preload${LD_PRELOAD:+:$LD_PRELOAD}" "$@"
    else
        "$@"
    fi
}
version=$(pkgc --modversion)

# pkg-config flags are split on spaces; the staging path has none.
# shellcheck disable=SC2086
$cc -std=c99 -Wall -Wextra -Wpedantic -Werror $cflags \
    "$src/examples/capi_neb_muller_brown.c" $libs -lm \
    -Wl,-rpath,"$libdir" -o "$out/capi_neb_muller_brown"
run_sanitized "$out/capi_neb_muller_brown" >"$out/capi_neb_muller_brown.log"
head -n 1 "$out/capi_neb_muller_brown.log"
if ! head -n 1 "$out/capi_neb_muller_brown.log" | grep -q "^gpr_optim $version,"; then
    echo "C example: expected gpr_optim $version" >&2
    exit 1
fi
grep -q '^converged 1 ' "$out/capi_neb_muller_brown.log"

# The header as C++, with the ABI check the header provides.
cat >"$out/consumer.cpp" <<'EOF'
#include <gpr/capi/gpr_optim_c.h>

#include <cstdio>

int main()
{
    if (GPR_ABI_CHECK() != GPR_SUCCESS) return 1;
    gpr_neb_report_t report{};
    report.struct_size = sizeof report;
    gpr_ocineb_config_t oci = gpr_ocineb_config_defaults();
    std::printf("%s %d\n", gpr_version(), oci.use_mmf);
    return gpr_neb_result_report(nullptr, &report) == GPR_ERR_NULL_HANDLE
               ? 0
               : 1;
}
EOF
# shellcheck disable=SC2086
$cxx -std=c++17 -Wall -Wextra -Werror $cflags "$out/consumer.cpp" $libs \
    -Wl,-rpath,"$libdir" -o "$out/consumer_cxx"
if [ "$(run_sanitized "$out/consumer_cxx")" != "$version 1" ]; then
    echo "C++ consumer: unexpected output" >&2
    exit 1
fi

# The Fortran module from the source tree against the installed library.
(
    cd "$out"
    # shellcheck disable=SC2086
    $fc "$src/fortran/gpr_optim.f90" \
        "$src/examples/fortran_neb_muller_brown.f90" $libs -lstdc++ \
        -Wl,-rpath,"$libdir" -o fortran_neb_muller_brown
)
run_sanitized "$out/fortran_neb_muller_brown" >"$out/fortran_neb_muller_brown.log"
if ! grep -q "gpr_optim $version" "$out/fortran_neb_muller_brown.log"; then
    echo "Fortran example: expected gpr_optim $version" >&2
    exit 1
fi
printf 'cinstall smoke ok: gpr_optim %s, C ABI %s.%s\n' "$version" \
    "$abi_major" "$abi_minor"
