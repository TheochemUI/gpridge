#!/bin/sh
# Install gpr_optim into a staging root and build the C examples, a C++
# consumer and the Fortran example against the installed gpr_optim.pc.
# The same C examples are built again with find_package(gpr_optim).
#
# Usage: smoke.sh MESON BUILDDIR SOURCEDIR
# CC, CXX and FC name the compilers (each may start with a launcher).
# smoke.sh --print-clang-sanitize-rust-flags LIBS CXX... prints the extra
# rustc arguments for a sanitized library and does not build anything.
# smoke.sh --print-gcc-rust-sanitizer-preload LIBS CXX... prints the
# LD_PRELOAD a GCC-sanitized Rust consumer needs, or a blank line.
set -eu

# Sets launcher, compiler and flags from a compiler command such as
# 'ccache gcc -m64'. Meson hands CC over that way. The shell compiles below
# run the whole command, but CMake takes the launcher and the compiler
# apart, and a launcher has no installation prefix to search.
split_compiler() {
    launcher=
    compiler=
    flags=
    for word in $1; do
        if [ -n "$compiler" ]; then
            flags=${flags:+$flags }$word
            continue
        fi
        case ${word##*/} in
        ccache | sccache | distcc | icecc)
            launcher=${launcher:+$launcher;}$word
            ;;
        *)
            compiler=$word
            ;;
        esac
    done
    if [ -z "$compiler" ]; then
        echo "no compiler after the launcher in '$1'" >&2
        exit 1
    fi
}

# Extra rustc -C arguments that close clang's C++ UBSan vptr symbols.
# $1 is the pkg-config Libs line. The remaining arguments are the CXX
# command, which may start with a launcher. Prints nothing when Libs is
# not sanitized or the driver is not clang: gcc rejects
# -fsanitize-link-c++-runtime, and libubsan already defines the symbol.
# The linker is the compiler word, so a multi-word CXX is not passed to
# rustc as a single -C linker= value.
clang_sanitize_rust_flags() {
    _libs=$1
    shift
    case "$_libs" in
        *sanitize*) ;;
        *) return 0 ;;
    esac
    _saved_launcher=${launcher-}
    _saved_compiler=${compiler-}
    _saved_flags=${flags-}
    split_compiler "$*"
    case ${compiler##*/} in
        clang*)
            printf '%s\n' "-C linker=$compiler"
            # shellcheck disable=SC2086
            for word in $flags; do
                printf '%s\n' "-C link-arg=$word"
            done
            printf '%s\n' "-C link-arg=-fsanitize-link-c++-runtime"
            printf '%s\n' "-C link-arg=-lstdc++"
            ;;
    esac
    launcher=$_saved_launcher
    compiler=$_saved_compiler
    flags=$_saved_flags
}

# LD_PRELOAD for a GCC-sanitized library. rustc treats -fsanitize= as a
# request to statically link compiler-rt, and that second runtime aborts
# beside the libasan.so the library already NEEDs. Preloading GCC's shared
# runtime makes it the first library, which ASan requires. Clang's shared
# libraries leave the sanitizer symbols undefined, so rustc's own runtime
# closes them and this prints nothing.
gcc_rust_sanitizer_preload() {
    _libs=$1
    shift
    case $_libs in
        *sanitize*) ;;
        *) return 0 ;;
    esac
    _saved_launcher=${launcher-}
    _saved_compiler=${compiler-}
    _saved_flags=${flags-}
    split_compiler "$*"
    case ${compiler##*/} in
        clang*) ;;
        *)
            _asan=$(${compiler} -print-file-name=libasan.so 2>/dev/null || true)
            case $_asan in
                /*) printf '%s' "$_asan" ;;
            esac
            case $_libs in
                *undefined*)
                    _ubsan=$(${compiler} -print-file-name=libubsan.so 2>/dev/null || true)
                    case $_ubsan in
                        /*) printf ':%s' "$_ubsan" ;;
                    esac
                    ;;
            esac
            ;;
    esac
    launcher=$_saved_launcher
    compiler=$_saved_compiler
    flags=$_saved_flags
}

if [ "${1:-}" = "--print-clang-sanitize-rust-flags" ]; then
    _libs=${2:-}
    shift 2
    launcher=
    compiler=
    flags=
    clang_sanitize_rust_flags "$_libs" "$@"
    exit 0
fi

if [ "${1:-}" = "--print-gcc-rust-sanitizer-preload" ]; then
    _libs=${2:-}
    shift 2
    gcc_rust_sanitizer_preload "$_libs" "$@"
    printf '\n'
    exit 0
fi

meson=$1
build=$(CDPATH= cd -- "$2" && pwd)
src=$(CDPATH= cd -- "$3" && pwd)
cxx=${CXX:-c++}
fc=${FC:-gfortran}

# g++ -print-file-name=libstdc++.so.6, when the configure step recorded
# one. On EESSI that path is the compat prefix, and the directory also
# holds libc.so.6. This script runs host programs through /usr/bin/env
# (meson, and the #!/usr/bin/env python3 layout checks). Those programs
# load the compat libc and stop on GLIBC_PRIVATE
# __tunable_is_initialized. The directory is applied only while launching
# a built example, and only when that example's RPATH does not already
# name the toolchain's libstdc++.
compiler_runtime=${GPR_COMPILER_RUNTIME_DIR:-}

rpath_dirs() {
    readelf -d "$1" 2>/dev/null |
        sed -n 's/.*(R\(UN\)\{0,1\}PATH).*\[\(.*\)\]/\2/p' | tr ':' ' '
}

origin_dir() {
    case $1 in
    '$ORIGIN')
        printf '%s\n' "$2"
        ;;
    '$ORIGIN'/*)
        rest=$1
        rest=${rest#\$ORIGIN/}
        printf '%s/%s\n' "$2" "$rest"
        ;;
    '${ORIGIN}')
        printf '%s\n' "$2"
        ;;
    '${ORIGIN}'/*)
        rest=$1
        rest=${rest#\$\{ORIGIN\}/}
        printf '%s/%s\n' "$2" "$rest"
        ;;
    /*)
        printf '%s\n' "$1"
        ;;
    *)
        return 1
        ;;
    esac
}

max_glibc_from_strings() {
    file=$1
    strings "$file" 2>/dev/null |
        grep -o 'GLIBC_[0-9][0-9.]*' |
        sed 's/^GLIBC_//' |
        sort -V | tail -n 1
}

max_glibc_from_files() {
    max=
    for file in "$@"; do
        [ -f "$file" ] || continue
        floor=$(max_glibc_from_strings "$file" || true)
        [ -n "$floor" ] || continue
        if [ -z "$max" ] || version_gt "$floor" "$max"; then
            max=$floor
        fi
    done
    printf '%s\n' "$max"
}

glibc_floor_from_dir() {
    dir=$1
    max_glibc_from_files \
        "$dir/libc.so.6" \
        "$dir/libc.so" \
        "$dir/libpthread.so.0" \
        "$dir/libpthread.so" \
        "$dir/libm.so.6" \
        "$dir/libm.so" \
        "$dir/libdl.so.2" \
        "$dir/libdl.so"
}

version_gt() {
    [ "$1" = "$2" ] && return 1
    [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -n 1)" = "$1" ]
}

toolchain_libstdcxx_on_rpath() {
    binary=$1
    [ -n "$compiler_runtime" ] || return 1
    [ -e "$compiler_runtime/libstdc++.so.6" ] || return 1
    want=$(stat -c '%d:%i' "$compiler_runtime/libstdc++.so.6" 2>/dev/null) || return 1
    origin=$(CDPATH= cd -- "$(dirname "$binary")" && pwd)
    for entry in $(rpath_dirs "$binary"); do
        dir=$(origin_dir "$entry" "$origin") || continue
        [ -e "$dir/libstdc++.so.6" ] || continue
        got=$(stat -c '%d:%i' "$dir/libstdc++.so.6" 2>/dev/null) || continue
        [ "$got" = "$want" ] && return 0
    done
    return 1
}

run_built() {
    binary=$1
    shift
    if [ -n "$compiler_runtime" ] && ! toolchain_libstdcxx_on_rpath "$binary"; then
        LD_LIBRARY_PATH="$compiler_runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            "$binary" "$@"
    else
        "$binary" "$@"
    fi
}

# Clean staging and consumer roots prevent cached compiler settings or
# libraries from a different configuration from entering this install.
stage=$build/cinstall-root
out=$build/cinstall-out
rm -rf "$stage" "$out"
mkdir -p "$stage" "$out"
"$meson" install -C "$build" --no-rebuild --quiet --destdir "$stage"

# Optional engines are staged only when the build produced them.
# liblammps_engine.so is absent when use_lammps is auto and that target
# was never built. engines/<name>/ products follow the same rule.
stage_matches_build() {
    built=$1
    name=$(basename "$built")
    staged=$(find "$stage" -name "$name" -print -quit)
    if [ -f "$built" ]; then
        if [ -z "$staged" ]; then
            echo "built $name was not installed" >&2
            exit 1
        fi
    elif [ -n "$staged" ]; then
        echo "installed $name but it was not built" >&2
        exit 1
    fi
}
stage_matches_build "$build/liblammps_engine.so"
stage_matches_build "$build/libcpmd_engine.so"
stage_matches_build "$build/libcp2k_engine.so"
stage_matches_build "$build/subprojects/rgpot/engines/rgpot-lj"
engines_build=$build/subprojects/rgpot/engines
if [ -d "$engines_build" ]; then
    # No pipe: stage_matches_build exits the script, and a pipe would
    # swallow that status.
    for built in $(find "$engines_build" -type d -name '*.p' -prune -o -type f -name '*.so' -print); do
        stage_matches_build "$built"
    done
fi

pc=$(find "$stage" -name gpr_optim.pc -print | head -n 1)
if [ -z "$pc" ]; then
    echo "gpr_optim.pc was not installed under $stage" >&2
    exit 1
fi
pcdir=$(dirname "$pc")
# A consumer of a moved install passes --define-prefix, so the staged file
# has to resolve under it on this host's libdir layout.
pkgc() {
    PKG_CONFIG_PATH=$pcdir pkg-config --define-prefix "$@" gpr_optim
}
cflags=$(pkgc --cflags)
libs=$(pkgc --libs)
libdir=$(pkgc --variable=libdir)
includedir=$(pkgc --variable=includedir)

# pkg-config must not point a consumer at the uninstalled sources.
# The staged prefix lives under the build tree, which may itself sit
# inside the checkout, and a toolchain prefix (Eigen) may too. Those are
# not the library sources. The wrap checkout under subprojects/ is.
reject_source_include() {
    for flag in $1; do
        case $flag in
        -I*)
            dir=${flag#-I}
            case $dir in
            "$build" | "$build"/*) continue ;;
            esac
            case $dir in
            "$src" | \
                "$src"/include | "$src"/include/* | \
                "$src"/gpr | "$src"/gpr/* | \
                "$src"/subprojects | "$src"/subprojects/* | \
                "$src"/fortran | "$src"/fortran/* | \
                "$src"/python | "$src"/python/*)
                echo "include path is the source tree: $flag" >&2
                exit 1
                ;;
            esac
            ;;
        esac
    done
}
reject_source_include "$cflags"

header=$includedir/gpr/capi/gpr_optim_c.h
if [ ! -f "$header" ]; then
    echo "pkg-config includedir has no gpr/capi/gpr_optim_c.h: $header" >&2
    exit 1
fi
if ! cmp "$header" "$src/gpr/capi/gpr_optim_c.h"; then
    echo "the installed header differs from the source" >&2
    exit 1
fi
if [ ! -f "$includedir/gpr_optim/GPNEB.h" ]; then
    echo "installed prefix has no gpr_optim/GPNEB.h" >&2
    exit 1
fi
if [ ! -f "$includedir/gpr/neb/GPNEB.h" ]; then
    echo "installed prefix has no gpr/neb/GPNEB.h" >&2
    exit 1
fi
if [ ! -f "$includedir/gpr_optim/DerivativeProvider.h" ]; then
    echo "installed prefix has no gpr_optim/DerivativeProvider.h" >&2
    exit 1
fi
if [ ! -f "$includedir/gpr/derivatives/DerivativeProvider.h" ]; then
    echo "installed prefix has no gpr/derivatives/DerivativeProvider.h" >&2
    exit 1
fi
if [ ! -f "$includedir/gpr/bo/BayesianQuadrature.h" ] ||
   [ ! -f "$includedir/gpr/bo/BayesianQuadratureMoments.h" ]; then
    echo "installed prefix has no Bayesian quadrature public headers" >&2
    exit 1
fi
# The library compiles against subprojects/anneal/include/anneal-core.h.
# Install copies the build output subprojects/anneal/anneal-core.h, and
# the staged header has to be that same file.
anneal_header=$src/subprojects/anneal/include/anneal-core.h
if [ -d "$build/subprojects/anneal" ] && [ -f "$anneal_header" ]; then
    if [ ! -f "$includedir/anneal-core.h" ]; then
        echo "installed prefix has no anneal-core.h; the header is $anneal_header" >&2
        exit 1
    fi
    if ! cmp -s "$includedir/anneal-core.h" "$anneal_header"; then
        echo "installed anneal-core.h differs from include/anneal-core.h" >&2
        exit 1
    fi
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

# A staged install drops the run paths of the build tree, and the staged
# libraries depend on libraries outside the stage (a pip-installed torch
# lives under site-packages). A consumer of the stage names those
# directories itself: -rpath-link for the link, since a conda linker is a
# cross linker and does not read LD_LIBRARY_PATH for it, and
# LD_LIBRARY_PATH for the run. They are the absolute run paths the build
# tree's own libraries carry. The paths have no spaces.
rpath_link=
consumer_glibc_floor=
consumer_link_libs=
for staged_lib in "$libdir"/*.so "$libdir"/*.so.*; do
    [ -e "$staged_lib" ] || continue
    consumer_link_libs="$consumer_link_libs $staged_lib"
done
# Cover the install-consumer link contract: every staged shared object that
# can be pulled in at link time, not only gpr_optim itself.
# shellcheck disable=SC2086
consumer_glibc_floor=$(max_glibc_from_files $consumer_link_libs || true)
if [ -z "$consumer_glibc_floor" ] && [ -f "$build/libgpr_optim.a" ]; then
    consumer_glibc_floor=$(max_glibc_from_strings "$build/libgpr_optim.a" || true)
fi
if [ -z "$consumer_glibc_floor" ] && [ -f "$build/libgpr_optim.so" ]; then
    consumer_glibc_floor=$(max_glibc_from_strings "$build/libgpr_optim.so" || true)
fi
rpath_link_glibc_floor=
rpath_link_glibc_dir=
for lib in \
    "$build"/libgpr_optim.so \
    "$build"/librgpot.so* \
    "$build"/subprojects/readcon-core*/libreadcon_core.so \
    "$build"/subprojects/readcon-db*/libreadcon_db.so; do
    [ -f "$lib" ] || continue
    for dir in $(readelf -d "$lib" 2>/dev/null |
        sed -n 's/.*(R\(UN\)\{0,1\}PATH).*\[\(.*\)\]/\2/p' | tr ':' ' '); do
        case $dir in
        /*)
            [ -d "$dir" ] || continue
            dir_glibc_floor=
            dir_glibc_floor=$(glibc_floor_from_dir "$dir" || true)
            if [ -n "$consumer_glibc_floor" ] && [ -n "$dir_glibc_floor" ] &&
                version_gt "$consumer_glibc_floor" "$dir_glibc_floor"; then
                # A too-old sysroot/compat glibc directory on -rpath-link
                # forces the consumer link to fail against staged shared
                # objects built for a newer host glibc. Let ld resolve glibc
                # from the host.
                continue
            fi
            case " $rpath_link " in
            *" -Wl,-rpath-link,$dir "*) ;;
            *)
                rpath_link="$rpath_link -Wl,-rpath-link,$dir"
                # A directory that ships libc.so.6 is often an EESSI/conda
                # compat prefix. Keep it off LD_LIBRARY_PATH so host
                # /usr/bin/env does not resolve that libc.
                if [ ! -f "$dir/libc.so.6" ]; then
                    LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$dir"
                elif [ -n "$dir_glibc_floor" ]; then
                    rpath_link_glibc_floor=$dir_glibc_floor
                    rpath_link_glibc_dir=$dir
                fi
                ;;
            esac
            ;;
        esac
    done
done
if [ -n "$consumer_glibc_floor" ] && [ -n "$rpath_link_glibc_floor" ] &&
    version_gt "$consumer_glibc_floor" "$rpath_link_glibc_floor"; then
    echo "consumer-linked shared objects require glibc >= $consumer_glibc_floor," \
        "but rpath-link libc from $rpath_link_glibc_dir only provides $rpath_link_glibc_floor" >&2
    exit 1
fi
version=$(pkgc --modversion)

# pkg-config flags are split on spaces; the staging path has none.
# The library is C++. Built with clang and -fsanitize=undefined, it needs
# the C++ part of the UBSan runtime, which the C driver does not link, so
# the C example is compiled as C and linked with the C++ driver.
# shellcheck disable=SC2086
$cxx -x c -std=c99 -Wall -Wextra -Wpedantic -Werror $cflags \
    "$src/examples/capi_neb_muller_brown.c" $libs -lm $rpath_link \
    -Wl,-rpath,"$libdir" -o "$out/capi_neb_muller_brown"
run_built "$out/capi_neb_muller_brown" >"$out/capi_neb_muller_brown.log"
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
$cxx -std=c++17 -Wall -Wextra -Werror $cflags "$out/consumer.cpp" $libs $rpath_link \
    -Wl,-rpath,"$libdir" -o "$out/consumer_cxx"
if [ "$(run_built "$out/consumer_cxx")" != "$version 1" ]; then
    echo "C++ consumer: unexpected output" >&2
    exit 1
fi

# The installed C++ headers include <minimage.h> and <Eigen/Dense>. The
# Eigen wrap ships its headers at ${includedir}/eigen3, and gpr_optim.pc
# names that directory. A system Eigen is the fallback when this prefix
# did not ship one. minimage itself comes only from gpr_optim.pc
# (Requires, or -I${includedir} plus -lminimage).
eigen_cflags=
# Meson builds the test environment itself, so CONDA_PREFIX is not
# necessarily set. The compiler named in CXX lives in that prefix. An
# EasyBuild module of Eigen names its installation in EBROOTEIGEN.
split_compiler "$cxx"
cxx_bin=$compiler
case $cxx_bin in
*/*) ;;
*)
    resolved=$(command -v "$cxx_bin" || true)
    if [ -n "$resolved" ]; then
        cxx_bin=$resolved
    fi
    ;;
esac
cxx_prefix=$(CDPATH= cd -- "$(dirname "$cxx_bin")/.." && pwd)
for candidate in \
    "$includedir/eigen3" \
    ${EIGEN_INCLUDE:+$EIGEN_INCLUDE} \
    ${EBROOTEIGEN:+$EBROOTEIGEN/include} \
    ${EBROOTEIGEN:+$EBROOTEIGEN/include/eigen3} \
    ${CONDA_PREFIX:+$CONDA_PREFIX/include/eigen3} \
    ${CONDA_PREFIX:+$CONDA_PREFIX/include} \
    "$cxx_prefix/include/eigen3" \
    "$cxx_prefix/include" \
    /usr/include/eigen3 \
    /usr/include; do
    if [ -f "$candidate/Eigen/Dense" ]; then
        case $candidate in
        "$build" | "$build"/*) ;;
        "$src" | \
            "$src"/include | "$src"/include/* | \
            "$src"/gpr | "$src"/gpr/* | \
            "$src"/subprojects | "$src"/subprojects/* | \
            "$src"/fortran | "$src"/fortran/* | \
            "$src"/python | "$src"/python/*)
            continue
            ;;
        esac
        eigen_cflags="-I$candidate"
        break
    fi
done
if [ -z "$eigen_cflags" ]; then
    echo "installed prefix and system search have no Eigen/Dense" >&2
    exit 1
fi
reject_source_include "$eigen_cflags"
# shellcheck disable=SC2086
$cxx -std=c++17 -Wall -Wextra -Werror $cflags $eigen_cflags \
    "$src/tests/cinstall/minimage_consumer.cpp" $libs $rpath_link \
    -Wl,-rpath,"$libdir" -o "$out/minimage_consumer"
minimage_out=$(run_built "$out/minimage_consumer")
printf '%s\n' "$minimage_out"
case $minimage_out in
*" 1") ;;
*)
    echo "C++ minimage consumer: unexpected output: $minimage_out" >&2
    exit 1
    ;;
esac

# Fortran against the installed library, with no module source and no
# source-tree include path. The binding module is exercised separately.
cat >"$out/fortran_consumer.f90" <<'EOF'
program fortran_consumer
  use, intrinsic :: iso_c_binding
  implicit none
  interface
    function gpr_version() bind(C, name='gpr_version')
      import :: c_ptr
      type(c_ptr) :: gpr_version
    end function
    function gpr_abi_check(major, minor) bind(C, name='gpr_abi_check')
      import :: c_int
      integer(c_int), value :: major, minor
      integer(c_int) :: gpr_abi_check
    end function
  end interface
  type(c_ptr) :: text
  character(kind=c_char), pointer :: bytes(:)
  integer(c_int) :: status
  status = gpr_abi_check(1_c_int, 0_c_int)
  if (status /= 0) error stop 'gpr_abi_check'
  text = gpr_version()
  call c_f_pointer(text, bytes, [1])
  if (.not. associated(bytes)) error stop 'gpr_version'
  if (bytes(1) == c_null_char) error stop 'empty version'
end program
EOF
(
    cd "$out"
    # shellcheck disable=SC2086
    $fc -std=f2018 fortran_consumer.f90 $libs -lstdc++ $rpath_link \
        -Wl,-rpath,"$libdir" -o fortran_consumer
)
run_built "$out/fortran_consumer"

# Rust against the same pkg-config link line. The declarations are the C
# API; bindgen is not required to prove the library links.
cat >"$out/consumer.rs" <<'EOF'
use std::ffi::{CStr, c_char, c_int};
use std::process::exit;

extern "C" {
    fn gpr_version() -> *const c_char;
    fn gpr_abi_check(major: c_int, minor: c_int) -> c_int;
}

fn main() {
    let status = unsafe { gpr_abi_check(1, 0) };
    if status != 0 {
        eprintln!("gpr_abi_check returned {status}");
        exit(1);
    }
    let version = unsafe { CStr::from_ptr(gpr_version()) };
    println!("{}", version.to_str().expect("version is utf-8"));
}
EOF
if command -v rustc >/dev/null 2>&1; then
    # Know which driver CXX names before deciding which sanitizer flags
    # rustc may see. The CMake block below splits CC on its own.
    split_compiler "$cxx"
    rust_link=
    for flag in $libs -Wl,-rpath,"$libdir" $rpath_link; do
        case $flag in
            -fsanitize=*)
                # GCC's sanitized library already NEEDs libasan.so. Giving
                # rustc -fsanitize= makes it statically link compiler-rt,
                # and the two runtimes abort. Clang leaves those symbols
                # undefined, so the flag belongs on the rustc link.
                case ${compiler##*/} in
                    clang*) rust_link="$rust_link -C link-arg=$flag" ;;
                esac
                ;;
            *)
                rust_link="$rust_link -C link-arg=$flag"
                ;;
        esac
    done
    # A sanitized C++ library references the C++ UBSan vptr symbols.
    # rustc's default linker does not pull that runtime in. The extra
    # arguments are clang-only and use the compiler word of CXX.
    # shellcheck disable=SC2086
    extra=$(clang_sanitize_rust_flags "$libs" $cxx)
    for flag in $extra; do
        rust_link="$rust_link $flag"
    done
    # shellcheck disable=SC2086
    rustc --edition 2021 $rust_link -o "$out/rust_consumer" "$out/consumer.rs"
    # shellcheck disable=SC2086
    preload=$(gcc_rust_sanitizer_preload "$libs" $cxx)
    if [ -n "$preload" ]; then
        got=$(LD_PRELOAD=$preload run_built "$out/rust_consumer")
    else
        got=$(run_built "$out/rust_consumer")
    fi
    if [ "$got" != "$version" ]; then
        echo "Rust consumer: expected gpr_optim $version" >&2
        exit 1
    fi
else
    echo "rustc not found; skipping Rust install-consumer smoke check"
fi

# The Fortran module from the source tree against the installed library.
(
    cd "$out"
    # shellcheck disable=SC2086
    $fc "$src/fortran/gpr_optim.f90" \
        "$src/examples/fortran_neb_muller_brown.f90" $libs -lstdc++ $rpath_link \
        -Wl,-rpath,"$libdir" -o fortran_neb_muller_brown
)
run_built "$out/fortran_neb_muller_brown" >"$out/fortran_neb_muller_brown.log"
if ! grep -q "gpr_optim $version" "$out/fortran_neb_muller_brown.log"; then
    echo "Fortran example: expected gpr_optim $version" >&2
    exit 1
fi
# The other C examples, linked the same way as the Muller-Brown one.
for srcfile in "$src"/examples/capi_*.c; do
    name=$(basename "$srcfile" .c)
    if [ "$name" = "capi_neb_muller_brown" ]; then
        continue
    fi
    # shellcheck disable=SC2086
    $cxx -x c -std=c99 -Wall -Wextra -Wpedantic -Werror $cflags \
        "$srcfile" $libs -lm $rpath_link \
        -Wl,-rpath,"$libdir" -o "$out/$name"
    run_built "$out/$name" >"$out/$name.log"
    head -n 1 "$out/$name.log"
done

# CMake package next to the .pc file. libdir/pkgconfig -> libdir/cmake/gpr_optim.
cmake_dir=$(CDPATH= cd -- "$(dirname "$pc")/../cmake/gpr_optim" && pwd)
if [ ! -f "$cmake_dir/gpr_optimConfig.cmake" ] ||
    [ ! -f "$cmake_dir/gpr_optimConfigVersion.cmake" ]; then
    echo "installed prefix has no CMake package under $cmake_dir" >&2
    exit 1
fi
if ! grep -q "set(gpr_optim_C_ABI_MAJOR ${abi_major})" \
    "$cmake_dir/gpr_optimConfig.cmake" ||
    ! grep -q "set(gpr_optim_C_ABI_MINOR ${abi_minor})" \
        "$cmake_dir/gpr_optimConfig.cmake"; then
    echo "gpr_optimConfig.cmake ABI differs from the header's $abi_major.$abi_minor" >&2
    exit 1
fi
cmake_src=$out/cmake-consumer
mkdir -p "$cmake_src"
cat >"$cmake_src/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.16)
project(gpr_optim_capi_examples C)
find_package(gpr_optim REQUIRED CONFIG)
file(GLOB capi_sources "$src/examples/capi_*.c")
foreach(srcfile IN LISTS capi_sources)
  get_filename_component(name "\${srcfile}" NAME_WE)
  add_executable(\${name} \${srcfile})
  target_compile_features(\${name} PRIVATE c_std_99)
  target_compile_options(\${name} PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(\${name} PRIVATE gpr_optim::gpr_optim m)
endforeach()
EOF
split_compiler "${CC:-cc}"
set -- -S "$cmake_src" -B "$out/cmake-build" \
    -Dgpr_optim_DIR="$cmake_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$compiler"
if [ -n "$launcher" ]; then
    set -- "$@" -DCMAKE_C_COMPILER_LAUNCHER="$launcher"
fi
if [ -n "$flags" ]; then
    set -- "$@" -DCMAKE_C_FLAGS="$flags"
fi
# Clang's C++ UBSan runtime flag is on the imported target. gpr_optimConfig
# carries -fsanitize-link-c++-runtime when this build's C++ compiler is
# clang, so a CMake consumer does not add it by hand. GCC rejects the flag.
cmake "$@"
if [ -n "$launcher" ] &&
    ! grep -qx "CMAKE_C_COMPILER_LAUNCHER:[A-Z]*=$launcher" \
        "$out/cmake-build/CMakeCache.txt"; then
    echo "CMake did not record the C compiler launcher '$launcher'" >&2
    exit 1
fi
cmake --build "$out/cmake-build"
for bin in "$out"/cmake-build/capi_*; do
    [ -x "$bin" ] || continue
    run_built "$bin" >"$bin.cmake.log"
    head -n 1 "$bin.cmake.log"
done
if ! head -n 1 "$out/cmake-build/capi_neb_muller_brown.cmake.log" |
    grep -q "^gpr_optim $version,"; then
    echo "CMake C example: expected gpr_optim $version" >&2
    exit 1
fi
grep -q '^converged 1 ' "$out/cmake-build/capi_neb_muller_brown.cmake.log"

# The staging root has only this host's libdir layout. The generators' own
# checks cover lib/ and lib/<triplet>/, with and without --define-prefix.
python3 "$src/scripts/gpr_optim_pc.py" --check-layouts
python3 "$src/scripts/gpr_optim_cmake.py" --check-layouts

printf 'cinstall smoke ok: gpr_optim %s, C ABI %s.%s\n' "$version" \
    "$abi_major" "$abi_minor"
