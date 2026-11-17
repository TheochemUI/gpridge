#!/bin/sh
# Install gpr_optim into a staging root and build the C examples, a C++
# consumer and the Fortran example against the installed gpr_optim.pc.
# The same C examples are built again with find_package(gpr_optim).
#
# Usage: smoke.sh MESON BUILDDIR SOURCEDIR
# CXX and FC name the compilers (each may carry a wrapper).
set -eu
meson=$1
build=$(CDPATH= cd -- "$2" && pwd)
src=$(CDPATH= cd -- "$3" && pwd)
cxx=${CXX:-c++}
fc=${FC:-gfortran}

# A clean staging root, so a library left by an earlier install of a
# different configuration is not mistaken for this install.
stage=$build/cinstall-root
out=$build/cinstall-out
rm -rf "$stage"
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
for lib in "$build"/libgpr_optim.so "$build"/librgpot.so*; do
    [ -f "$lib" ] || continue
    for dir in $(readelf -d "$lib" 2>/dev/null |
        sed -n 's/.*(R\(UN\)\{0,1\}PATH).*\[\(.*\)\]/\2/p' | tr ':' ' '); do
        case $dir in
        /*)
            [ -d "$dir" ] || continue
            case " $rpath_link " in
            *" -Wl,-rpath-link,$dir "*) ;;
            *)
                rpath_link="$rpath_link -Wl,-rpath-link,$dir"
                # Host tools keep their loader and libc together.
                if [ ! -f "$dir/libc.so.6" ]; then
                    LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$dir"
                fi
                ;;
            esac
            ;;
        esac
    done
done
version=$(pkgc --modversion)

# pkg-config flags are split on spaces; the staging path has none.
# The library is C++. Built with clang and -fsanitize=undefined, it needs
# the C++ part of the UBSan runtime, which the C driver does not link, so
# the C example is compiled as C and linked with the C++ driver.
# shellcheck disable=SC2086
$cxx -x c -std=c99 -Wall -Wextra -Wpedantic -Werror $cflags \
    "$src/examples/capi_neb_muller_brown.c" $libs -lm $rpath_link \
    -Wl,-rpath,"$libdir" -o "$out/capi_neb_muller_brown"
"$out/capi_neb_muller_brown" >"$out/capi_neb_muller_brown.log"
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
if [ "$("$out/consumer_cxx")" != "$version 1" ]; then
    echo "C++ consumer: unexpected output" >&2
    exit 1
fi

# The Fortran module from the source tree against the installed library.
(
    cd "$out"
    # shellcheck disable=SC2086
    $fc "$src/fortran/gpr_optim.f90" \
        "$src/examples/fortran_neb_muller_brown.f90" $libs -lstdc++ $rpath_link \
        -Wl,-rpath,"$libdir" -o fortran_neb_muller_brown
)
"$out/fortran_neb_muller_brown" >"$out/fortran_neb_muller_brown.log"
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
    "$out/$name" >"$out/$name.log"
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
cmake -S "$cmake_src" -B "$out/cmake-build" \
    -Dgpr_optim_DIR="$cmake_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="${CC:-cc}"
cmake --build "$out/cmake-build"
for bin in "$out"/cmake-build/capi_*; do
    [ -x "$bin" ] || continue
    "$bin" >"$bin.cmake.log"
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
