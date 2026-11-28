# BinaryBuilder recipe for a future GPRidge_jll.
#
# GPRidge.jl does not run this file and does not depend on a JLL. It finds
# libgpr_optim through GPR_OPTIM_LIBRARY or pkg-config. When a JLL exists,
# the package can prefer GPRidge_jll and keep this recipe's product name
# (`libgpr_optim`).
#
# The recipe builds only the C library. The Julia sources in this package
# are not part of the tarball. Update the git revision to the commit that
# should be packaged before submitting the recipe to Yggdrasil.

using BinaryBuilder, Pkg

name = "GPRidge"
version = v"0.6.0"

sources = [
    GitSource(
        "https://github.com/TheochemUI/gpridge.git",
        "8abf555a3ffca7d25b2e8f54b86d4e6d64d17a54",
    ),
]

script = raw"""
cd ${WORKSPACE}/srcdir/gpridge
# rgmin is required. The build environment needs Rust 1.88 or newer
# and libclang, with LIBCLANG_PATH set to the directory of libclang.so.
meson setup build \
    --prefix=${prefix} \
    --buildtype=release \
    --libdir=${libdir} \
    -Dwith_tests=false \
    -Dwith_drivers=disabled \
    -Dwith_python=false \
    -Duse_hdf5=false \
    -Duse_capnp=false \
    -Duse_chemfiles=false \
    -Duse_highs=false \
    -Duse_ceres=false \
    -Duse_openblas=false \
    -Duse_openmp=false \
    -Duse_mpi=false \
    -Duse_readcon=false \
    -Duse_readcon_db=disabled \
    -Duse_anneal=disabled \
    -Duse_highway=disabled \
    -Duse_featomic=disabled \
    -Duse_stdpar=disabled \
    -Dsimd_baseline=
meson compile -C build
meson install -C build
"""

platforms = supported_platforms(; exclude=Sys.iswindows)
products = [
    LibraryProduct("libgpr_optim", :libgpr_optim),
]
dependencies = [
    Dependency("CompilerSupportLibraries_jll"),
]

build_tarballs(ARGS, name, version, sources, script, platforms, products, dependencies;
               julia_compat="1.10", preferred_gcc_version=v"10")
