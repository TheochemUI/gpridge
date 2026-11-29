#!/bin/bash
# Library plus the Python module. Optional engines stay off so the package
# is the C API, the Fortran-linkable libgpr_optim, and gpr_optim._core.
set -euxo pipefail

# The extension has to be built and installed for the host interpreter.
# A python on PATH from the build environment would put it outside $PREFIX.
host_python="${PREFIX}/bin/python"
if [ ! -x "${host_python}" ]; then
    echo "host python is not at ${host_python}" >&2
    exit 1
fi
echo "host_python=${host_python} ($("${host_python}" -c 'import sys; print(sys.prefix)'))"
echo "PREFIX=${PREFIX}"
echo "LDFLAGS=${LDFLAGS-}"
if [ -z "${LIBCLANG_PATH:-}" ]; then
    for dir in "${BUILD_PREFIX:-}/lib" "${PREFIX}/lib"; do
        if [ -e "${dir}/libclang.so" ] || [ -e "${dir}/libclang.so.1" ]; then
            export LIBCLANG_PATH="${dir}"
            break
        fi
    done
fi
cat > native-python.ini <<EOF
[binaries]
python = '${host_python}'
python3 = '${host_python}'
EOF

# conda compilers put -Wl,-rpath,$PREFIX/lib in LDFLAGS. Meson reads that
# at configure time, which is how the extension finds libgpr_optim.
meson setup builddir \
    --native-file "${PWD}/native-python.ini" \
    --prefix="${PREFIX}" \
    --libdir=lib \
    --buildtype=release \
    --wrap-mode=default \
    -Ddefault_library=shared \
    -Dwith_python=true \
    -Dwith_tests=false \
    -Dwith_drivers=disabled \
    -Ddo_install=true \
    -Duse_hdf5=false \
    -Duse_capnp=false \
    -Duse_chemfiles=false \
    -Duse_highs=false \
    -Duse_ceres=false \
    -Duse_openblas=true \
    -Duse_openmp=false \
    -Duse_mpi=false \
    -Duse_readcon=false \
    -Duse_readcon_db=disabled \
    -Duse_anneal=disabled \
    -Duse_highway=disabled \
    -Duse_featomic=disabled \
    -Duse_stdpar=disabled \
    -Dsimd_baseline=
# A wide -O3 compile of this tree is happier with a bounded job count.
jobs="${CPU_COUNT:-4}"
if [ "${jobs}" -gt 4 ]; then
    jobs=4
fi
meson compile -C builddir -j "${jobs}"
meson install -C builddir
