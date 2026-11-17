# Sourced by every eessi/pixi.toml task that needs the EESSI stack.
#
# Assumes /cvmfs/software.eessi.io is already mounted. Common setup on a
# laptop: `$CVMFSEXEC_DIR/cvmfsexec -N software.eessi.io -- bash -l` (default
# ~/cvmfsexec), then `pixi shell --manifest-path eessi/pixi.toml -e dev` inside it.
# Alternatively, on a host with native CVMFS, source this directly.
#
# Respected env vars (set in eessi/pixi.toml [activation.env]):
#   EESSI_VERSION    -- which EESSI epoch to init against (default 2025.06)
#   EESSI_TOOLCHAIN  -- which foss/* bundle to load on top (default foss/2025a)
set -e

: "${EESSI_VERSION:=2025.06}"
: "${EESSI_TOOLCHAIN:=foss/2025a}"

# EESSI archdetect picks x86_64/intel/haswell, x86_64/amd/zen2,
# aarch64/neoverse_n1, etc. based on /proc/cpuinfo. Same init script,
# different resolved subdir -- that is the reproducibility axis:
# "foss/2025a on whatever CPU I have".
. "/cvmfs/software.eessi.io/versions/${EESSI_VERSION}/init/bash"

# foss/2025a = GCC 14.2 + OpenBLAS + FFTW + OpenMPI + ScaLAPACK, coherent.
module load "${EESSI_TOOLCHAIN}"

# Pin GCCcore-14.2 siblings explicitly. Otherwise Lmod silently swaps in
# newer-tagged OpenBLAS/Eigen/HDF5 built against GCCcore-14.3 +
# llvm-compilers-20.1 (different toolchain generation). The swap warnings
# scroll past during a compile. Pinning keeps the whole stack on one
# GCCcore generation.
module load OpenBLAS/0.3.29-GCC-14.2.0
module load Eigen/3.4.0-GCCcore-14.2.0
module load HDF5/1.14.6-gompi-2025a
module load CMake/3.31.3-GCCcore-14.2.0

# EESSI's EasyBuild modules are RPATH-linked and deliberately leave
# LD_LIBRARY_PATH empty so the module system does not interfere with
# host binaries. That leaves binaries we compile OURSELVES (which do NOT
# have RPATH baked in by default) without any LD path to EESSI. Two
# consequences:
#   1. libstdc++ resolves to the compat-layer GCC 13 (no CXXABI_1.3.15).
#   2. After we splice the pixi conda env onto LD_LIBRARY_PATH (needed for
#      HighFive/libhwy), libopenblas.so.0 / libhdf5.so.* from conda shadow
#      EESSI's -- defeating the "microarch-tuned OpenBLAS" story.
#
# Fix both by PREPENDING EESSI runtime lib dirs (GCCcore + all $EBROOT*
# components that actually publish a lib/). Conda libs are appended after.
_eessi_prepend_lib() {
    local d
    for d in "$@"; do
        [ -n "$d" ] && [ -d "$d" ] && \
            export LD_LIBRARY_PATH="${d}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    done
}

# Order matters (prepended last = searched first). Put plain lib dirs
# last so they beat everything else.
_eessi_prepend_lib \
    "${EBROOTSCALAPACK:-}/lib" \
    "${EBROOTFFTW:-}/lib" \
    "${EBROOTOPENMPI:-}/lib" \
    "${EBROOTHDF5:-}/lib" \
    "${EBROOTOPENBLAS:-}/lib" \
    "${EBROOTGCCCORE}/lib64"
unset -f _eessi_prepend_lib

# CMAKE_PREFIX_PATH: EESSI install roots FIRST so find_package(HDF5),
# find_package(Eigen3), find_package(OpenBLAS) pick EESSI. HighFive is
# header-only but its CMake config does a find_package(HDF5) -- without
# this, it finds conda's HDF5 whose SONAME differs from EESSI's, and the
# built binary ends up NEEDED libhdf5.so.<conda-ABI> (defeating the
# "EESSI HDF5" story at runtime).
_eessi_cmake_prefix=""
for var in EBROOTHDF5 EBROOTOPENBLAS EBROOTEIGEN EBROOTFFTW EBROOTSCALAPACK EBROOTOPENMPI EBROOTCMAKE; do
    val="${!var:-}"
    if [ -n "$val" ] && [ -d "$val" ]; then
        _eessi_cmake_prefix="${_eessi_cmake_prefix:+${_eessi_cmake_prefix}:}${val}"
    fi
done
export CMAKE_PREFIX_PATH="${_eessi_cmake_prefix}${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
unset _eessi_cmake_prefix

# Splice the pixi conda env AFTER EESSI so the shame list (HighFive,
# libhwy, gtest, google-benchmark, capnproto, chemfiles) is reachable
# without overriding EESSI's compiler / BLAS / HDF5.
#
# PKG_CONFIG_PATH is appended (EESSI's modules prepended theirs already).
# LD_LIBRARY_PATH is appended (EESSI lib dirs lead after the prepends above).
# CMAKE_PREFIX_PATH is appended -- EESSI prefixes added just above.
if [ -n "${CONDA_PREFIX:-}" ]; then
    export PKG_CONFIG_PATH="${PKG_CONFIG_PATH:+${PKG_CONFIG_PATH}:}${CONDA_PREFIX}/lib/pkgconfig:${CONDA_PREFIX}/share/pkgconfig"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:${CONDA_PREFIX}/lib"
    export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH}:${CONDA_PREFIX}"
fi
