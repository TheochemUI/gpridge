#!/bin/bash
#SBATCH --job-name=gate-53b5
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=build-gate-53b5-%j.out
set -uo pipefail
# Slurm spools the batch file; the submission directory identifies its checkout.
SRC="$(git -C "${GPRIDGE_ROOT:-${SLURM_SUBMIT_DIR:-$(dirname "$0")}}" rev-parse --show-toplevel)" || exit 2
# GPRIDGE_WORKTREE_ROOT defaults to a repository-local worktree directory.
WT="${GPRIDGE_WORKTREE_ROOT:-$SRC/.worktrees}/gate-53b5"
SC="$SRC/.pixi/envs/scalapack"
SHIM=$WT/.compiler-shims
mkdir -p "$SHIM"
ln -sfn "$SC/bin/x86_64-conda-linux-gnu-cc" "$SHIM/cc"
ln -sfn "$SC/bin/x86_64-conda-linux-gnu-cc" "$SHIM/gcc"
ln -sfn "$SC/bin/x86_64-conda-linux-gnu-c++" "$SHIM/c++"
ln -sfn "$SC/bin/x86_64-conda-linux-gnu-c++" "$SHIM/g++"
ln -sfn "$SC/bin/x86_64-conda-linux-gnu-gfortran" "$SHIM/gfortran"
export PATH="$SHIM:$SC/bin:/usr/bin:/usr/local/bin"
export CC=cc CXX=c++ FC=gfortran
export PKG_CONFIG_PATH="$SC/lib/pkgconfig:$SC/share/pkgconfig"
export CMAKE_PREFIX_PATH="$SC"
export LD_LIBRARY_PATH="$SC/lib:$SC/lib/python3.12/site-packages/torch/lib"
# Required for this pixi prefix. Its HDF5 headers and the library that
# gets loaded can disagree, and H5check_version then aborts.
export HDF5_DISABLE_VERSION_CHECK=2
export MPICC=$SC/bin/mpicc MPICXX=$SC/bin/mpicxx
export LDFLAGS="-L$SC/lib -lgfortran -Wl,--enable-new-dtags"
cd "$WT"
BUILD_DIR="${BUILD_DIR:-build-gate}"
# Copied ninja files still name the uma-tip prefix; reconfigure in place.
meson setup --reconfigure "$BUILD_DIR" \
  -Duse_hdf5=True -Duse_capnp=True -Ddo_install=True -Dwith_tests=True \
  -Dlinalg_backend=scalapack -Duse_highway=enabled -Duse_readcon=True \
  -Dira_libdir="$WT/subprojects/ira/lib" \
  -Dira_includedir="$WT/subprojects/ira/interface" \
  -Duse_rgpot_metatomic=True -Duse_rgpot_uma=True -Duse_readcon_db=enabled \
  -Ddeterministic_reductions=True \
  -Duse_rgmin=enabled \
  -Drgpot:pure_lib=True -Drgpot:with_eigen=True -Drgpot:with_metatomic=True \
  -Dreadcon-core:with_cpp=False -Dreadcon-core:with_examples=False \
  -Dreadcon-core:with_tests=False \
  || meson setup --wipe "$BUILD_DIR" \
    -Duse_hdf5=True -Duse_capnp=True -Ddo_install=True -Dwith_tests=True \
    -Dlinalg_backend=scalapack -Duse_highway=enabled -Duse_readcon=True \
    -Dira_libdir="$WT/subprojects/ira/lib" \
    -Dira_includedir="$WT/subprojects/ira/interface" \
    -Duse_rgpot_metatomic=True -Duse_rgpot_uma=True -Duse_readcon_db=enabled \
    -Ddeterministic_reductions=True \
    -Duse_rgmin=enabled \
    -Drgpot:pure_lib=True -Drgpot:with_eigen=True -Drgpot:with_metatomic=True \
    -Dreadcon-core:with_cpp=False -Dreadcon-core:with_examples=False \
    -Dreadcon-core:with_tests=False \
    || exit 2
meson compile -C "$BUILD_DIR" -j 8 \
  test_gpr test_gpr_mean_potential test_band_relaxation_engine test_gpneb \
  || exit 3
SP_LIBS=$(find "$WT/$BUILD_DIR/subprojects" -name "lib*.so*" -printf "%h\n" 2>/dev/null | sort -u | tr "\n" ":")
[ -n "$SP_LIBS" ] && export LD_LIBRARY_PATH="${SP_LIBS}${LD_LIBRARY_PATH}"
IRA_STRIP="$WT/$BUILD_DIR/subprojects/ira_stripped"
if [ -f "$IRA_STRIP/libira.so" ]; then
  export LD_LIBRARY_PATH="$IRA_STRIP:${LD_LIBRARY_PATH:-}"
fi
"$BUILD_DIR/tests/test_gpr" \
  --gtest_filter='*tryGateEnergy*:*calculatePotentialBatch*:*calculateVarianceBatch*:*factorEpoch*'
gpr_rc=$?
"$BUILD_DIR/tests/test_gpr_mean_potential"
mean_rc=$?
"$BUILD_DIR/tests/test_band_relaxation_engine"
eng_rc=$?
"$BUILD_DIR/tests/test_gpneb" \
  --gtest_filter='*RefitCadenceAndSurfaceEpoch*'
sess_rc=$?
echo "rc gpr=$gpr_rc mean=$mean_rc engine=$eng_rc session=$sess_rc"
test "$gpr_rc" -eq 0 && test "$mean_rc" -eq 0 && test "$eng_rc" -eq 0 && test "$sess_rc" -eq 0
exit $?
