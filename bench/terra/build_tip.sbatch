#!/bin/bash
#SBATCH --job-name=build-tip
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=14G
#SBATCH --time=4:00:00
#SBATCH --output=slurm-%j.out
set -uo pipefail
WT="${GPR_OPTIM_REPO:-}"
if [[ -z "$WT" ]]; then
  WT="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)" || exit 1
fi
PIXI_ENV_ROOT="${GPR_PIXI_ENV_ROOT:-$WT}"
SC="$PIXI_ENV_ROOT/.pixi/envs/scalapack"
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
cd "$WT" || exit 1
# Per session on purpose: this recipe begins by removing its build
# directory, so two jobs sharing one name delete each other mid-compile
# and fail with missing dependency files rather than anything that points
# at the cause. Default keeps existing invocations unchanged.
BUILD_DIR="${BUILD_DIR:-build-tip}"
# wrap-git dirs persist at their first-cloned revision; pin them to the
# wraps before configure so a wrap bump actually takes effect.
for sp in readcon-db rgpot rgmin; do
  rev=$(sed -n "s/^revision = //p" "subprojects/$sp.wrap")
  [ -n "$rev" ] || continue
  url=$(sed -n "s/^url = //p" "subprojects/$sp.wrap")
  if [ -d "subprojects/$sp/.git" ]; then
    if ! pin_commit=$(git -C "subprojects/$sp" rev-parse --verify "${rev}^{commit}" 2>/dev/null); then
      git -C "subprojects/$sp" fetch -q "$url" "$rev" || exit
      pin_commit=$(git -C "subprojects/$sp" rev-parse --verify "FETCH_HEAD^{commit}") || exit
    fi
    git -C "subprojects/$sp" checkout -q --detach "$pin_commit" || exit
  fi
done
rm -rf "$BUILD_DIR"
meson setup "$BUILD_DIR" \
  -Duse_hdf5=True -Duse_capnp=True -Ddo_install=True -Dwith_tests=True \
  -Dlinalg_backend=scalapack -Duse_highway=enabled -Duse_readcon=True \
  -Dwith_ira=True \
  -Dira_libdir="$PIXI_ENV_ROOT/subprojects/ira/lib" \
  -Dira_includedir="$PIXI_ENV_ROOT/subprojects/ira/interface" \
  -Duse_rgpot_metatomic=True -Duse_rgpot_uma=True -Duse_readcon_db=enabled \
  -Duse_rgmin=enabled \
  -Ddeterministic_reductions=True \
  -Drgpot:pure_lib=True -Drgpot:with_eigen=True -Drgpot:with_metatomic=True \
  -Dreadcon-core:with_cpp=False -Dreadcon-core:with_examples=False -Dreadcon-core:with_tests=False \
  || exit 2
meson compile -C "$BUILD_DIR" -j 8 || exit 3
SP_LIBS=$(find "$WT/$BUILD_DIR/subprojects" -name "lib*.so*" -printf "%h\n" 2>/dev/null | sort -u | tr "\n" ":")
[ -n "$SP_LIBS" ] && export LD_LIBRARY_PATH="${SP_LIBS}${LD_LIBRARY_PATH}"
IRA_STRIP="$WT/$BUILD_DIR/subprojects/ira_stripped"
if [ -f "$IRA_STRIP/libira.so" ]; then
  export LD_LIBRARY_PATH="$IRA_STRIP:${LD_LIBRARY_PATH:-}"
fi
meson test -C "$BUILD_DIR" test_atomic_dimer test_gpneb --print-errorlogs || exit 4
echo BUILD_TIP_OK
