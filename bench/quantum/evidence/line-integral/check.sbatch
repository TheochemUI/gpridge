#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --job-name=line-integral-suite
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:20:00
set -euo pipefail
stage=${1:?Source stage}
base=$HOME/wt/gpr_optim/nocrash
prefix=$HOME/wt/gpr_optim/rtopt/.pixi/envs/default
work=$stage/build-$SLURM_JOB_ID
mkdir "$work"
cd "$work"
exec >build.log 2>&1
trap 'echo "$?" >exit-code.txt' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LD_LIBRARY_PATH=$prefix/lib:$base/build:$base/build/subprojects/rgpot/CppCore
sha256sum "$base/build/libgpr_optim.so" "$base/gpr/ml/GaussianProcessRegression.h" "$base/structures/Structures.h" >dependency-inputs.sha256
git -C "$base" rev-parse HEAD >dependency-commit.txt
c++ --version >compiler.txt
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -march=x86-64-v3 -ffunction-sections -fdata-sections -DGPR_USE_STDPAR -DUSE_HIGHWAY -DWITH_HDF5 -DUSE_RGMIN -DUSE_ANNEAL)
printf '%s\n' "${flags[@]}" >compiler-flags.txt
for name in LineIntegralNEB GPLineIntegralNEB LineIntegralGuards; do
  c++ "${flags[@]}" -I"$stage" -I"$stage/gpr/quantum" -I"$base" -I"$base/include" -I"$base/subprojects/rgmin/include" -I"$base/subprojects/anneal/include" -I"$base/subprojects/minimage/include" -I"$prefix/include" -I"$prefix/include/eigen3" "$stage/${name}Test.cpp" "$stage/gpr/quantum/PotentialPath.cpp" -Wl,--gc-sections -L"$base/build" -lgpr_optim -Wl,-rpath,"$base/build" -o "$name"
  ./$name >"$name.txt" 2>&1
  sha256sum "$stage/${name}Test.cpp" "$name" >>results.sha256
done
sha256sum "$stage/gpr/quantum/LineIntegralNEB.h" "$stage/gpr/quantum/GPLineIntegralNEB.h" "$stage/gpr/quantum/PotentialPath.cpp" >>results.sha256
sha256sum -c dependency-inputs.sha256 >dependency-unchanged.txt
