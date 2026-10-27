#!/usr/bin/env bash
#SBATCH --partition=cpu
#SBATCH --job-name=gpridge-quantum
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:15:00
set -euo pipefail
stage=${1:?Pass frozen source stage}
prefix=${2:?Pass the Pixi environment prefix}
export PATH="$prefix/bin:$PATH" LD_LIBRARY_PATH="$prefix/lib"
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig:$prefix/share/pkgconfig"
export CMAKE_PREFIX_PATH="$prefix"
export CC=x86_64-conda-linux-gnu-cc CXX=x86_64-conda-linux-gnu-c++
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work="$stage/measurement-$SLURM_JOB_ID"
mkdir "$work"
trap 'code=$?; printf "%s\n" "$code" > "$work/exit-code.txt"' EXIT
cd "$stage/source"
find gpr/quantum tests/gpr/quantum include/gpr_optim bench/quantum -type f -print0 | sort -z | xargs -0 sha256sum > "$work/source-inputs.sha256"
"$CXX" --version > "$work/compiler.txt"
meson setup "$stage/build" bench/quantum > "$work/setup.log" 2>&1
meson compile -C "$stage/build" -j 1 > "$work/compile.log" 2>&1
meson test -C "$stage/build" --no-rebuild --print-errorlogs --num-processes 1 > "$work/tests.log" 2>&1
layouts=()
for ranks in 1 2 4; do
  for threads in 1 2; do
    output="$work/r${ranks}-t${threads}.csv"
    mpirun -np "$ranks" --bind-to none "$stage/build/bench_quantum_paths" --threads "$threads" > "$output" 2> "$output.stderr"
    layouts+=("$output")
  done
done
"$stage/build/bench_quantum_paths" --compare "${layouts[@]}" > "$work/layout-comparison.txt" 2>&1
sha256sum "$stage/build/bench_quantum_paths" > "$work/executable.sha256"
sha256sum --check "$work/source-inputs.sha256" > "$work/source-unchanged.txt"
