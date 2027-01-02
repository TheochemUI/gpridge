# Scheme II training products

`gprn` and `gprd` accept `--training-product-library PATH` to select a GPU
matrix-product library, or `--training-product-library scheme2:ENGINE` to select
an in-process CPU engine, during covariance and HS-SVD training. GPU plugins
implementing the `TrainingProductApi.h` v1 C ABI include the
[GEMMul8](https://github.com/RIKEN-RCCS/GEMMul8) build in
`gpr/linalg/gemmul8` and the `rgsafemath` Q16.112 GPU plugin described under
[rgsafemath Q16.112 GPU plugin](#rgsafemath-q16112-gpu-plugin).
The same option selects the CPU engines described under
[CPU engines](#cpu-engines) with `scheme2:fp64` or `scheme2:int8`.

For Cholesky factors of order 512 or greater, the selected path uses panels of
256 columns. Native arithmetic factors each diagonal panel and solves its
border; Scheme II updates the trailing matrix. Distributed factors retain their
ScaLAPACK layout and replicate one column panel. Their solves use the selected
backend, including ScaLAPACK or Software for Linear Algebra Targeting
Exascale (SLATE). Incremental factor appends retain the backend's arithmetic.

HS-SVD uses the selected products for the projection of appended columns and
the rotation of the retained basis. Distributed basis rotation assigns output
columns to ranks and gathers their results.

Inputs and outputs use binary64 storage. GEMMul8 uses INT8 matrix products,
20 coprime moduli, and its accurate scaling mode. Modular workspace is limited
to 256 MiB; input, output, and transfer buffers require separate storage.
Buffers persist across calls. Inputs and results cross between host and device
on each call.

Small products use native arithmetic when any global dimension is below 128.
Distributed products retain the selected arithmetic on smaller local blocks.
The accurate
INT8 implementation supports inner dimensions up to 131072. A requested
library that cannot load or execute raises an error.

## Build and select

The standalone build in `gpr/linalg/gemmul8` links the GEMMul8 static library.
It reads the training ABI from the installed `rgsafemath_gram.h` or the
rgsafemath checkout selected by the GPRidge wrap.
The default GEMMul8 revision is `ce63fe92c2de14b89b364f805cd27911fcf0d668`.
CUDA builds require toolkit 12.9 or newer. The build also provides a HIP
configuration for the Heterogeneous-compute Interface for Portability (HIP)
through `GPR_GPU_BACKEND=HIP`.

The [public reproduction archive](https://doi.org/10.5281/zenodo.23776354) provides
a Slurm build script for the training product (`scripts/build_training_product_*.sbatch`). It verifies the dependency
archive, builds the library, and records its checksums. Set `GPR_REPRO_ROOT`,
`GPR_SOURCE_ROOT`, and `GPR_GPU_PREFIX` to the reproducer, GP source, and CUDA
toolkit directories before submitting that script.

For a native search, add the library to the usual input arguments:

```sh :eval no :why needs the GPU training-product library that the reproducer builds
gprn --reactant reactant.con --product product.con \
  --training-product-library build-training-product/libgpr_training_product.so
```

The initialization log identifies the selected arithmetic:

```text
[training-product] GEMMul8 revision=ce63fe92c2de14b89b364f805cd27911fcf0d668 INT8 moduli=20 fastmode=false device=0
```

The exit log records the number of device products and their total wall time.
A zero count means every product used the native path.

For reproducible searches, the reproducer's `scripts/package_native_runtime.py`
packages the library when given `--training-product-library PATH`, and its
`scripts/launch_native_campaign.py` selects it with `--training-product-gpu`.
These two scripts are not part of this repository. The campaign verifies the
packaged library, allocates a GPU, and records its hash with the device details.
The reproducer's `--dimer-training-product-gpu` option compares dimer arithmetic
from identical saved band seeds. The saved band retains its own settings and
provenance.

## Numerical and performance checks

The `tests/test_training_product` executable checks products against binary128
references. Its cases cover rectangular transposes and padded matrix views.
It also checks Cholesky factor and solve residuals. The distributed checks use
one and four ranks with different block sizes, including a last panel shorter
than 256 columns.
Setting `GPR_TRAINING_PRODUCT_LIB` requires those tests to execute the device
products. Missing libraries and device errors fail the run.

`benchmarks/bench_training_product` compares host, binary64 GPU, and Scheme II
products on shared inputs. Its CSV records each repetition and reference error.
The reproducer's training-product test job (`scripts/test_training_product_*.sbatch`) runs both programs
on an allocated GPU and keeps their source, library, and device records.

The GPU timings measure each matrix contraction. Search comparisons also require
wall time, oracle calls, and the independent saddle validator on the pinned
publication panels.

### Compare fits on retained observations

The reproducer's fit replay job (`scripts/replay_native_fit_*.sbatch`) compares two fits on
copies of the same readcon-db observations. Set `GPR_TRAINING_PRODUCT_LIB` to
the product library to select Scheme II for the candidate fit. The control
retains the recorded arithmetic. Each fit records its command and library hash.
The replay requires zero oracle calls. It also checks that the source archives
remain unchanged.

Use `--case` for a completed campaign cell, `--build` for the candidate runtime,
and `--baseline-runtime` for the control runtime. `--data` relocates the
benchmark's environment types when the cell comes from another machine.
`--band-only --warm-start` compares fits from the saved band and its kernel.

Submit the replay with a GPU allocation when selecting the product library.
The replay uses the campaign's GPU environment and records the device and CUDA
library hashes. `GPR_NATIVE_PROFILE=nsys` adds an Nsight trace to each Message
Passing Interface (MPI) rank.
The reports distinguish copies, device products, CPU work, and communication.

### Device transfers

[GDRCopy](https://github.com/NVIDIA/gdrcopy) maps device memory for CPU access.
It targets small transfers to the GPU; reads from the GPU use the slower CPU
mapping. Its hardware and driver requirements must be checked on the allocated
device.

[NVIDIA Inference Xfer Library (NIXL)](https://github.com/ai-dynamo/nixl/blob/main/docs/nixl.md)
provides asynchronous transfers between registered buffers. Using it for distributed
training requires device buffers that remain valid across panel updates,
explicit transfer completion, and ordering with matrix kernels.

The training product API accepts host matrices and returns each result to the
host. Its transfer boundary must change to keep a factor on the GPU throughout
training. Compare transports over the factorization and solve together. Keep the
matrix, rank placement, and residual checks fixed, and record peak memory.

## CPU engines

`--training-product-library scheme2:fp64` and `scheme2:int8` select an
in-process implementation of Ozaki Scheme II
([Ozaki, Uchino and Imamura, arXiv:2504.08009](https://arxiv.org/abs/2504.08009)).
A product C = alpha op(A) op(B) + beta C proceeds in four steps:

1. Row i of op(A) and column j of op(B) are scaled by powers of two and
   rounded to integers of at most `bits` bits (default 56).
   The exponent of a row depends on that row's largest magnitude only.
2. The integer operands are reduced modulo N pairwise coprime moduli and
   each residue product runs as an ordinary matrix product that is exact:
   FP64 GEMM with primes p satisfying k ((p - 1) / 2)^2 <= 2^53 (Section 3.2
   of the paper), or INT8 GEMM with INT32 accumulation and the largest
   pairwise coprime moduli up to 256 (Section 3.1).
3. The Chinese Remainder Theorem recovers the integer product exactly; the
   moduli satisfy 2 k 2^(2 bits - 2) (1 + 2^-16) < M for their product M.
4. The integer is rounded to binary64 and unscaled; alpha and beta apply
   entry by entry.

An entry of the result is a function of one row of op(A), one column of
op(B) and `bits`. It does not depend on the BLAS thread count, the blocking
of the residue products, the split of rows or columns across calls or ranks,
or the engine: FP64 and INT8 return identical bits for the same `bits`.

With a_i the largest magnitude in row i of op(A) and b_j in column j of
op(B), the rounding to integers bounds the error before the final rounding
by k a_i b_j (2^(2 - bits) + 2^(2 - 2 bits)). For `bits` 56 this is half of
the worst case k u a_i b_j of an FP64 GEMM (u = 2^-53). The bound is
normwise per row and column: entries much smaller than their row maximum
carry the error of the row maximum, as for every Ozaki scheme.

Options follow the engine name, separated by colons:

| Option | Meaning |
|---|---|
| `bits=B` | integer width of the scaled operands, 2 to 62 |
| `moduli=N` | number of moduli; the widest supported `bits` follows |
| `provider=auto\|mkl\|onednn\|builtin` | INT8 GEMM: `auto` (the default) tries MKL, then oneDNN, then the portable kernel; `mkl` is `cblas_gemm_s8u8s32`, `onednn` is `dnnl_gemm_s8s8s32`, `builtin` is the portable kernel |
| `library=PATH` | shared library of the INT8 provider |
| `threads=T` | worker threads; the default follows `--linalg-threads` |
| `provider=cuda` | INT8 tensor cores through `libgpr_scheme2_cuda.so` (see [CUDA provider](#cuda-provider)) |
| `device=D` | CUDA device of `provider=cuda`; the default is the local rank modulo the visible devices |
| `device_min=W` | `provider=cuda` runs whose products total fewer than W multiply-adds (sum of m n k) stay on the host; default 2^24 |
| `block_rows=R`, `block_cols=C` | output block of one work item; defaults 512 and 256; the residue workspace per thread is (N + 2) R C 8 bytes |

oneDNN loads at run time and need not be present at build time. MKL is
reached through `libgpr_scheme2_mkl.so`, built when `-Dmkl_libdir=DIR` names
the directory of the MKL shared libraries. The shim keeps MKL's symbols in
its own scope: `libmkl_rt` places MKL's BLAS and LAPACK in the global symbol
scope, where they would replace the routines ScaLAPACK and LAPACKE call, and
the engine refuses it. The default INT8 provider tries the MKL shim, then
oneDNN, then the portable kernel, and the startup log names the one in use:

```text
[training-product] scheme2 int8 provider=mkl libgpr_scheme2_mkl.so bits=56 moduli=16 chunk=256 log2M=125.375636
```

A loaded Scheme II CPU engine also computes products for the distributed
Cholesky factor, its extension, the inverse and Gram matrices. Triangular
solves select the exact update at 32 or more global right-hand sides.
A change in grid shape cannot change that count.

The diagonal tiles, panel solves and updates within an outer block use
fixed-order kernels. Each outer block (512 rows by default) contributes
one exact product to the remaining trailing matrix. Narrow solves use
fixed-order updates. Without a Scheme II engine the tile kernels use
aligned dense products. Compare rank counts with the same engine, tile
size and outer width. The driver reports `arithmetic=rgsafemath` for
both ScaLAPACK and SLATE builds.

Workspace per rank for one outer block of width W with R local rows and C
local columns below it is W (R + C) (8 + N s) bytes for the panel copies and
residues (s = 8 for FP64, 1 for INT8) plus T (N + 2) 512 x 256 x 8 bytes of
block residues for T threads. A standalone product (`Context::gemm`) keeps its
prepared residues under 2 GiB by working through row and column panels.

The v1 C ABI over the same engines is `libgpr_scheme2_product.so`, for
programs that load a product library by path; `GPR_SCHEME2` gives the
engine specification and `GPR_SCHEME2_THREADS` its threads.

## CUDA provider

`scheme2:int8:provider=cuda[:library=PATH]` runs the INT8 engine on an
NVIDIA GPU. Build `libgpr_scheme2_cuda.so` with `-Dscheme2_cuda=true` and
name the target architectures with `-Dscheme2_cuda_arch` (default
`80,90,120`); nvcc and cuBLAS come from the `gpu-cuda` pixi feature.

The host computes the scale exponents from the row and column maxima as
the CPU engines do. The device receives the operand values, scales them and
forms their residues with the operations of the host residue pass, multiplies
the residues of all sixteen moduli in one strided batched INT8 GEMM with
INT32 accumulation per output tile, reduces the products modulo each p and
reconstructs the integer with the limb arithmetic of the CPU reconstruction.
The reconstruction rounds with explicit round-to-nearest operations and the
library is compiled with `-fmad=false`, the device counterpart of
`-ffp-contract=off`. Every partial sum of an INT32 product is an integer of
magnitude at most 65536 x 128 x 128 = 2^30, so the product is exact for any
kernel, split-K or summation order cuBLAS chooses. The result therefore has
the bits of the CPU engines, on every GPU and at every rank and device
count; the engine tests, the exact tile kernels and the training-product
suite run the provider next to the CPU engines when it is built.

Each rank uses one device, by default its node-local rank modulo the visible
devices; ranks may share a device. A run whose products total fewer than
`device_min` multiply-adds stays on the host in an FP64 engine with the same
`bits`, which returns the same entries; launches, transfers and the
time-slicing of a device shared by several ranks would cost more than such a
product. One call moves the operand values (8
bytes per entry) and the products (8 bytes per entry) across the bus.
GEMMul8 itself is not used for this engine. Its shift for a row is derived
from the number of moduli and, in its accurate mode, from a preliminary
low-precision product of both operands, so an entry depends on the other
operand and on k, and its results differ from the CPU engines in the last
bits. The GEMMul8 library under `gpr/linalg/gemmul8` remains available
through the v1 ABI by path.

## rgsafemath Q16.112 GPU plugin

`rgsafemath` (pinned at `v0.27.1` in `subprojects/rgsafemath.wrap`) provides a
drop-in `TrainingProductApi.h` v1 plugin in
`integrations/gpridge/rgsafemath_gpr_training_product.cu` for both CUDA
(cuBLAS INT8) and HIP (hipBLAS INT8).

The plugin scales operands by powers of two, multiplies signed-byte residues
modulo `RGSAFEMATH_MODULI` pairwise coprime moduli (range `8..24`, default
`14`), and reconstructs each scaled integer product with Q16.112 Barrett39
Chinese Remainder Theorem arithmetic using at most two 112-bit sums before
applying `alpha` and `beta`. By default (`RGSAFEMATH_CS_L2=1`) it uses
Cauchy-Schwarz L2 row/column scaling; setting `RGSAFEMATH_CS_L2=0` switches to
infinity-norm scaling. Inner dimensions larger than `131068` (the largest
multiple of four keeping worst-case byte dot products inside signed 32-bit
accumulation) are automatically split across `k` blocks.

Compile the shared library from a checkout of `rgsafemath` with FP contraction
disabled:

```sh :eval no :why requires CUDA or HIP toolkit and an rgsafemath checkout
# CUDA
nvcc -O3 -std=c++17 --fmad=false -Xcompiler=-fPIC -shared \
  integrations/gpridge/rgsafemath_gpr_training_product.cu \
  -o librgsafemath_gpr_training_product.so -lcublas

# HIP
hipcc -O3 -std=c++17 -ffp-contract=off -fPIC -shared -x hip \
  integrations/gpridge/rgsafemath_gpr_training_product.cu \
  -o librgsafemath_gpr_training_product.so -lhipblas
```

Select the library through `--training-product-library`:

```sh :eval no :why requires the compiled rgsafemath GPU plugin and a GPU
RGSAFEMATH_MODULI=14 RGSAFEMATH_CS_L2=1 \
  gprn --reactant reactant.con --product product.con \
  --training-product-library /path/to/librgsafemath_gpr_training_product.so
```

At workspace teardown the plugin reports its call count, device wall time, and
active environment settings:

```text
[rgsafemath-training-product] Q16.112+CS-L2 calls=12 wall_seconds=0.042310 moduli=14 cs_l2=1
```

### Timing the host Gram product

Run `builddir/benchmarks/bench_certified_gram 16 4` on 16 physical cores.
The arguments give the largest worker budget and an even number of measured
pairs. The program doubles the budget from one up to the limit. Each row
of the output gives the observation count, feature count, worker budget,
pair number, implementation (0 for serial strided exact sums, 1 for the
library call) and elapsed nanoseconds. Each pair reverses the order of the
two implementations. The first pair warms both paths and is omitted.

Both intervals include allocating the output. The library interval also
includes packing and dispatch. Outside the interval the program checks
every output bit against the strided sum, including the zero and cancelling
rows. A mismatch stops the run. These times measure `certifiedTrainingGram`
in isolation. A search also evaluates the potential, fits the model and
moves the images. Report its elapsed time from the driver.

### Certified Gram filter and enclosed kernel exponential

The same `integrations/gpridge/` directory in `rgsafemath` provides two
companion host/device utilities tailored for GP covariance assembly:

- `rgsafemath_gram.h` and `rgsafemath_gram.hpp`: `rgsafemath_gram_filter_v1`
  reuses a `gpr_training_product_create_v1` workspace to compute certified
  nearest-even entries of `X X^T` for finite column-major `n x k` matrices
  (`1 <= k <= 131068`), writing a quiet NaN for any undecided entry and
  reporting the undecided count. GPRidge wires this optional symbol in
  `gpr/linalg/TrainingProduct.h` (`trainingProductHasCertifiedGram`,
  `tryCertifiedTrainingGram`, `certifiedTrainingGram`) and exports it from
  `libgpr_scheme2_product.so`, completing any undecided entries on the host
  with `rgsafemath::exact_gram_column`. Each column owns its reflection.
  An undecided entry in either triangle causes the pair to be evaluated.
  A copy of at most 16,384 entries runs on the calling thread. A triangle
  of at most 4,096 scalar products also stays on that thread. Neither
  choice changes the sum for an entry.
  For a full host product, GPRidge packs the rows once and assigns columns
  to its tile workers. The rgsafemath dot product uses the error bound to
  certify a rounding interval and sums the products exactly on refusal.
  When the copy would exceed the rank's workspace budget, the same kernel
  works directly on the strided input.
- `rgsafemath_kernel_exp.hpp`: `rgsm::covariance::enclosed_kernel_exp` encloses
  `exp(x)` for nonpositive binary64 kernel arguments in Q16.112 arithmetic
  without calling libm `exp`, succeeding only when both interval endpoints
  round identically.
- `rgsafemath_gpr_e2e_bench.cu` and `rgsafemath_gpr_cholesky_bench.cu`:
  standalone GPU-resident blocked Cholesky benchmarks for the `1/r` `SexpatCF`
  energy-and-force covariance matrix, combining INT8 MMA trailing updates with
  fused Q16.112 CRT recovery and explicit round-to-nearest diagonal panels.
