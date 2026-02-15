# gpr_dimer

Port of the GPR-dimer code from Matlab to C++

# Setup

## Conda / Micromamba

``` bash
micromamba create -p $(pwd)/.tmp -c conda-forge compilers meson cmake gfortran eigen==3.4.0 pkg-config gtest
micromamba activate $(pwd)/.tmp
```

Or perhaps if this is used very often, install the environment globally.

``` bash
micromamba env create -f environment.yml
micromamba activate gprd
```

Alternatively, `pixi shell` can be used.

# Meson Usage

If for some reason no envionment manager is used, then one can manually setup
`gtests` as below.

1. Setup `gtests` (once)

``` bash
mkdir subprojects
meson wrap install gtest
```

Note that optionally, if not using `nix` or something else, `meson wrap install eigen` will also help

2. Compile (`input` is copied over at configuration)

``` bash
meson setup builddir
meson compile -C builddir
```

Recall that a release build with `meson` is via:

``` bash
meson setup builddir --buildtype=release --optimization=3
```

3. Profit

``` bash
cd builddir
./gprd
# Sample output
Final convergence obtained after 2 relaxation phases (total number of image evaluations: 7).
Elapsed time: 18.092s

8.98514 9.948 7.88447 7.64819 9.94644 7.88399


-0.000319603


0.00123983 0.0022487 0.00325383 -1.93536e-07 -0.00136041 0.000147053
```

4. Test

To run the tests, the EAM potential binary must be in the source root.

``` bash
meson setup bbdir -Dwith_tests=True --reconfigure --buildtype="debug"
ln -sf bbdir/mEAMCUH2 .
meson test -C bbdir
```


# Linear Algebra Backends

The 7 hot-path linear algebra operations (Cholesky, triangular solves, inverse,
trace-product, log-determinant) are abstracted behind `gpr::linalg` free
functions so that different backends can be compared without modifying the GPR
core.  Select one at configure time:

```bash
meson setup builddir -Dlinalg_backend=eigen      # default — Eigen (+ OpenBLAS via -Duse_openblas=true)
meson setup builddir -Dlinalg_backend=stdpar      # direct CBLAS/LAPACKE + C++17 parallel STL (needs TBB)
meson setup builddir -Dlinalg_backend=kokkos      # KokkosKernels — portable CPU/GPU
meson setup builddir -Dlinalg_backend=cusolver    # cuSOLVER/cuBLAS — NVIDIA GPU
```

| Backend    | Header                | Runtime needs              |
|------------|-----------------------|----------------------------|
| `eigen`    | `EigenBackend.h`      | Eigen (optionally OpenBLAS)|
| `stdpar`   | `StdParBackend.h`     | CBLAS + LAPACKE + TBB      |
| `kokkos`   | `KokkosBackend.h`     | Kokkos + KokkosKernels     |
| `cusolver` | `CusolverBackend.h`   | CUDA runtime + cuSOLVER    |

All backends operate on the existing `EigenMatrix` (ColMajor) data type.  GPU
backends copy data to device, compute, and copy back.

# Documentation

The documentation uses the [doxyYoda](https://github.com/HaoZeke/doxyYoda)
theme (v0.1.0).  The release tarball is downloaded automatically on first build:

```bash
# Build the docs (downloads theme + tag files on first run)
pixi r -e docs mkdoxydoc

# Or build and serve
pixi r -e docs srv_docs
```

Javadoc-style comments are used throughout.
