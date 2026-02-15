
# Table of Contents

1.  [About](#org41ad504)
    1.  [Features](#orgfb2d373)
    2.  [Build](#org7ec0e27)
        1.  [Pixi](#orgcc46ad9)
        2.  [Python](#orgcb798b6)
    3.  [Running Tests](#org9799af3)
        1.  [C++](#org320dc2e)
        2.  [Python](#org29b96ef)
    4.  [Linear Algebra Backends](#orgb943a38)
    5.  [Documentation](#orgd0efab9)
2.  [Citation](#org0fe3d67)
3.  [Contributing](#org20b4547)
4.  [License](#org4962df1)


<a id="org41ad504"></a>

# About

-   A C++ library (with Python bindings) implementing Gaussian Process Regression
    (GPR) algorithms for saddle point searches on potential energy surfaces
-   Port of the original MATLAB GPR-dimer, with pluggable linear algebra backends
    for portable CPU and GPU execution
-   [![img](https://github.com/TheochemUI/gpr_optim/actions/workflows/c-cpp.yml/badge.svg)](https://github.com/TheochemUI/gpr_optim/actions/workflows/c-cpp.yml)
    [![img](https://github.com/TheochemUI/gpr_optim/actions/workflows/docbuilder.yml/badge.svg)](https://github.com/TheochemUI/gpr_optim/actions/workflows/docbuilder.yml)


<a id="orgfb2d373"></a>

## Features

-   GPR-accelerated dimer method for saddle point searches
-   Pluggable linear algebra backends (Eigen, OpenBLAS, KokkosKernels, cuSOLVER,
    C++17 parallel STL)
-   Python bindings via [nanobind](https://github.com/wjakob/nanobind) with
    [ASE](https://wiki.fysik.dtu.dk/ase/) calculator integration
-   HDF5 output via [HighFive](https://github.com/BlueBrain/HighFive)
-   Serialization via [Cap'n Proto](https://capnproto.org/)


<a id="org7ec0e27"></a>

## Build


<a id="orgcc46ad9"></a>

### Pixi

    pixi shell
    meson setup builddir
    meson compile -C builddir

A release build:

    meson setup builddir --buildtype=release --optimization=3


<a id="orgcb798b6"></a>

### Python

    pip install gpr_optim

Or from source:

    pixi run -e python build


<a id="org9799af3"></a>

## Running Tests


<a id="org320dc2e"></a>

### C++

    meson setup bbdir -Dwith_tests=true --buildtype=debug
    meson test -C bbdir


<a id="org29b96ef"></a>

### Python

    pixi run -e python test


<a id="orgb943a38"></a>

## Linear Algebra Backends

The 7 hot-path linear algebra operations (Cholesky, triangular solves, inverse,
trace-product, log-determinant) are abstracted behind `gpr::linalg` free
functions so that different backends can be compared without modifying the GPR
core.  Select one at configure time:

    meson setup builddir -Dlinalg_backend=eigen      # default — Eigen (+ OpenBLAS via -Duse_openblas=true)
    meson setup builddir -Dlinalg_backend=stdpar      # direct CBLAS/LAPACKE + C++17 parallel STL (needs TBB)
    meson setup builddir -Dlinalg_backend=kokkos      # KokkosKernels — portable CPU/GPU
    meson setup builddir -Dlinalg_backend=cusolver    # cuSOLVER/cuBLAS — NVIDIA GPU

<table border="2" cellspacing="0" cellpadding="6" rules="groups" frame="hsides">


<colgroup>
<col  class="org-left" />

<col  class="org-left" />

<col  class="org-left" />
</colgroup>
<thead>
<tr>
<th scope="col" class="org-left">Backend</th>
<th scope="col" class="org-left">Header</th>
<th scope="col" class="org-left">Runtime needs</th>
</tr>
</thead>
<tbody>
<tr>
<td class="org-left"><code>eigen</code></td>
<td class="org-left"><code>EigenBackend.h</code></td>
<td class="org-left">Eigen (optionally OpenBLAS)</td>
</tr>

<tr>
<td class="org-left"><code>stdpar</code></td>
<td class="org-left"><code>StdParBackend.h</code></td>
<td class="org-left">CBLAS + LAPACKE + TBB</td>
</tr>

<tr>
<td class="org-left"><code>kokkos</code></td>
<td class="org-left"><code>KokkosBackend.h</code></td>
<td class="org-left">Kokkos + KokkosKernels</td>
</tr>

<tr>
<td class="org-left"><code>cusolver</code></td>
<td class="org-left"><code>CusolverBackend.h</code></td>
<td class="org-left">CUDA runtime + cuSOLVER</td>
</tr>
</tbody>
</table>

All backends operate on the existing `EigenMatrix` (ColMajor) data type.  GPU
backends copy data to device, compute, and copy back.


<a id="orgd0efab9"></a>

## Documentation

The API documentation uses the [doxyYoda](https://github.com/HaoZeke/doxyYoda)
theme.  The release tarball is downloaded automatically on first build:

    pixi r -e docs mkdoxydoc
    # Or build and serve
    pixi r -e docs srv_docs

Javadoc-style comments are used throughout.


<a id="org0fe3d67"></a>

# Citation

If you use this software please cite the following:

    @software{goswami2025gprdimer,
      author    = {Goswami, Rohit and Masterov, Maxim and Kamath, Satish},
      title     = {{GPR Dimer}: {G}aussian Process Regression for Saddle Point Searches},
      year      = {2025},
      url       = {https://github.com/TheochemUI/gpr_optim},
      license   = {MIT}
    }


<a id="org20b4547"></a>

# Contributing

**Do** run `pre-commit` before actually submitting pull requests!

    pipx run pre-commit run --all-files

For best results, consider installing the `git` hook as well.

    pipx run pre-commit install

See [CONTRIBUTING](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md).


<a id="org4962df1"></a>

# License

[MIT](https://opensource.org/licenses/MIT).

