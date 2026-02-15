
# Table of Contents

1.  [About](#orgc8c1521)
    1.  [Features](#org5dae002)
    2.  [Build](#org0f5425a)
        1.  [Pixi](#org26c9448)
        2.  [Python](#org4c945fa)
    3.  [Running Tests](#orgca6da24)
        1.  [C++](#org69e338b)
        2.  [Python](#org353f631)
    4.  [Linear Algebra Backends](#org506a6dd)
    5.  [Documentation](#orgc0bb827)
2.  [Citation](#org0c2aed9)
3.  [Contributing](#org7276d3f)
4.  [License](#orgb56bbec)


<a id="orgc8c1521"></a>

# About

-   A C++ library (with Python bindings) implementing Gaussian Process Regression
    (GPR) algorithms for saddle point searches on potential energy surfaces
-   Port of the original MATLAB GPR-dimer, with pluggable linear algebra backends
    for portable CPU and GPU execution
-   [![img](https://github.com/TheochemUI/gpr_optim/actions/workflows/c-cpp.yml/badge.svg)](https://github.com/TheochemUI/gpr_optim/actions/workflows/c-cpp.yml)
    [![img](https://github.com/TheochemUI/gpr_optim/actions/workflows/docbuilder.yml/badge.svg)](https://github.com/TheochemUI/gpr_optim/actions/workflows/docbuilder.yml)


<a id="org5dae002"></a>

## Features

-   GPR-accelerated dimer method for saddle point searches
-   Pluggable linear algebra backends (Eigen, OpenBLAS, KokkosKernels, cuSOLVER,
    C++17 parallel STL)
-   Python bindings via [nanobind](https://github.com/wjakob/nanobind) with
    [ASE](https://wiki.fysik.dtu.dk/ase/) calculator integration
-   HDF5 output via [HighFive](https://github.com/BlueBrain/HighFive)
-   Serialization via [Cap'n Proto](https://capnproto.org/)


<a id="org0f5425a"></a>

## Build


<a id="org26c9448"></a>

### Pixi

    pixi shell
    meson setup builddir
    meson compile -C builddir

A release build:

    meson setup builddir --buildtype=release --optimization=3


<a id="org4c945fa"></a>

### Python

    pip install gpr_optim

Or from source:

    pixi run -e python build


<a id="orgca6da24"></a>

## Running Tests


<a id="org69e338b"></a>

### C++

    meson setup bbdir -Dwith_tests=true --buildtype=debug
    meson test -C bbdir


<a id="org353f631"></a>

### Python

    pixi run -e python test


<a id="org506a6dd"></a>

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


<a id="orgc0bb827"></a>

## Documentation

The API documentation uses the [doxyYoda](https://github.com/HaoZeke/doxyYoda)
theme.  The release tarball is downloaded automatically on first build:

    pixi r -e docs mkdoxydoc
    # Or build and serve
    pixi r -e docs srv_docs

Javadoc-style comments are used throughout.


<a id="org0c2aed9"></a>

# Citation

If you use this software please cite the following:

    @software{goswami2025gprdimer,
      author    = {Goswami, Rohit and Masterov, Maxim and Kamath, Satish},
      title     = {{GPR Dimer}: {G}aussian Process Regression for Saddle Point Searches},
      year      = {2025},
      url       = {https://github.com/TheochemUI/gpr_optim},
      license   = {MIT}
    }


<a id="org7276d3f"></a>

# Contributing

**Do** run `prek` before actually submitting pull requests!

    uvx prek -a

For best results, consider installing the `git` hook as well.

    uvx prek install

See [CONTRIBUTING](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md).


<a id="orgb56bbec"></a>

# License

[MIT](https://opensource.org/licenses/MIT).
