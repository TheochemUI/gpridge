
# Table of Contents

1.  [About](#org9c21181)
    1.  [Features](#orgd11a00f)
    2.  [Build](#org4e8b8b4)
        1.  [Pixi](#org1176af8)
        2.  [Python](#org52322ac)
    3.  [Running Tests](#orgbdaf713)
        1.  [C++](#orgf76d954)
        2.  [Python](#org1fa8423)
    4.  [Linear Algebra Backends](#orgd42ad6b)
    5.  [Documentation](#orge300899)
2.  [Citation](#org8e88167)
3.  [Contributing](#org656c325)
4.  [License](#orgcba2f64)


<a id="org9c21181"></a>

# About

-   A C++ library (with Python bindings) implementing Gaussian Process Regression
    (GPR) algorithms for saddle point searches on potential energy surfaces
-   Port of the original MATLAB GPR-dimer, with pluggable linear algebra backends
    for portable CPU and GPU execution
-   [![img](https://github.com/TheochemUI/gpr_optim/actions/workflows/c-cpp.yml/badge.svg)](https://github.com/TheochemUI/gpr_optim/actions/workflows/c-cpp.yml)
    [![img](https://github.com/TheochemUI/gpr_optim/actions/workflows/docbuilder.yml/badge.svg)](https://github.com/TheochemUI/gpr_optim/actions/workflows/docbuilder.yml)


<a id="orgd11a00f"></a>

## Features

-   GPR-accelerated dimer method for saddle point searches
-   Pluggable linear algebra backends (Eigen, OpenBLAS, KokkosKernels, cuSOLVER,
    C++17 parallel STL)
-   Python bindings via [nanobind](https://github.com/wjakob/nanobind) with
    [ASE](https://wiki.fysik.dtu.dk/ase/) calculator integration
-   HDF5 output via [HighFive](https://github.com/BlueBrain/HighFive)
-   Serialization via [Cap'n Proto](https://capnproto.org/)


<a id="org4e8b8b4"></a>

## Build


<a id="org1176af8"></a>

### Pixi

    pixi shell
    meson setup builddir
    meson compile -C builddir

A release build:

    meson setup builddir --buildtype=release --optimization=3


<a id="org52322ac"></a>

### Python

    pip install gpr_optim

Or from source:

    pixi run -e python build


<a id="orgbdaf713"></a>

## Running Tests


<a id="orgf76d954"></a>

### C++

    meson setup bbdir -Dwith_tests=true --buildtype=debug
    meson test -C bbdir


<a id="org1fa8423"></a>

### Python

    pixi run -e python test


<a id="orgd42ad6b"></a>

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


<a id="orge300899"></a>

## Documentation

The API documentation uses the [doxyYoda](https://github.com/HaoZeke/doxyYoda)
theme.  The release tarball is downloaded automatically on first build:

    pixi r -e docs mkdoxydoc
    # Or build and serve
    pixi r -e docs srv_docs

Javadoc-style comments are used throughout.


<a id="org8e88167"></a>

# Citation

If you use this software please cite the following references [1,2,3]:

**[1]** R. Goswami and H. Jónsson, "Adaptive Pruning for Increased Robustness
and Reduced Computational Overhead in Gaussian Process Accelerated Saddle Point
Searches," *ChemPhysChem*, Nov. 2025, doi: [10.1002/cphc.202500730](https://doi.org/10.1002/cphc.202500730).

**[2]** R. Goswami, M. Masterov, S. Kamath, A. Pena-Torres, and H. Jónsson,
"Efficient Implementation of Gaussian Process Regression Accelerated Saddle
Point Searches with Application to Molecular Reactions," *J. Chem. Theory
Comput.*, Jul. 2025, doi: [10.1021/acs.jctc.5c00866](https://doi.org/10.1021/acs.jctc.5c00866).

**[3]** R. Goswami, "Efficient exploration of chemical kinetics," Oct. 2025,
arXiv: [arXiv:2510.21368](https://doi.org/10.48550/arXiv.2510.21368).

    @article{goswami2025adaptive,
      author  = {Goswami, Rohit and J{\'o}nsson, Hannes},
      title   = {Adaptive Pruning for Increased Robustness and Reduced Computational
                 Overhead in {G}aussian Process Accelerated Saddle Point Searches},
      journal = {ChemPhysChem},
      year    = {2025},
      month   = nov,
      doi     = {10.1002/cphc.202500730}
    }
    
    @article{goswami2025efficient,
      author  = {Goswami, Rohit and Masterov, Maxim and Kamath, Satish
                 and Pena-Torres, Alejandro and J{\'o}nsson, Hannes},
      title   = {Efficient Implementation of {G}aussian Process Regression
                 Accelerated Saddle Point Searches with Application to
                 Molecular Reactions},
      journal = {Journal of Chemical Theory and Computation},
      year    = {2025},
      month   = jul,
      doi     = {10.1021/acs.jctc.5c00866}
    }
    
    @phdthesis{goswami2025kinetics,
      author = {Goswami, Rohit},
      title  = {Efficient exploration of chemical kinetics},
      year   = {2025},
      month  = oct,
      doi    = {10.48550/arXiv.2510.21368},
      note   = {arXiv:2510.21368}
    }


<a id="org656c325"></a>

# Contributing

**Do** run `prek` before actually submitting pull requests!

    uvx prek -a

For best results, consider installing the `git` hook as well.

    uvx prek install

See [CONTRIBUTING](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md).


<a id="orgcba2f64"></a>

# License

[MIT](https://opensource.org/licenses/MIT).

