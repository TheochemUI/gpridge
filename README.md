<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/branding/gpridge-logo-dark.svg">
    <img src="assets/branding/gpridge-logo.svg" alt="gpridge" width="420">
  </picture>
</p>

**GPRidge**: Gaussian process ridge walking for saddle point searches on
potential energy surfaces

[![img](https://github.com/TheochemUI/gpridge/actions/workflows/c-cpp.yml/badge.svg)](https://github.com/TheochemUI/gpridge/actions/workflows/c-cpp.yml)
[![img](https://github.com/TheochemUI/gpridge/actions/workflows/docbuilder.yml/badge.svg)](https://github.com/TheochemUI/gpridge/actions/workflows/docbuilder.yml)


# About

A chemical reaction follows a path between two minima of a potential energy
surface. The highest point on the lowest-energy path is a first-order saddle
point, and its energy sets the reaction barrier. Finding the path and the
saddle point takes many evaluations of the energy and its gradient, and each
evaluation can be an electronic-structure or machine-learned-potential
calculation. GPRidge reduces that count. It fits a Gaussian process (GP) to
every energy and gradient that the true potential, the oracle, has returned,
moves the search on the GP surface, and calls the oracle again only where the
GP cannot be trusted or a result has to be confirmed. A nudged-elastic-band
(NEB) path search and a dimer saddle refinement can share one set of
observations.

GPRidge has three interfaces:

-   **Command line**: `gprn` searches for a band between two endpoint
    structures, and `gprd` refines a saddle from one structure and one dimer
    orientation. Every flag is in the
    [CLI reference](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/reference/cli_reference.org).
-   **Python**: the `gpr_optim` module provides `GPNEB`, `GPDimer` and
    `GaussianProcess`, with ASE calculators. See
    [Python usage](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/howto/python_usage.org).
-   **C library**: `libgpr_optim` with the header `gpr/capi/gpr_optim_c.h`. The
    Fortran (fpm), R, Julia and Rust packages in this tree call it. See
    [Native packages and downstream bindings](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/howto/native_packages.org).

Dense linear algebra goes through one backend interface, selected at
configure time with `-Dlinalg_backend`. The value `eigen` is the default;
`cholmod`, `cusolver`, `kokkos`, `stdpar`, `scalapack` and `slate` are the
others
([build options](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/reference/build_options.org)).
The built-in model potentials need no files. Potentials from other programs
or model files (UMA, PET-MAD through metatomic, NWChem, CP2K, LAMMPS) need
extra libraries or models; `gprn --list-potentials` shows which potentials a
build contains.

GPRidge began in June 2020, when Maxim Masterov and Satish Kamath started a
C++ reimplementation of the MATLAB GPR-dimer code. Rohit Goswami joined in
October 2020. The
[history page](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/explanation/history.org)
has the dated record.


# Install

No release is on PyPI, conda-forge or another package registry, so every
route builds from a clone of this repository. On Linux x86-64 with pixi, and
with Rust 1.88 or newer and libclang on the host, the drivers build with:

    git clone --branch develop https://github.com/TheochemUI/gpridge.git
    cd gpridge
    pixi run -e python install-cbindgen
    pixi run -e python meson setup builddir
    pixi run -e python meson compile -C builddir gprn gprd

[Install GPRidge](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/getting-started/installation.org)
lists every route with its prerequisites, the Python module, and a check of
the result.


# A first search

From the repository root, with `builddir/gprn` built, this runs a GP-NEB band
between the HCN and HNC geometries shipped in `bench_data/baker/endpoints`,
with the built-in Lennard-Jones potential:

    mkdir hcn-band && cd hcn-band
    cp ../bench_data/baker/endpoints/01_hcn/reactant.con \
       ../bench_data/baker/endpoints/01_hcn/product.con .
    ../builddir/gprn --reactant reactant.con --product product.con \
        --potential lj --nimages 7 --idpp true --gp-model-profile gprd_zbl \
        --gp-nonperiodic true --output neb.h5 --write-con band.con

The run ends with a summary that includes `Oracle calls:`, `Converged: yes`
and `Certified: yes`. The call count differs with the build and the
hardware. The Lennard-Jones potential has no chemistry in it, so the band
shows how the program works and not an HCN barrier. The
[quickstart](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/getting-started/quickstart.org)
explains each flag and each output file. The tutorials continue with a
[GP dimer in Python](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/tutorials/first_gp_dimer.org)
and a
[gprn band on a pentamer](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/tutorials/gprn_lj_pentamer.org).


# Documentation

The documentation sources are under `docs/orgmode/`, and
[the index](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/index.org)
lists the tutorials, how-to guides, explanations and references. The Sphinx
site is built with `pixi run -e docs docbld` and served with
`pixi run -e docs srv_docs`.


# Citation

The GPRidge preprint, [arXiv:2611.20591](https://arxiv.org/abs/2611.20591),
describes the path searches and the shared-observation handoff to the dimer.
Cite it alongside the software release you used. The references for the
implementation, the pruning method and the reproduction data, with BibTeX
entries, are in
[Citing GPRidge](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/reference/citing.org)
and in `CITATION.cff`.


# Contributing

See [CONTRIBUTING](CONTRIBUTING.md) for the development setup and the
checks to run before a pull request, and
[Code of Conduct](CODE_OF_CONDUCT.md).


# License

[MIT](https://spdx.org/licenses/MIT.html). See `LICENSE`.

