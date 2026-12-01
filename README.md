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

GPRidge is a C++ library, command-line suite and Python package (`gpridge`, imported as `gpr_optim`)
that uses Gaussian process regression to reduce the number of energy and
gradient evaluations in a minimum energy path or first-order saddle point
search on a potential energy surface. Each evaluation by an
electronic-structure program or by machine-learned potentials adds an energy
and its gradient to a Gaussian process surrogate; the nudged elastic band
(NEB) path calculation and the dimer method saddle refinement move on that
surrogate between oracle calls and can share one observation set.


# About

A chemical reaction follows a path between two minima of a potential energy
surface, and the highest point on the minimum energy path is a first-order
saddle point whose energy sets the reaction barrier. Rather than evaluating
the true potential (the oracle) at every optimizer step, GPRidge fits a
Gaussian process (GP) to the energies and gradients already observed, moves
the search on the GP surface inside a trust region, and calls the oracle again
only where the GP cannot be trusted or a candidate result has to be confirmed.

GPRidge has three interfaces:

-   **Command line**: `gprn` searches for a band between two endpoint
    structures, and `gprd` refines a saddle from one structure and one dimer
    orientation. Every flag is in the
    [CLI reference](https://github.com/TheochemUI/gpridge/blob/HEAD/docs/orgmode/reference/cli_reference.org).
-   **Python**: the `gpr_optim` module provides `GPNEB`, `GPDimer` and
    `GaussianProcess`, with ASE calculators. See
    [Python usage](https://github.com/TheochemUI/gpridge/blob/HEAD/docs/orgmode/howto/python_usage.org).
-   **C library**: `libgpr_optim` with the header `gpr/capi/gpr_optim_c.h`. The
    Fortran (fpm), R, Julia and Rust packages in this tree call it. See
    [Native packages and downstream bindings](https://github.com/TheochemUI/gpridge/blob/HEAD/docs/orgmode/howto/native_packages.org).

Dense linear algebra goes through one backend interface, selected at
configure time with `-Dlinalg_backend`. The value `eigen` is the default;
`cholmod`, `cusolver`, `kokkos`, `stdpar`, `scalapack` and `slate` are the
others
([build options](https://github.com/TheochemUI/gpridge/blob/HEAD/docs/orgmode/reference/build_options.org)).
The built-in model potentials need no files. Potentials from other programs
or model files (UMA, PET-MAD through metatomic, NWChem, CP2K, LAMMPS) need
extra libraries or models; `gprn --list-potentials` shows which potentials a
build contains.

GPRidge began in June 2020, when Maxim Masterov and Satish Kamath started a
C++ reimplementation of the MATLAB GPR-dimer code. Rohit Goswami joined in
October 2020. The
[history page](https://github.com/TheochemUI/gpridge/blob/HEAD/docs/orgmode/explanation/history.org)
has the dated record.


# Install

To build the command-line drivers from source on Linux x86-64, install
Pixi, Rust 1.88 or newer, and libclang:

    git clone --branch develop https://github.com/TheochemUI/gpridge.git
    cd gpridge
    pixi run -e python install-cbindgen
    pixi run -e python meson setup builddir
    pixi run -e python meson compile -C builddir gprn gprd

[Install GPRidge](https://github.com/TheochemUI/gpridge/blob/HEAD/docs/orgmode/getting-started/installation.org)
lists every route with its prerequisites, the Python module, and a check of
the result.


# A first search

From the repository root, with `builddir/gprn` built, this runs a GP-NEB band
between two relaxed Lennard-Jones pentamer structures. The built-in
Lennard-Jones potential needs no model file:

    mkdir pentamer-band && cd pentamer-band
    cp ../examples/lj-pentamer/reactant.con \
       ../examples/lj-pentamer/product.con .
    ../builddir/gprn --reactant reactant.con --product product.con \
        --potential lj --nimages 7 --gp-model-profile gprd_zbl \
        --output neb.h5 --write-con band.con

The run ends with a summary that includes `Oracle calls:`, `Converged: yes`
and `Certified: yes`. The call count differs with the build and the
hardware. The model barrier is about 0.6232 eV with epsilon of 1 eV and
sigma of 1 Angstrom. The
[quickstart](https://github.com/TheochemUI/gpridge/blob/HEAD/docs/orgmode/getting-started/quickstart.org)
explains each flag and each output file. The tutorials continue with a
[GP dimer in Python](https://github.com/TheochemUI/gpridge/blob/HEAD/docs/orgmode/tutorials/first_gp_dimer.org)
and a
[gprn band on a pentamer](https://github.com/TheochemUI/gpridge/blob/HEAD/docs/orgmode/tutorials/gprn_lj_pentamer.org).


# Documentation

The published site is at
[gpridge.rgoswami.me](https://gpridge.rgoswami.me/). The
documentation sources are under `docs/orgmode/`, and
[the index](https://github.com/TheochemUI/gpridge/blob/HEAD/docs/orgmode/index.org)
lists the tutorials, how-to guides, explanations and references. The Sphinx
site is built with `pixi run -e docs docbld` and served with
`pixi run -e docs srv_docs`.
The [development quick reference](https://github.com/TheochemUI/gpridge/blob/HEAD/docs/maintainer/development.md) lists build commands, source paths and
compatibility checks.
The tutorials include UMA band and dimer searches on HCN and a periodic
Pt(111) Morse band; the how-to guides cover HPC, EasyBuild, determinism and
reproducing the paper.


# Citation

If you use GPRidge, cite the preprint and record the software version used
for your calculation.

> Goswami, R., Masterov, M., Kamath, S., Peña-Torres, A., Vishart, A. L.,
> Bligaard, T., and Jónsson, H. (2026). GPRidge: Gaussian-process Accelerated
> Calculations of Minimum Energy Paths and First-order Saddle Points. arXiv.
> [arXiv:2611.20591](https://arxiv.org/abs/2611.20591).

    @misc{goswami2026gpridge,
      author        = {Goswami, Rohit and Masterov, Maxim and Kamath, Satish and
                       Pe{\~n}a-Torres, Alejandro and Vishart, Andreas Lynge and
                       Bligaard, Thomas and J{\'o}nsson, Hannes},
      title         = {{GPRidge}: {Gaussian}-process Accelerated Calculations of
                       Minimum Energy Paths and First-order Saddle Points},
      year          = {2026},
      month         = nov,
      eprint        = {2611.20591},
      archiveprefix = {arXiv},
      primaryclass  = {physics.chem-ph},
      doi           = {10.48550/arXiv.2611.20591},
      url           = {https://arxiv.org/abs/2611.20591},
    }

[Citing GPRidge](https://github.com/TheochemUI/gpridge/blob/HEAD/docs/orgmode/reference/citing.org)
lists the software, methods and reproduction data. GitHub also exports
the preprint citation from `CITATION.cff`.


# Contributing

See [CONTRIBUTING](CONTRIBUTING.md) for the development setup and the
checks to run before a pull request, and
[Code of Conduct](CODE_OF_CONDUCT.md).


# License

[MIT](https://spdx.org/licenses/MIT.html). See `LICENSE`.
