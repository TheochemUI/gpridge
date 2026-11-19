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

GPRidge is a C++ library, command-line suite and Python package (`gpr_optim`)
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
    [CLI reference](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/reference/cli_reference.org).
-   **Python**: the `gpr_optim` module provides the one-call searches `neb`,
    `dimer` and `minimize`, and the classes `GPNEB`, `GPDimer` and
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

With the Python module installed and ASE available, this finds the
barrier for a gold adatom that hops between two hollow sites of an
Al(100) slab. Everything below the slab is frozen, and the oracle is
ASE's EMT calculator:

    import gpr_optim
    from ase.build import add_adsorbate, fcc100
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms
    slab = fcc100("Al", size=(2, 2, 2), vacuum=6.0)
    add_adsorbate(slab, "Au", 1.9, "hollow")
    slab.pbc = [True, True, False]
    slab.set_constraint(FixAtoms(indices=range(len(slab) - 1)))
    product = slab.copy()
    product.positions[-1, 0] += slab.cell[0, 0] / 2
    band = gpr_optim.neb(slab, product, EMT(), path_method="idpp")
    print(band)

The last line prints the barrier (about 0.34 eV), the number of oracle
calls and the stop reason. The call starts from an IDPP band; the default
straight-line band is slow for this hop. `gpr_optim.dimer(start, calculator)` refines a
saddle from a geometry near it, and `gpr_optim.dimer(band)` starts from a
band. The
[Python quickstart](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/getting-started/quickstart_python.org)
explains the result and shows the dimer. The
[start-point how-to](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/howto/own_start.org)
covers files, bands, arrays and the initial dimer mode.

From the repository root, with `builddir/gprn` built, the same kind of
search runs from the command line. This one is a GP-NEB band between two
relaxed Lennard-Jones pentamer structures. The built-in Lennard-Jones
potential needs no model file:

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
[quickstart](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/getting-started/quickstart.org)
explains each flag and each output file. The tutorials continue with a
[GP dimer in Python](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/tutorials/first_gp_dimer.org)
and a
[gprn band on a pentamer](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/tutorials/gprn_lj_pentamer.org).


# Documentation

The published site is at
[theochemui.github.io/gpridge](https://theochemui.github.io/gpridge/). The
documentation sources are under `docs/orgmode/`, and
[the index](https://github.com/TheochemUI/gpridge/blob/develop/docs/orgmode/index.org)
lists the tutorials, how-to guides, explanations and references. The Sphinx
site is built with `pixi run -e docs docbld` and served with
`pixi run -e docs srv_docs`.
The [development quick reference](https://github.com/TheochemUI/gpridge/blob/develop/docs/maintainer/development.md) lists build commands, source paths and
compatibility checks.
The tutorials include UMA band and dimer searches on HCN and a periodic
Pt(111) Morse band; the how-to guides cover HPC, EasyBuild, determinism and
reproducing the paper.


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

