<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/branding/gpridge-logo-dark.svg">
    <img src="assets/branding/gpridge-logo.svg" alt="gpridge" width="420">
  </picture>
</p>

**GPRidge** is a C++ library, command-line suite, and Python package for minimum energy path and first-order saddle point searches.
It uses Gaussian process regression to reduce energy and gradient evaluations from electronic-structure codes and machine-learned potentials.
The nudged elastic band (NEB) and dimer method share observations between the path and saddle point search.

[![img](https://github.com/TheochemUI/gpridge/actions/workflows/c-cpp.yml/badge.svg)](https://github.com/TheochemUI/gpridge/actions/workflows/c-cpp.yml)
[![img](https://github.com/TheochemUI/gpridge/actions/workflows/docbuilder.yml/badge.svg)](https://github.com/TheochemUI/gpridge/actions/workflows/docbuilder.yml)


# Install


## C++ library and command-line tools

On Linux x86-64, install Pixi, Rust 1.91.1 or newer, and libclang.
Build `gprn` for path searches and `gprd` for saddle refinement.

```bash :eval no :why clones and builds the full project in the native CI job
git clone https://github.com/TheochemUI/gpridge.git
cd gpridge
pixi run -e python install-cbindgen
pixi run -e python meson setup builddir
pixi run -e python meson compile -C builddir gprn gprd
```


## Python bindings

The [PyPI release files](https://pypi.org/project/gpridge/#files) list the available wheels by Python version and platform.

```bash :eval no :why the release wheel workflow installs and tests the distribution
python -m pip install gpridge
```

The [installation guide](docs/orgmode/getting-started/installation.org) covers source distributions, library-only builds, and native packages.


# A first search

From the repository root, with `builddir/gprn` built, this runs a GP-NEB band between two relaxed Lennard-Jones pentamer structures.
The built-in Lennard-Jones potential needs no model file:

```bash
mkdir pentamer-band && cd pentamer-band
cp ../examples/lj-pentamer/reactant.con \
   ../examples/lj-pentamer/product.con .
../builddir/gprn --reactant reactant.con --product product.con \
    --potential lj --nimages 7 --gp-model-profile gprd_zbl \
    --output neb.h5 --write-con band.con
```

The run ends with a summary that includes `Oracle calls:`, `Converged: yes` and `Certified: yes`.
The call count differs with the build and the hardware.
The model barrier is about 0.6232 eV with epsilon of 1 eV and sigma of 1 Angstrom.
The
[quickstart](docs/orgmode/getting-started/quickstart.org)
explains each flag and each output file.
The tutorials continue with a
[GP dimer in Python](docs/orgmode/tutorials/first_gp_dimer.org)
and a [gprn band on a pentamer](docs/orgmode/tutorials/gprn_lj_pentamer.org).


# About

-   **Path and saddle searches**.
    `gprn` searches for a path between two endpoint structures.
    `gprd` refines a saddle from a structure and dimer orientation.
    Both use a Gaussian process surrogate and check candidate geometries against the underlying potential.
-   **Library and bindings**.
    Use the C++ or C interfaces from your application, or call `GPNEB` and `GPDimer` from Python with ASE calculators.
    The repository also contains Fortran, R, Julia, and Rust bindings.
-   **Potentials and solvers**.
    Built-in model potentials run without data files.
    External calculators and models include UMA, PET-MAD, NWChem, CP2K, and LAMMPS.
    Eigen is the default linear algebra backend.
-   **Pullback kernels and certified numerics**.
    `SpectralMaternPullbackKernel` builds a descriptor pullback kernel with cached L-BFGS NLML, leave-one-out, and whole-geometry fold cross-validation scores.
    `RgdescPullbackChart` wraps a differentiable `rgdesc::Plan` as a pullback coordinate chart.
    Sparse SOAP derivatives from `rgdesc` retain frozen centers and use the moving atoms' coordinates.
    With `rgsafemath` enabled, `gpr::safemath` uses its scaled binary64 norms for stopping tests and dimer rotations.


# Documentation

-   **Full site**. [gpridge.rgoswami.me](https://gpridge.rgoswami.me/)
-   **On GitHub**.
    [Documentation index](docs/orgmode/index.org) | [CLI reference](docs/orgmode/reference/cli_reference.org) |
    [Build options](docs/orgmode/reference/build_options.org)
-   **Library users**.
    [API and bindings](docs/orgmode/reference/bindings/index.org) | [Native packages](docs/orgmode/howto/native_packages.org) |
    [Python usage](docs/orgmode/howto/python_usage.org)
-   **Ecosystem**.
    [SciMap](https://scimap.rgoswami.me/) maps the software used with GPRidge.
    The [integration guide](docs/orgmode/howto/scimap.org) follows a band from calculation to visualization.
-   **Developers**.
    [Development quick reference](docs/maintainer/development.md)


# Citation

If you use GPRidge, cite the preprint and record the software version used for your calculation.
The drivers print the citations for the selected methods on standard error.
Pass `--no-cite` to `gprn` or `gprd`, or set `GPRIDGE_NO_CITE=1`, to suppress that end-of-run banner.

> Goswami, R., Masterov, M., Kamath, S., Peña-Torres, A., Vishart, A. L., Bligaard, T., and Jónsson, H. (2026).
> GPRidge: Gaussian-process Accelerated Calculations of Minimum Energy Paths and First-order Saddle Points.
> arXiv.
> [arXiv:2611.20591](https://arxiv.org/abs/2611.20591).

[Citing GPRidge](docs/orgmode/reference/citing.org)
lists the software, methods and reproduction data.
GitHub also exports the preprint citation from [CITATION.cff](CITATION.cff).


## BibTeX

```bibtex :eval no :why citation-record-not-executed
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
```


# Contributing

See [CONTRIBUTING](CONTRIBUTING.md) for the development setup and the checks to run before a pull request, and [Code of Conduct](CODE_OF_CONDUCT.md).


# License

[MIT](https://spdx.org/licenses/MIT.html).
See `LICENSE`.
