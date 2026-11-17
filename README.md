
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/branding/gpridge-logo-dark.svg">
    <img src="assets/branding/gpridge-logo.svg" alt="gpridge" width="420">
  </picture>
</p>

**gpridge** -- Gaussian process ridge walking for saddle point searches on
potential energy surfaces

# Table of Contents

1.  [About](#sec:about)
    1.  [Features](#sec:features)
    2.  [Quick start](#sec:quickstart)
        1.  [Check an installation](#sec:quickstart:smoke)
        2.  [A GP-dimer search in Python](#sec:quickstart:dimer)
        3.  [A band on the command line](#sec:quickstart:cli)
    3.  [Build](#sec:build)
        1.  [Pixi](#sec:build:pixi)
        2.  [Python](#sec:build:python)
        3.  [Packages and wheels](#sec:build:packages)
    4.  [Running Tests](#sec:tests)
        1.  [C++](#sec:tests:cpp)
        2.  [Python](#sec:tests:python)
    5.  [Using GPRidge from other programs](#sec:integrations)
    6.  [NEB Command-Line Driver](#sec:neb-cli)
        1.  [Engine adapters](#sec:engines)
    7.  [Standalone GP Usage](#sec:standalone-gp)
    8.  [Baker-24 production board](#sec:baker-production)
        1.  [Python API board settings](#sec:baker-python)
    9.  [Benchmarking](#sec:bench)
    10. [Linear Algebra Backends](#sec:linalg)
    11. [Documentation](#sec:docs)
2.  [Citation](#sec:citation)
3.  [Contributing](#sec:contributing)
4.  [License](#sec:license)


<a id="sec:about"></a>

# About

GPRidge finds minimum-energy paths and first-order saddle points with a
Gaussian process (GP) surrogate of the potential energy surface. Each call
to the true potential, the oracle, adds an energy and its gradient to the GP
training set; the search then moves on the surrogate until it needs another
oracle call.

-   A C++ library and command-line toolkit for Gaussian-process-accelerated
    minimum-energy paths and first-order saddle searches
-   Implements GP-NEB path search and GP-dimer refinement, building on the
    original MATLAB GPR-dimer work. The C++ project began in June 2020
    with Maxim Masterov and Satish Kamath; Rohit Goswami joined in
    October 2020. See `docs/orgmode/explanation/history.org`.
-   Keeps search strategy, GP model, and energy/gradient oracle configurable
    as separate layers; a fitted GP can be shared across a band-to-dimer handoff
-   C++, C, Fortran, and Python interfaces, including Python integration with ASE
-   Pluggable linear algebra backends for portable CPU, GPU, and distributed MPI
    execution
-   [![img](https://github.com/TheochemUI/gpridge/actions/workflows/c-cpp.yml/badge.svg)](https://github.com/TheochemUI/gpridge/actions/workflows/c-cpp.yml)
    [![img](https://github.com/TheochemUI/gpridge/actions/workflows/docbuilder.yml/badge.svg)](https://github.com/TheochemUI/gpridge/actions/workflows/docbuilder.yml)


<a id="sec:features"></a>

## Features

-   GP-accelerated nudged-elastic-band search with all-image and on-the-fly
    evaluation modes, plus local dimer saddle refinement
-   Standalone `GaussianProcessRegression` for joint energy/force prediction;
    the high-level Python API can reuse the same GP across NEB and dimer stages
-   Pluggable linear algebra backends (Eigen, CHOLMOD, OpenBLAS, KokkosKernels,
    cuSOLVER, C++17 parallel STL, ScaLAPACK/MPI, SLATE/MPI)
-   Python bindings via [nanobind](https://github.com/wjakob/nanobind) with
    [ASE](https://wiki.fysik.dtu.dk/ase/) calculator integration
-   C and Fortran APIs for embedding searches in existing scientific programs
-   HDF5 output via the [HDF5](https://www.hdfgroup.org/solutions/hdf5/) C API (`managers/io/H5Dump`)
-   Serialization via [Cap'n Proto](https://capnproto.org/)


<a id="sec:quickstart"></a>

## Quick start

The first two steps need no downloaded potential. The first checks that
the Python module was built and can run a search. The second runs a
complete GP-dimer search through ASE on a two-atom model potential.


<a id="sec:quickstart:smoke"></a>

### Check an installation

You need [pixi](https://pixi.sh) and a clone of this repository. The
first command builds the Python module and installs it in editable mode
into the pixi `python` environment. The second runs the install test:

```bash
pixi run -e python build
pixi run -e python python -m gpr_optim.wheel_smoke
```

The test runs the low-level atomic dimer on the Muller-Brown surface. It
needs NumPy and the compiled module; it does not use ASE. It prints one
line:

```
gpr_optim <version>: Muller-Brown GP-dimer calls=<n> energy=<E> stop=<reason>
```

`calls` counts evaluations of the true surface; the script caps it at 16.
`energy` is the absolute energy in Muller-Brown units. At the starting
point it is -72.249, the surface value next to the saddle near
(0.212, 0.293), and the two restraining springs contribute zero there.
`stop` names the termination reason. The run is one outer iteration of
15 inner steps, so it tests the installation and does not converge a
search. The command fails with an error when no oracle call was made or
the energy is not finite with a magnitude of at least 1. The same command
is the first test run on every wheel built in CI.


<a id="sec:quickstart:dimer"></a>

### A GP-dimer search in Python

This step needs ASE in the same environment. If `import ase` fails,
install it with `python -m pip install "ase>=3.23"`, the requirement of the
package's `ase` extra.

The model potential is a pair energy `a (r - r1)^2 (r - r2)^2` between
two atoms. Its minima are at `r1 = 1.0` and `r2 = 2.0` Å. The barrier
top at 1.5 Å lies 0.25 eV above both minima and is the only first-order
saddle. Save the script as `double_well.py`:

```python
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from gpr_optim import GaussianProcess
from gpr_optim.dimer import GPDimer


class DoubleWell(Calculator):
    """Pair energy a (r - r1)^2 (r - r2)^2 between two atoms."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, a=4.0, r1=1.0, r2=2.0, **kwargs):
        super().__init__(**kwargs)
        self.a, self.r1, self.r2 = a, r1, r2

    def calculate(self, atoms=None, properties=("energy",),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        d = atoms.positions[1] - atoms.positions[0]
        r = np.linalg.norm(d)
        u = (r - self.r1) * (r - self.r2)
        dv = 2.0 * self.a * u * (2.0 * r - self.r1 - self.r2)
        f1 = -dv * d / r
        self.results["energy"] = self.a * u * u
        self.results["forces"] = np.array([-f1, f1])


atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.35, 0.0, 0.0]],
              cell=[10.0, 10.0, 10.0], pbc=False)
gp = GaussianProcess(uncertainty="map")
dimer = GPDimer(atoms, oracle=DoubleWell(), gp=gp, verbose=False)
converged = dimer.run(fmax=0.05, steps=100)

separation = np.linalg.norm(dimer.atoms.positions[1] - dimer.atoms.positions[0])
print(converged, dimer.termination_reason, dimer.oracle_calls)
print(f"bond length at the saddle: {separation:.3f} A (barrier top at 1.5 A)")
```

Run it with `pixi run -e python python double_well.py`. A converged run
prints `True force_converged` followed by the number of oracle calls, and
then a bond length close to 1.500 Å. `fmax` is in eV/Å. The
[first GP-dimer tutorial](docs/orgmode/tutorials/first_gp_dimer.org)
explains each result field, adds a frozen-slab surface example, and shows
how to log the oracle calls.


<a id="sec:quickstart:cli"></a>

### A band on the command line

`gprn` runs a GP-NEB band between two endpoint `.con` files. Build it as
described in [the NEB command-line driver section](#sec:neb-cli). The
[gprn tutorial](docs/orgmode/tutorials/gprn_lj_pentamer.org) runs a
band on a Lennard-Jones pentamer with the built-in `lj` potential, which
needs no model file.

Searches with machine-learned or electronic-structure potentials need
extra files and builds. [Engine adapters](#sec:engines) and
[the Baker-24 board](#sec:baker-production) list those prerequisites.


<a id="sec:build"></a>

## Build


<a id="sec:build:pixi"></a>

### Pixi

The default pixi environment provides the compilers and libraries for a
Meson build of the C++ library:

```bash
pixi shell
meson setup builddir
meson compile -C builddir
```

A release build in a separate build directory:

```bash
meson setup build-release --buildtype=release --optimization=3
meson compile -C build-release
```


<a id="sec:build:python"></a>

### Python

This task runs `pip install --no-build-isolation -e .` in the `python`
environment. The Python package version follows the C++ project version.

```bash
pixi run -e python build
```


<a id="sec:build:packages"></a>

### Packages and wheels

The repository contains build recipes. A recipe that builds is not a
package on a public registry; this table states which of the two each
item is.

| Artifact | Source in this tree | Status |
|---|---|---|
| Python wheels | `.github/workflows/wheels.yml` | Built in CI; publishing is a separate job |
| Python sdist | `scripts/vendor_sdist_deps.py`, then `python -m build --sdist` | Buildable recipe |
| conda package | conda recipe | Buildable recipe; not published from this tree |
| Julia `GPRidge_jll` | `julia/GPRidge.jl/deps/build_tarballs.jl` | BinaryBuilder recipe for a future package |

The wheels cover CPython 3.11, 3.12 and 3.13 on manylinux_2_28 (x86_64,
aarch64) and macOS (arm64, x86_64). Windows wheels are not built. Wheels
do not include the UMA oracle, so `--potential uma` is unavailable from a
wheel. The conda recipe builds `libgpr_optim`, its pkg-config file, its
CMake package and the Python module. The
[installation guide](docs/orgmode/getting-started/installation.org) lists the
toolchain a plain `pip install .` needs.


<a id="sec:tests"></a>

## Running Tests


<a id="sec:tests:cpp"></a>

### C++

```bash
meson setup bbdir -Dwith_tests=true --buildtype=debug
meson test -C bbdir
```


<a id="sec:tests:python"></a>

### Python

```bash
pixi run -e python test
```


<a id="sec:integrations"></a>

## Using GPRidge from other programs

Programs in other languages call the installed C library `libgpr_optim`
through the header `gpr/capi/gpr_optim_c.h`. The Fortran, R and Julia
interfaces call that C API; they do not reimplement the searches or
rebuild the C++ library.

| Interface | Location in this tree | Links against |
|---|---|---|
| C | `gpr/capi/gpr_optim_c.h` | `libgpr_optim` |
| Fortran | `fpm` package at the repository root | installed `libgpr_optim` |
| R | `r/gpridge` | installed `libgpr_optim` |
| Julia | `julia/GPRidge.jl` | `libgpr_optim` via `GPR_OPTIM_LIBRARY` or pkg-config |
| Python | `python/gpr_optim` | compiled module built with the package |

An install prefix contains `gpr_optim.pc` and the CMake package. They are
under `lib` on a plain layout and under `lib/<triplet>` on Debian
multiarch. `pkg-config --define-prefix` and `find_package(gpr_optim)`
handle both layouts. `libgpr_optim` loads `librgpot` from the same
libdir, so that directory must be on `LD_LIBRARY_PATH` at run time. With
the library installed under `$HOME/.local`:

```bash
prefix=$HOME/.local
pc=$(find "$prefix" -name gpr_optim.pc -print -quit)
export PKG_CONFIG_PATH="$(dirname "$pc")"
libdir=$(pkg-config --define-prefix --variable=libdir gpr_optim)
export LIBRARY_PATH="$libdir${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

fpm build && fpm test
R CMD INSTALL r/gpridge
julia --project=julia/GPRidge.jl -e 'using Pkg; Pkg.test()'
```

A CMake project imports the library with `find_package(gpr_optim)`.
`gprd` and `gprn` print one `[startup] abi` line per native dependency.
Each line gives the header stamp, the loaded library stamp, and
`verified` or `UNVERIFIED`. The installation guide describes each check.


<a id="sec:neb-cli"></a>

## NEB Command-Line Driver

`gprn` runs the GP-accelerated NEB chain search from two endpoint `.con`
files. A top-level build includes the drivers without requiring the test
suite. This configuration also enables TOML and binary configuration files:

```bash
meson setup build-cli -Dwith_drivers=enabled -Duse_readcon=true \
    -Duse_capnp=true -Drgpot:with_rpc=true
meson compile -C build-cli
./build-cli/gprn --reactant r.con --product p.con --potential lj
```

Here `r.con` and `p.con` are the reactant and product endpoints. Every
flag, its default, and its type are listed in
[docs/cli_reference.md](docs/cli_reference.md); the precedence between
CLI flags and a TOML or Cap'n Proto binary configuration file (`--config`) is in
[docs/configuration.md](docs/configuration.md).
The file `schema/params.capnp` defines the binary schema. HDF5 output is
enabled by default; `-Duse_hdf5=false` builds without it.


<a id="sec:engines"></a>

### Engine adapters

`gprd` and `gprn` share their oracles. Some are compiled into the
binary; others are rgpot engine plugins loaded at run time.

UMA (`--potential uma` or `omol`) uses the plugin `libuma_engine.so` by
default. The drivers look for it next to the executable, in the install
prefix and in a development build tree; `--engine-dir`,
`$RGPOT_ENGINE_PATH` and `--potential-library` override the search. If it
is not found, the run stops and lists every path it tried. CPMD and CP2K
use `libcpmd_engine.so` and `libcp2k_engine.so` in the same way.
Metatomic, xtb, lj, cuh2, mopac, nwchem and skala use the compiled-in
backend. The startup report states which path a run used.

NWChem uses `libnwchemc` through rgpot's NWChemPot:

```bash
meson setup builddir -Duse_rgpot_nwchem=true -Duse_capnp=true -Duse_readcon=true
export NWCHEMC_LIBRARY=/path/to/libnwchemc.so   # or RGPOT_NWCHEMC_ENGINE
./builddir/gprd --pos pos.con --orient dir.dat --config params.bin \
  --potential nwchem --nwchem-basis sto-3g --nwchem-theory dft \
  --nwchem-dft-xc b3lyp --nwchem-multiplicity 2
```

Open-shell DFT runs need `--nwchem-multiplicity` (not `scf-type uhf`);
dual-RRR is disabled automatically for this potential. See
`docs/cli_reference.md` and `bench/elja/examples/hermes_nwchem/`.

LAMMPS uses `liblammpc` through `liblammps_engine.so`. The plugin is built
with `-Duse_capnp=true`. It does not link LAMMPS; `LAMMPC_LIBRARY` names an
embed build of lammpc:

```bash
export LAMMPC_LIBRARY=/path/to/liblammpc.so
./builddir/gprd --pos examples/lammps/saddle.con \
  --orient examples/lammps/orient.dat \
  --potential lammps --lammps-params examples/lammps/lj-cut.params \
  --gp-nonperiodic true
```

CP2K uses `libcp2k` through `libcp2k_engine.so`. The plugin is built with
`-Duse_capnp=true` and does not link CP2K; it loads rgpot's libcp2k shim
`libcp2kc_rgpot.so` (rgpot `-Dwith_cp2k=enabled`). The default deck is PBE,
DZVP-MOLOPT-SR-GTH and GTH-PBE at 650/70 Ry with UKS; a `cp2k` arm in
`--potential-config` replaces it:

```bash
export CP2KC_LIBRARY=/path/to/libcp2kc_rgpot.so
export CP2K_DATA_DIR=/path/to/cp2k/data
./builddir/gprd --pos pos.con --orient dir.dat \
  --potential cp2k --cp2k-eps-scf 1e-9 --cp2k-max-scf 30
```

`-Duse_cp2k=enabled` registers `test_cp2k_engine`, a diamond Si8 single
point through the arm, under that environment.


<a id="sec:standalone-gp"></a>

## Standalone GP Usage

For ASE workflows, use `gpr_optim.gp.GaussianProcess` directly. It is both a
trainable GP and an ASE calculator. This example needs ASE; EMT is part of
ASE:

```python
from ase import Atoms
from ase.calculators.emt import EMT
from gpr_optim.gp import GaussianProcess

atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
atoms.calc = EMT()

gp = GaussianProcess(
    uncertainty="laplace",
    psis=True,
    psis_deterministic=True,
    use_delta=True,
    rff_features=512,
    hyperparameters="inla",
)

gp.observe(atoms)
gp.fit()

query = atoms.copy()
query.positions[1, 0] += 0.1
query.calc = gp
energy = query.get_potential_energy()
forces = query.get_forces()
prediction = gp.predict_with_uncertainty(query)
```

`energy` is in eV and `forces` in eV/Å, as for any ASE calculator.
`prediction` also carries the energy variance and standard deviation.


<a id="sec:baker-production"></a>

## Baker-24 production board

The Baker and Birkholz publication panels use the ScaLAPACK runtime through
[gpridge_repro](https://github.com/HaoZeke/gpridge_repro). Its
[pinned Elja configuration](https://github.com/HaoZeke/gpridge_repro/blob/main/umaRuns/config/native_verified_5f1f7f754.yaml)
records the source, runtime, parameters, and independent validation. The
[verification record](https://github.com/HaoZeke/gpridge_repro/tree/main/analysis/elja_panels/5f1f7f754)
contains all 24 Baker and 20 Birkholz results.
The cited papers and that record name their own source revisions. Their
results are not measurements of this release candidate, and this README
reports no timings or oracle-call counts for it.

The example below runs one PET-MAD search on one Baker reaction. It needs:

-   the Linux `scalapack` pixi environment and a host that can build there;
-   the PET-MAD model, downloaded to `bench_data/petmad/pet-mad-s-v1.5.0.pt` by
    `pixi run -e petmad-assets prepare-petmad-model`;
-   the endpoint files in `bench_data/baker/endpoints/`.

This diagnostic example uses PET-MAD; the publication configurations above
specify the UMA calculations.

```bash
# Build gprn (single entrypoint for metatomic + SLATE; run on a build host):
pixi run -e scalapack build-slate
# Binary: build-slate-real/gprn

# Diagnostic cell (swap 01_hcn for any of the 24 labels):
./build-slate-real/gprn \
    --reactant bench_data/baker/endpoints/01_hcn/reactant.con \
    --product bench_data/baker/endpoints/01_hcn/product.con \
    --nimages 8 \
    --potential metatomic \
    --model bench_data/petmad/pet-mad-s-v1.5.0.pt \
    --nebmode gp_oie \
    --gp-model-profile gprd_zbl \
    --acquisition max_variance \
    --use-mmf false \
    --band-refinements 1 \
    --first-attempt-wall-seconds 180 \
    --quiet
```

Band relaxation controls activation of climbing. With CI-only convergence
selected, the climbing image determines termination; neighbouring images
can move to supply its tangent without meeting the final force threshold.
For molecular systems the force criterion is the maximum Euclidean norm
over atom rows. An OCINEB dimer handoff uses that same molecular force norm.

Additional certificates are explicit options. A positive
`--band-certificate-force-scale` sets a neighbouring-image force threshold
in eV/A; its default of zero disables that extra condition.
`--band-midpoint-certificate true` requests path midpoint measurements, and
`--ci-index-certificate true` requests true-surface curvature checks. Both
default to false. `--band-refinements 1` permits one refinement when a
requested certificate fails. Benchmark acceptance independently verifies
the physical force, saddle index and reference energy; it is separate from
the search termination policy.

`gprn` also runs a two-way intrinsic reaction coordinate (IRC) check by
default (`--irc-certificate true`). Its oracle evaluations and wall time
are reported separately from the search. A resolved walk to different
endpoints rejects the result; an unresolved walk does not establish
connectivity and does not withdraw force convergence. Pass
`--irc-certificate false` to omit this check. Publication comparisons
must state this setting along with their independent validation protocol.

To run GP-dimer without a Hessian index check, pass
`--dimer-index-recovery false` and omit `--oracle-stencil`. The dimer
still checks the measured force and its negative-curvature orientation;
it does not measure transverse modes or build a final Cartesian Hessian.
For GP-NEB, use `--ci-index-certificate false`,
`--band-midpoint-certificate false` and `--band-certificate-force-scale 0`,
and omit `--oracle-stencil`. These three values are the NEB defaults.
Such searches report their convergence without establishing that every
other physical mode has positive curvature. The publication reproducer
applies its independent saddle check to every method.

Meson and CMake builds also support library development. Publication runs
use the reproducer's pinned configurations.


<a id="sec:baker-python"></a>

### Python API board settings

The same search through the Python interface needs the PET-MAD model and
endpoints listed above, plus the `metatomic` package and the readcon ASE
reader (`readcon-con` format):

```python
from ase.io import read
from metatomic.torch.ase_calculator import MetatomicCalculator
from gpr_optim import (
    GaussianProcess,
    GPNEBSession,
    production_baker_high_level_kwargs,
    production_baker_nimages,
)

reactant = read(
    "bench_data/baker/endpoints/01_hcn/reactant.con", format="readcon-con"
)
product = read(
    "bench_data/baker/endpoints/01_hcn/product.con", format="readcon-con"
)
oracle = MetatomicCalculator("bench_data/petmad/pet-mad-s-v1.5.0.pt")
gp = GaussianProcess(uncertainty="map")

session = GPNEBSession.from_endpoints(
    reactant,
    product,
    n_intermediate=production_baker_nimages(),
    oracle=oracle,
    gp=gp,
    **production_baker_high_level_kwargs(),
)
converged = session.compute(fmax=0.0514221, steps=500)
result = session.result
```

The high-level helper sets the model profile, acquisition, climbing, MMF,
IDPP, and verbosity options. `production_baker_gpneb_config()` returns the
corresponding low-level C++ configuration. This Python example uses the
local ASE interface; the publication runtime and its full settings are
defined by the reproducer configuration above.


<a id="sec:bench"></a>

## Benchmarking

An A/B benchmark comparison script compares the current branch against a base
branch (default: `main`) using [ASV](https://asv.readthedocs.io/) and
[asv-spyglass](https://github.com/airspeed-velocity/asv_spyglass):

```bash
pixi run -e python bench              # compare HEAD vs main
pixi run -e python -- nim r scripts/bench_compare.nim develop  # explicit base
```

The script (`scripts/bench_compare.nim`) creates isolated `uv` venvs and a
detached git worktree, builds both branches in parallel, then benchmarks
them sequentially. Results are saved in `.asv/results/`.

For GP-OIE campaign logs, `tools/campaign_csv.py` produces a CSV of search
counts, timings, connectivity verdicts and launch provenance. Each run log
needs a `LAUNCH` JSON record from its launcher and an `ARGV` JSON record from
`gprn`, together with the band file named by `--write-con`:

```bash
python3 tools/campaign_csv.py --dir /path/to/runs --output rows.csv
```

The command writes `rows.csv` with one row per run, sorted by dataset and
cell. It preserves an existing output when an input record is incomplete.
The `true_force_independent` column recomputes a maximum atomic force norm
from the stored climbing-image forces. It is an arithmetic cross-check of
that record; a physical validation requires its own oracle measurements.
Relative band paths are resolved beside their run log. The `cpu` column
counts distinct logical CPUs in the launch affinity, including SMT siblings.


<a id="sec:linalg"></a>

## Linear Algebra Backends

The nine dense linear-algebra functions used by the GPR core are abstracted
behind `gpr::linalg`: Cholesky factorization; forward and backward vector and
matrix solves; a forward matrix solve that returns columnwise squared norms;
the Cholesky inverse; trace product; and half log-determinant. This lets
backends be compared without modifying the GPR core. Select one at configure
time:

```bash
meson setup builddir -Dlinalg_backend=eigen      # default -- Eigen, optionally with OpenBLAS
meson setup builddir -Dlinalg_backend=cholmod    # CHOLMOD + Eigen
meson setup builddir -Dlinalg_backend=stdpar     # direct CBLAS/LAPACKE + C++17 parallel STL (needs TBB)
meson setup builddir -Dlinalg_backend=kokkos     # KokkosKernels -- portable CPU/GPU
meson setup builddir -Dlinalg_backend=cusolver   # cuSOLVER/cuBLAS -- NVIDIA GPU
meson setup builddir -Dlinalg_backend=scalapack  # ScaLAPACK + MPI -- distributed CPU
meson setup builddir -Dlinalg_backend=slate      # SLATE tile DAG + MPI -- distributed CPU/GPU
```

`-Duse_openblas=true` adds OpenBLAS to the `eigen` backend. In builds with
UMA or metatomic, `libopenblas.a` is linked statically with its `cblas_*`
symbols hidden, and the `libopenblas` DT_NEEDED entry is removed from
libira, so torch AOTI keeps its own `cblas_sgemm_batch`.

| Backend | Header | Runtime needs |
|---|---|---|
| `eigen` | `EigenBackend.h` | Eigen (optionally OpenBLAS) |
| `cholmod` | `CholmodBackend.h` | CHOLMOD + Eigen |
| `stdpar` | `StdParBackend.h` | CBLAS + LAPACKE + TBB |
| `kokkos` | `KokkosBackend.h` | Kokkos + KokkosKernels |
| `cusolver` | `CusolverBackend.h` | CUDA runtime + cuSOLVER |
| `scalapack` | `ScalapackBackend.h` | MPI + ScaLAPACK (runtime dlopen) |
| `slate` | `SlateBackend.h` | MPI + SLATE tile DAG |

All backends operate on the existing `EigenMatrix` (ColMajor) data type.
Data movement depends on the backend and operation. Kokkos GPU paths deep-copy
Eigen buffers to device memory and back. cuSOLVER reuses device-buffer capacity,
but its dense factor and solve functions upload the supplied Eigen operands;
the GPR matrices are not resident on the GPU across those calls. The
distributed backends (`scalapack`, `slate`) activate MPI automatically
(`-Duse_mpi=true`) and each rank sets BLAS to one thread by default.


<a id="sec:docs"></a>

## Documentation

The documentation is published at
[theochemui.github.io/gpridge](https://theochemui.github.io/gpridge/):
tutorials (a GP dimer in Python, a `gprn` band, a UMA band and dimer
on HCN, a periodic Pt(111) Morse band), how-to guides (install, HPC,
EasyBuild, reproducing the paper), the theory, the `gprn`, `gprd` and
TOML references, and the Python, Fortran and C++ APIs. The C++ headers are
also browsable as a standalone
[Doxygen tree](https://theochemui.github.io/gpridge/api-cpp/index.html).

The site is built with Sphinx (Shibuya theme) from the org sources under
`docs/orgmode/`, with the C++ API generated via Doxygen + doxyrest:

```bash
pixi run -e docs docbld
# Serve locally
pixi run -e docs srv_docs
```


<a id="sec:citation"></a>

# Citation

The GPRidge preprint describes the path searches and shared-observation
handoff to the dimer: [arXiv:2611.20591](https://arxiv.org/abs/2611.20591). Cite it alongside the
software release used for your calculation. The references below describe
the molecular implementation, pruning method and reproduction data:

**[1]** R. Goswami, M. Masterov, S. Kamath, A. Peña-Torres, and H. Jónsson,
"Efficient Implementation of Gaussian Process Regression Accelerated Saddle
Point Searches with Application to Molecular Reactions," *J. Chem. Theory
Comput.* **21**, 7935 (2025), doi: [10.1021/acs.jctc.5c00866](https://doi.org/10.1021/acs.jctc.5c00866).

**[2]** R. Goswami and H. Jónsson, "Adaptive Pruning for Increased Robustness
and Reduced Computational Overhead in Gaussian Process Accelerated Saddle Point
Searches," *ChemPhysChem* **27**, e202500730 (2026), doi: [10.1002/cphc.202500730](https://doi.org/10.1002/cphc.202500730).

**[3]** R. Goswami, M. Masterov, S. Kamath, A. Peña-Torres,
A. L. Vishart, T. Bligaard, and H. Jónsson, "GPRidge: Gaussian-process
Accelerated Calculations of Minimum Energy Paths and First-order Saddle
Points," Nov. 2026, arXiv: [arXiv:2611.20591](https://arxiv.org/abs/2611.20591)
(physics.chem-ph; cond-mat.mtrl-sci; physics.comp-ph).

**[4]** R. Goswami, M. Masterov, S. Kamath, A. Peña-Torres, A. L. Vishart,
T. Bligaard, and H. Jónsson, "GPRidge: reproducible Gaussian process saddle
searches and performance comparisons," Zenodo, 2026,
doi: [10.5281/zenodo.23776354](https://doi.org/10.5281/zenodo.23776354).

```bibtex
@misc{goswami2026gpridge,
  author        = {Goswami, Rohit and Masterov, Maxim and Kamath, Satish and
                   Pe{\~n}a-Torres, Alejandro and Vishart, Andreas Lynge and
                   Bligaard, Thomas and J{\'o}nsson, Hannes},
  title         = {{GPRidge}: {Gaussian}-process Accelerated Calculations of
                   Minimum Energy Paths and First-order Saddle Points},
  year          = {2026},
  eprint        = {2611.20591},
  archiveprefix = {arXiv},
  primaryclass  = {physics.chem-ph},
  url           = {https://arxiv.org/abs/2611.20591},
}

@article{goswami2025efficient,
  author  = {Goswami, Rohit and Masterov, Maxim and Kamath, Satish
             and Pe{\~n}a-Torres, Alejandro and J{\'o}nsson, Hannes},
  title   = {Efficient Implementation of {G}aussian Process Regression
             Accelerated Saddle Point Searches with Application to
             Molecular Reactions},
  journal = {Journal of Chemical Theory and Computation},
  year    = {2025},
  month   = aug,
  volume  = {21},
  number  = {16},
  pages   = {7935--7943},
  doi     = {10.1021/acs.jctc.5c00866}
}

@article{goswami2025adaptive,
  author  = {Goswami, Rohit and J{\'o}nsson, Hannes},
  title   = {Adaptive Pruning for Increased Robustness and Reduced Computational
             Overhead in {G}aussian Process Accelerated Saddle Point Searches},
  journal = {ChemPhysChem},
  year    = {2026},
  month   = feb,
  volume  = {27},
  number  = {4},
  pages   = {e202500730},
  doi     = {10.1002/cphc.202500730}
}

@misc{goswami2026gpridgepreprint,
  author        = {Goswami, Rohit and Masterov, Maxim and Kamath, Satish and
                   Pe{\~n}a-Torres, Alejandro and Vishart, Andreas Lynge and
                   Bligaard, Thomas and J{\'o}nsson, Hannes},
  title         = {{GPRidge}: Gaussian-process Accelerated Calculations of
                   Minimum Energy Paths and First-order Saddle Points},
  year          = {2026},
  month         = nov,
  eprint        = {2611.20591},
  archivePrefix = {arXiv},
  primaryClass  = {physics.chem-ph},
  doi           = {10.48550/arXiv.2611.20591},
  url           = {https://arxiv.org/abs/2611.20591}
}

@misc{goswami2026gpridgedata,
  author       = {Goswami, Rohit and Masterov, Maxim and Kamath, Satish and
                  Pe{\~n}a-Torres, Alejandro and Vishart, Andreas Lynge and
                  Bligaard, Thomas and J{\'o}nsson, Hannes},
  title        = {{GPRidge}: reproducible {G}aussian process saddle searches
                  and performance comparisons},
  year         = {2026},
  month        = oct,
  doi          = {10.5281/zenodo.23776354},
  howpublished = {Zenodo},
  note         = {Dataset, version 2026.10.29}
}
```


<a id="sec:contributing"></a>

# Contributing

Run the `prek` hooks on all files before you open a pull request:

```bash
uvx prek -a
```

To run the same hooks on every commit, install them as a `git` hook:

```bash
uvx prek install
```

See [CONTRIBUTING](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md).


<a id="sec:license"></a>

# License

[MIT](https://opensource.org/licenses/MIT).
