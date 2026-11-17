
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/branding/gpridge-logo-dark.svg">
    <img src="assets/branding/gpridge-logo.svg" alt="gpridge" width="420">
  </picture>
</p>

**gpridge** -- Gaussian process ridge walking for saddle point searches on potential energy surfaces

# Table of Contents

1.  [About](#sec:about)
    1.  [Features](#sec:features)
    2.  [Build](#sec:build)
        1.  [Pixi](#sec:build:pixi)
        2.  [Python](#sec:build:python)
    3.  [Running Tests](#sec:tests)
        1.  [C++](#sec:tests:cpp)
        2.  [Python](#sec:tests:python)
    4.  [Baker-24 production board](#sec:baker-production)
        1.  [Python API board settings](#sec:baker-python)
    5.  [NEB Command-Line Driver](#sec:neb-cli)
    6.  [Benchmarking](#sec:bench)
    7.  [Standalone GP Usage](#sec:standalone-gp)
    8.  [Linear Algebra Backends](#sec:linalg)
    9.  [Documentation](#sec:docs)
2.  [Citation](#sec:citation)
3.  [Contributing](#sec:contributing)
4.  [License](#sec:license)


<a id="sec:about"></a>

# About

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


<a id="sec:build"></a>

## Build


<a id="sec:build:pixi"></a>

### Pixi

    pixi shell
    meson setup builddir
    meson compile -C builddir

A release build in a separate build directory:

    meson setup build-release --buildtype=release --optimization=3
    meson compile -C build-release


<a id="sec:build:python"></a>

### Python

    pixi run -e python build


<a id="sec:tests"></a>

## Running Tests


<a id="sec:tests:cpp"></a>

### C++

    meson setup bbdir -Dwith_tests=true --buildtype=debug
    meson test -C bbdir


<a id="sec:tests:python"></a>

### Python

    pixi run -e python test


<a id="sec:bench"></a>



<a id="sec:baker-production"></a>

## Baker-24 production board

<a id="sec:baker-python"></a>

### Python API board settings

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

The high-level helper sets the model profile, acquisition, climbing, MMF, IDPP, and verbosity options.
`production_baker_gpneb_config()` returns the corresponding low-level C++ configuration.
This Python example uses the local ASE interface; the publication runtime and its full
settings are defined by the reproducer configuration above.

The Python package version follows the C++ project version. Build wheels with
`pixi run -e python build` (see also `build-slate` for native `gprn`).


The Baker and Birkholz publication panels use the ScaLAPACK runtime through
[gpridge_repro](https://github.com/HaoZeke/gpridge_repro). Its
[pinned Elja configuration](https://github.com/HaoZeke/gpridge_repro/blob/main/umaRuns/config/native_verified_5f1f7f754.yaml)
records the source, runtime, parameters, and independent validation. The
[verification record](https://github.com/HaoZeke/gpridge_repro/tree/main/analysis/elja_panels/5f1f7f754)
contains all 24 Baker and 20 Birkholz results.

The example below runs one PET-MAD search.
The model can be downloaded with
`pixi run -e petmad-assets prepare-petmad-model`. The endpoint files are
in `bench_data/baker/endpoints/`. This diagnostic example uses PET-MAD;
the publication configurations above specify the UMA calculations.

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

## Benchmarking

An A/B benchmark comparison script compares the current branch against a base
branch (default: `main`) using [ASV](https://asv.readthedocs.io/) and
[asv-spyglass](https://github.com/airspeed-velocity/asv_spyglass):

    pixi run -e python bench              # compare HEAD vs main
    pixi run -e python -- nim r scripts/bench_compare.nim develop  # explicit base

The script (`scripts/bench_compare.nim`) creates isolated `uv` venvs and a
detached git worktree, builds both branches in parallel, then benchmarks them
sequentially. Results are saved in `.asv/results/`.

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


<a id="sec:neb-cli"></a>

## NEB Command-Line Driver

`gprn` runs the GP-accelerated NEB chain search from two endpoint `.con`
files. A top-level build includes the drivers without requiring the test
suite. This configuration also enables TOML and binary configuration files:

    meson setup build-cli -Dwith_drivers=enabled -Duse_readcon=true \
        -Duse_capnp=true -Drgpot:with_rpc=true
    meson compile -C build-cli
    ./build-cli/gprn --reactant r.con --product p.con --potential lj

Every flag, its default, and its type are listed in
[docs/cli_reference.md](docs/cli_reference.md); the precedence between CLI
flags and a `params.capnp` config file (`--config`) is in
[docs/configuration.md](docs/configuration.md).
The file `schema/params.capnp` defines the binary schema. HDF5 output is
enabled by default; `-Duse_hdf5=false` builds without it.

Optional NWChem oracle (libnwchemc via rgpot NWChemPot), shared by `gprd`
and `gprn`:

    meson setup builddir -Duse_rgpot_nwchem=true -Duse_capnp=true -Duse_readcon=true
    export NWCHEMC_LIBRARY=/path/to/libnwchemc.so   # or RGPOT_NWCHEMC_ENGINE
    ./builddir/gprd --pos pos.con --orient dir.dat --config params.bin \
      --potential nwchem --nwchem-basis sto-3g --nwchem-theory dft \
      --nwchem-dft-xc b3lyp --nwchem-multiplicity 2

DFT open-shell runs need `--nwchem-multiplicity` (not `scf-type uhf`); dual-RRR
is disabled automatically for this potential. See `docs/cli_reference.md` and
`bench/elja/examples/hermes_nwchem/`.

Optional LAMMPS oracle (liblammpc via `liblammps_engine.so`), shared by
`gprd` and `gprn`. The plugin is built with `-Duse_capnp=true`. It does not
link LAMMPS; point `LAMMPC_LIBRARY` at an embed build of lammpc:

    export LAMMPC_LIBRARY=/path/to/liblammpc.so
    ./builddir/gprd --pos examples/lammps/saddle.con \
      --orient examples/lammps/orient.dat \
      --potential lammps --lammps-params examples/lammps/lj-cut.params \
      --gp-nonperiodic true

Optional CP2K oracle (libcp2k via `libcp2k_engine.so`), shared by `gprd` and
`gprn`. The plugin is built with `-Duse_capnp=true` and does not link CP2K;
it loads rgpot's libcp2k shim `libcp2kc_rgpot.so` (rgpot `-Dwith_cp2k=enabled`).
The default deck is PBE, DZVP-MOLOPT-SR-GTH and GTH-PBE at 650/70 Ry with UKS;
a `cp2k` arm in `--potential-config` replaces it:

    export CP2KC_LIBRARY=/path/to/libcp2kc_rgpot.so
    export CP2K_DATA_DIR=/path/to/cp2k/data
    ./builddir/gprd --pos pos.con --orient dir.dat \
      --potential cp2k --cp2k-eps-scf 1e-9 --cp2k-max-scf 30

`-Duse_cp2k=enabled` registers `test_cp2k_engine`, a diamond Si8 single point
through the arm, under that environment.


<a id="sec:standalone-gp"></a>

## Standalone GP Usage

For ASE workflows, use `gpr_optim.gp.GaussianProcess` directly. It is both a
trainable GP and an ASE calculator:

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


<a id="sec:linalg"></a>

## Linear Algebra Backends

The nine dense linear-algebra functions used by the GPR core are abstracted
behind `gpr::linalg`: Cholesky factorization; forward and backward vector and
matrix solves; a forward matrix solve that returns columnwise squared norms;
the Cholesky inverse; trace product; and half log-determinant. This lets
backends be compared without modifying the GPR core. Select one at configure
time:

    meson setup builddir -Dlinalg_backend=eigen      # default -- Eigen (+ OpenBLAS via -Duse_openblas=true; UMA/metatomic static-includes libopenblas.a, hides cblas_*, and drops libira DT_NEEDED libopenblas so torch AOTI keeps cblas_sgemm_batch)
    meson setup builddir -Dlinalg_backend=cholmod    # CHOLMOD + Eigen
    meson setup builddir -Dlinalg_backend=stdpar      # direct CBLAS/LAPACKE + C++17 parallel STL (needs TBB)
    meson setup builddir -Dlinalg_backend=kokkos      # KokkosKernels -- portable CPU/GPU
    meson setup builddir -Dlinalg_backend=cusolver    # cuSOLVER/cuBLAS -- NVIDIA GPU
    meson setup builddir -Dlinalg_backend=scalapack   # ScaLAPACK + MPI -- distributed CPU
    meson setup builddir -Dlinalg_backend=slate       # SLATE tile DAG + MPI -- distributed CPU/GPU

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
<td class="org-left"><code>cholmod</code></td>
<td class="org-left"><code>CholmodBackend.h</code></td>
<td class="org-left">CHOLMOD + Eigen</td>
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

<tr>
<td class="org-left"><code>scalapack</code></td>
<td class="org-left"><code>ScalapackBackend.h</code></td>
<td class="org-left">MPI + ScaLAPACK (runtime dlopen)</td>
</tr>

<tr>
<td class="org-left"><code>slate</code></td>
<td class="org-left"><code>SlateBackend.h</code></td>
<td class="org-left">MPI + SLATE tile DAG</td>
</tr>
</tbody>
</table>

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
TOML references, and the Python, Fortran and C++ APIs. The C++ headers are also browsable as
a standalone [Doxygen tree](https://theochemui.github.io/gpridge/api-cpp/index.html).

The site is built with Sphinx (Shibuya theme) from the org sources under
`docs/orgmode/`, with the C++ API generated via Doxygen + doxyrest:

    pixi run -e docs docbld
    # Serve locally
    pixi run -e docs srv_docs


<a id="sec:citation"></a>

# Citation

If you use this software please cite the following references [1,2,3,4]:

**[1]** R. Goswami, M. Masterov, S. Kamath, A. Peña-Torres, and H. Jónsson,
"Efficient Implementation of Gaussian Process Regression Accelerated Saddle
Point Searches with Application to Molecular Reactions," *J. Chem. Theory
Comput.* **21**, 7935 (2025), doi: [10.1021/acs.jctc.5c00866](https://doi.org/10.1021/acs.jctc.5c00866).

**[2]** R. Goswami and H. Jónsson, "Adaptive Pruning for Increased Robustness
and Reduced Computational Overhead in Gaussian Process Accelerated Saddle Point
Searches," *ChemPhysChem* **27**, e202500730 (2026), doi: [10.1002/cphc.202500730](https://doi.org/10.1002/cphc.202500730).

**[3]** R. Goswami, "Efficient exploration of chemical kinetics," Oct. 2025,
arXiv: [arXiv:2510.21368](https://doi.org/10.48550/arXiv.2510.21368).

**[4]** R. Goswami, M. Masterov, S. Kamath, A. Peña-Torres, A. L. Vishart,
T. Bligaard, and H. Jónsson, "GPRidge: reproducible Gaussian process saddle
searches and performance comparisons," Zenodo, 2026,
doi: [10.5281/zenodo.23776354](https://doi.org/10.5281/zenodo.23776354).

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

    @phdthesis{goswami2025kinetics,
      author = {Goswami, Rohit},
      title  = {Efficient exploration of chemical kinetics},
      year   = {2025},
      month  = oct,
      doi    = {10.48550/arXiv.2510.21368},
      note   = {arXiv:2510.21368}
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


<a id="sec:contributing"></a>

# Contributing

**Do** run `prek` before actually submitting pull requests!

    uvx prek -a

For best results, consider installing the `git` hook as well.

    uvx prek install

See [CONTRIBUTING](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md).


<a id="sec:license"></a>

# License

[MIT](https://opensource.org/licenses/MIT).
