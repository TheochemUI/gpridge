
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
    4.  [Benchmarking](#sec:bench)
    5.  [NEB Command-Line Driver](#sec:neb-cli)
    6.  [Standalone GP Usage](#sec:standalone-gp)
    7.  [Linear Algebra Backends](#sec:linalg)
    8.  [Documentation](#sec:docs)
2.  [Citation](#sec:citation)
3.  [Contributing](#sec:contributing)
4.  [License](#sec:license)


<a id="sec:about"></a>

# About

-   A C++ library (with Python bindings) implementing Gaussian Process Regression
    (GPR) algorithms for saddle point searches on potential energy surfaces
-   Port of the original MATLAB GPR-dimer, with pluggable linear algebra backends
    for portable CPU and GPU execution
-   [![img](https://github.com/TheochemUI/gpr_optim/actions/workflows/c-cpp.yml/badge.svg)](https://github.com/TheochemUI/gpr_optim/actions/workflows/c-cpp.yml)
    [![img](https://github.com/TheochemUI/gpr_optim/actions/workflows/docbuilder.yml/badge.svg)](https://github.com/TheochemUI/gpr_optim/actions/workflows/docbuilder.yml)


<a id="sec:features"></a>

## Features

-   GPR-accelerated dimer method for saddle point searches
-   Standalone `GaussianProcessRegression` for joint energy/force prediction
-   Pluggable linear algebra backends (Eigen, OpenBLAS, KokkosKernels, cuSOLVER,
    C++17 parallel STL, ScaLAPACK/MPI, SLATE/MPI)
-   Python bindings via [nanobind](https://github.com/wjakob/nanobind) with
    [ASE](https://wiki.fysik.dtu.dk/ase/) calculator integration
-   HDF5 output via [HighFive](https://github.com/BlueBrain/HighFive)
-   Serialization via [Cap'n Proto](https://capnproto.org/)


<a id="sec:build"></a>

## Build


<a id="sec:build:pixi"></a>

### Pixi

    pixi shell
    meson setup builddir
    meson compile -C builddir

A release build:

    meson setup builddir --buildtype=release --optimization=3


<a id="sec:build:python"></a>

### Python

Not yet on PyPI; build the wheel from source:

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

### Python production board defaults

```python
from gpr_optim import production_baker_gpneb_config, production_baker_high_level_kwargs
from gpr_optim.neb import GPNEB

cfg = production_baker_gpneb_config()  # GPRD_ZBL + MaxVariance + quiet
# High-level driver (pass kwargs; driver default acquisition is historical):
neb = GPNEB(images, oracle=petmad, gp=gp, **production_baker_high_level_kwargs())
```

Package version tracks the C++ project (`0.3.0`). Build wheels with
`pixi run -e python build` (see also `build-slate` for native `gprn`).


The recorded quality board is **classic Cartesian joint [E,F] GP-OIE**, not
the Flux residual / MMF / nimages-18 harness under `bench/elja/examples/baker_flux_full/`.

```bash
# Build gprn (single entrypoint for metatomic + SLATE; run on a build host):
pixi run -e scalapack build-slate
# Binary: build-slate-real/gprn

# Determinism environment. --metatomic-deterministic true aborts on CUDA
# without CUBLAS_WORKSPACE_CONFIG, and mixing torch builds across pixi envs
# makes metatomic fail to find the device; pin one env.
export ENV_DIR=.pixi/envs/gpu-scalapack
export PATH="$ENV_DIR/bin:$PATH"
export LD_LIBRARY_PATH="$ENV_DIR/lib:$LD_LIBRARY_PATH"
for sub in torch/lib metatensor/lib metatomic/torch/torch-2.8/lib vesin/lib; do
  for sp in "$ENV_DIR"/lib/python3.*/site-packages; do
    [ -d "$sp/$sub" ] && export LD_LIBRARY_PATH="$sp/$sub:$LD_LIBRARY_PATH"
  done
done
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MKL_DYNAMIC=FALSE HDF5_USE_FILE_LOCKING=FALSE
export OMPI_MCA_btl=tcp,self OMPI_MCA_pml=ob1

# Production cell (swap 01_hcn for any of the 24 labels). Every flag below is
# load-bearing: the board does not reproduce without the band parameters, and
# --spring-constant defaults to 0.1 rather than the 9.72 the board uses.
./build-slate-real/gprn \
    --reactant bench_data/baker/endpoints/01_hcn/reactant.con \
    --product bench_data/baker/endpoints/01_hcn/product.con \
    --nimages 8 --converged-force 0.05 --max-iterations 1000 \
    --climbing-image true --idpp true --sidpp true --sidpp-geodesic true \
    --geometric-spring false --use-mmf false --mmf-perturb 0.05 \
    --potential metatomic \
    --model bench_data/petmad/pet-mad-v1.1.0.pt \
    --device cuda \
    --metatomic-rotations 1 --metatomic-so3-policy raw \
    --metatomic-uncertainty 1.0 --metatomic-deterministic true \
    --spring-constant 9.72 --spring-constant-min 0.972 \
    --uncertainty-mode map --hyperparameter-mode scg \
    --hyperparameter-objective loo \
    --gp-hssvd true --gp-no-output-norm true \
    --inner-unc-relative 0.5 --endpoint-assign false \
    --ls-prior true --rho-trust true \
    --acquisition max_variance --gp-model-profile gprd_zbl \
    --gp-zbl-prior-mean true --gp-learn-noise true --seed-full-chain true \
    --oie-fixed-point-measured-step true \
    --oie-fixed-point-reparam false --oie-hook-reparam false \
    --band-refinements 1 --first-attempt-wall-seconds 180
```

The model is the archived PET-MAD **v1.1.0** pinned by
[BAKER24_CONTRACT.org](bench/BAKER24_CONTRACT.org), not `pet-mad-s-v1.5.0.pt`:
the reference barriers in `baker_bench.csv` were generated on v1.1.0, so a
different checkpoint is a different potential energy surface and a different
barrier. This argv is the same one `bench/fireworks/scripts/baker_firetasks.py`
(`run_guide_argv`) builds for the campaign; keep the two in step.

`--band-refinements 1` is what makes the board reach **24/24 on reference on
both CPU and CUDA**. The climbing-image criterion certifies the climbing image
alone, so at 8 images a band kinked at the ridge can settle on a first-order
saddle that is not the one on the minimum energy path. After convergence the
CI-adjacent perpendicular true force is checked against a 1.0 eV/A tier
(`--band-certificate-force-scale`); a band that fails it is under-resolved and
is searched once more at 16 images. Measured across the Baker board the tier
separates every on-reference saddle (worst CI neighbour <= 0.775 eV/A) from
every off-path one (>= 1.7). `--first-attempt-wall-seconds 180` lets a band
that grinds without converging (17_claisen at 8 images) yield to that
refinement instead of spending the whole cell.

Alternate builds (`meson setup builddir`, CMake) are supported for library
work; for **board-comparable** `gprn` results use `pixi run -e scalapack build-slate`
so the SLATE + metatomic stack matches the documented production path.

## Benchmarking

An A/B benchmark comparison script compares the current branch against a base
branch (default: `main`) using [ASV](https://asv.readthedocs.io/) and
[asv-spyglass](https://github.com/airspeed-velocity/asv-spyglass):

    pixi run -e python bench              # compare HEAD vs main
    pixi run -e python -- nim r scripts/bench_compare.nim develop  # explicit base

The script (`scripts/bench_compare.nim`) creates isolated `uv` venvs and a
detached git worktree, builds both branches in parallel, then benchmarks them
sequentially. Results are saved in `.asv/results/`.


<a id="sec:neb-cli"></a>

## NEB Command-Line Driver

`gprn` runs the GP-accelerated NEB chain search from two endpoint `.con`
files. It is built alongside the test suite:

    meson setup builddir -Dwith_tests=true
    meson compile -C builddir
    ./builddir/gprn --reactant r.con --product p.con --potential lj

Every flag, its default, and its type are listed in
[docs/cli_reference.md](docs/cli_reference.md); the precedence between CLI
flags and a `params.capnp` config file (`--config`) is in
[docs/configuration.md](docs/configuration.md).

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

The 7 hot-path linear algebra operations (Cholesky, triangular solves, inverse,
trace-product, log-determinant) are abstracted behind `gpr::linalg` free
functions so that different backends can be compared without modifying the GPR
core.  Select one at configure time:

    meson setup builddir -Dlinalg_backend=eigen      # default -- Eigen (+ OpenBLAS via -Duse_openblas=true)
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

All backends operate on the existing `EigenMatrix` (ColMajor) data type.  GPU
backends copy data to device, compute, and copy back.  The distributed backends
(`scalapack`, `slate`) activate MPI automatically (`-Duse_mpi=true`) and each
rank sets BLAS to one thread by default.


<a id="sec:docs"></a>

## Documentation

Documentation is built with Sphinx (Shibuya theme) and includes C++ API
reference generated via Doxygen + doxyrest:

    pixi run -e docs setup-doxyrest
    pixi run -e docs docbld
    # Serve locally
    pixi run -e docs srv_docs


<a id="sec:citation"></a>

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
