# spack-packages pull request

File this against `develop` on https://github.com/spack/spack-packages.
Do not open it from this checkout. The patch is the `git format-patch`
of one commit that adds the files under
`repos/spack_repo/builtin/packages/` (note that upstream directory names
use underscores for hyphenated packages: `readcon_core`, `readcon_db`,
`rgsaddle_headers`).

## Title

gpridge: new package (with companion dependencies)

## Body

<!--
Remember that `spackbot` can help with your PR in multiple ways:
- `@spackbot help` shows all the commands that are currently available
- `@spackbot fix style` tries to push a commit to fix style issues in this PR
- `@spackbot re-run pipeline` runs the pipelines again, if you have write access to the repository
-->

### Summary

Add `gpridge`, a Meson package for GP-accelerated nudged-elastic-band and
dimer searches (C++ library `libgpr_optim`, Fortran 2018 module `gpr_optim`,
Python module `gpr_optim`, and drivers `gprd` and `gprn`). The software
paper is arXiv:2611.20591 (https://arxiv.org/abs/2611.20591). Documentation:
https://theochemui.github.io/gpridge/

Versions:
- `0.7.0` (`v0.7.0` tag archive pinned by verified SHA-256 `eff841125be981edf9153ca372ba9dda6d7a74ed37ce9bcc51e8b8b1047e53c9`, commit `d6590769a72888524bed82d447e5546a121ad461`)
- `develop` (git branch `develop`)

Maintainer: `HaoZeke`. License: `MIT`.

### Variants

| Variant | Default | Meson option / effect |
| --- | --- | --- |
| `linalg` | `eigen` | `linalg_backend` (`eigen`, `cholmod`, `cusolver`, `kokkos`, `stdpar`, `scalapack`, `slate`) |
| `blas` | `openblas` | `use_openblas`, via `blas`/`lapack` virtuals (`openblas`, `flexiblas`, `netlib`) |
| `mpi` | off | `use_mpi` (`+mpi` with default `linalg=eigen` selects `scalapack`) |
| `hdf5` | on | `use_hdf5` (`hdf5@1.12: ~mpi+shared` for `H5Fis_accessible`) |
| `drivers` | on | `with_drivers` (`gprd` and `gprn`) |
| `python` | off | `with_python` (`python@3.11:`, `py-nanobind@2.10:`, `py-numpy@2:`, `extends("python")`) |
| `fortran` | on | Compiles and installs `libgpridge_fortran.a` and `gpr_optim.mod` |
| `rgmin` | required (`~rgmin` conflicts) | `use_rgmin=enabled` (`rust@1.88:`, `llvm+clang` for bindgen) |
| `anneal` | on when `+rgmin` | `use_anneal` (`cbindgen@0.29:` from Spack) |
| `readcon` | on | `use_readcon` |
| `readcon_db` | on when `+readcon` | `use_readcon_db` |
| `ira` | on when `+drivers` | `with_ira` |
| `highway` | off | `use_highway` (`highway@1.2:`) |
| `openmp` | off | `use_openmp` |
| `stdpar` | off | `use_stdpar` (`tbb`) |
| `capnp` | off | `use_capnp` (`capnproto@1.3:1`) |
| `uma` | off | `use_rgpot_uma` (requires `+capnp`, `blas=flexiblas` or `netlib`, `py-torch@2.3:`, `py-metatensor-torch@0.8:`, `py-metatomic-torch@0.1:`, `patchelf`, `binutils`) |
| `metatomic` | off | `use_rgpot_metatomic` (`blas=flexiblas` or `netlib`, PyTorch/metatensor/metatomic stack) |
| `xtb` | off | `use_rgpot_xtb` (`xtb@6.6:`) |
| `mopac` | off | `use_rgpot_mopac` (runtime `dlopen` of `libmopacc`) |
| `nwchem` | off | `use_rgpot_nwchem` (requires `+capnp`) |
| `skala` | off | `use_rgpot_skala` (requires `+capnp +nwchem`) |
| `lammps` | off | `use_lammps` (requires `+capnp`) |
| `chemfiles` | off | `use_chemfiles` (`chemfiles@0.10:`) |
| `ceres` | off | `use_ceres` (`ceres-solver`) |
| `cuda` | off | `CudaPackage` (`cuda_arch`; requires `linalg=kokkos` or `cusolver`) |
| `rocm` | off | `ROCmPackage` (`amdgpu_target`; requires `linalg=kokkos` and `rocsolver`) |
| `simd` | `default` | `simd_baseline` (`default`, `x86-64-v3`, `x86-64-v2`, `native`, `none`) |

Stand-alone install tests (`spack test run gpridge`):
- `test_capi_smoke`: compiles and runs `packaging/conda/smoke.c` via `pkg-config`
- `test_capi_consumer`: compiles and runs `examples/capi_neb_muller_brown.c` (C99 strict flags)
- `test_cmake_consumer`: configures, builds, and runs `packaging/native/cmake` via `find_package(gpr_optim)`
- `test_fortran_consumer`: compiles and runs `examples/fortran_neb_muller_brown.f90` against `gpr_optim.mod` and `libgpridge_fortran.a`
- `test_python_smoke`: verifies `gpr_optim.check_abi()` and `python3 -m gpr_optim.wheel_smoke` when `+python`
- `test_driver_help`: checks `gprd --help` and `gprn --help`
- `test_lj_pentamer`: runs `gprn` on the built-in Lennard-Jones pentamer band

### Companion recipes

These projects are not in `spack-packages` yet. This commit adds companion recipes. Anneal, IRA, readcon-core, readcon-db, rgmin, and rgsaddle-headers are the revisions pinned by `subprojects/*.wrap`. linkcell, minimage, and rgpot are not: each of those bullets names the recipe archive and the wrap revision. Recipes were checked with `spack install` and `spack audit packages` when added; where a bullet says the archive sha256 is checked, `spack install` has not been re-run since that bump:

- `anneal@0.12.0` (`ace7218b814953965e311371d32afe4011691aa9`; the archive sha256 is checked, `spack install` has not been re-run since the bump from `071a501b6`)
- `ira@2.2.0` (`4bfee92d9cb3e5fced982549646cd2d2a04dac97`, `Apache-2.0 OR GPL-3.0-or-later`)
- `linkcell@0.4.3` (recipe `f345776edab1259a6cd6401da4ed1ca5d75ccb03`; wrap `36ae8eb7ec071bcbaa2f70990c9ebe418169a5a1`; the archive sha256 is checked, `spack install` has not been re-run since the bump from 0.4.0)
- `minimage@0.2.0` (recipe `78246fa3e9bdd1c392560674125189de790eaa1a`; wrap `af5ae544a5016a5fe14f5fb09fa8d3de8a81b6fb`)
- `readcon-core@0.23.2` (`524d878f93539f19e442490c934b53e2d96758db` + `frame-energy.patch`, `local-dynamic-staticlib.patch`)
- `readcon-db@0.2.1` (`8c09078ef55210d5272bb0ca812c3d2ad25be2c8` + `local-dynamic-staticlib.patch`)
- `rgmin@0.6.0` (`2e77a578a9967d1ca28b9951c6c957229863d5ab`; the archive sha256 is checked, `spack install` has not been re-run since the revision bump from `4ee5151f437380ae0f47ea18d289e9e9d0117157`)
- `rgpot@3.7.0` (recipe `eb3576308e9d31df8ebfc573c206ebe3da69805d` + 5 recipe patches; wrap `4a5a73212d650c73733c6b6751bc6d3d84675120`)
- `rgsaddle-headers@0.6.0` (recipe `e75745f73d75297dcf7ec96d1aacaac17ed294d2`; wrap `e75745f73d75297dcf7ec96d1aacaac17ed294d2` + `irc-controls.patch`; gpridge cargo-builds that pin with `--features capi` and links the shared library)

`gpridge` does not declare `depends_on()` on these companion recipes because `rgpot` and `readcon-core` are unconditional `subproject()` calls and several wraps apply local `diff_files` patches that a `pkg-config` match would bypass; `MesonPackage`'s `-Dwrap_mode=nodownload` is overridden with `-Dwrap_mode=default`. Splitting companion packages into separate follow-up PRs is straightforward.

### Checks

- `spack style` / `ruff check` & `ruff format --check` (line-length 99) + `vermin -t=3.6-`
- `spack audit packages` on `gpridge` and all 9 companion packages
- `spack spec` across default, `+python +capnp +highway`, `+mpi`, `+uma +metatomic blas=flexiblas`, and `linalg=stdpar`
- `spack install` of all 9 companion packages, `gpridge@0.7.0` (verified via local mirror staging the `v0.7.0` archive while the repository is private), and `gpridge@develop +python +capnp +highway`
- `spack verify libraries` across all installed packages
- `spack test run` on `gpridge@0.7.0` (6 passed, 1 skipped) and `gpridge@develop +python +capnp +highway` (7 passed)
