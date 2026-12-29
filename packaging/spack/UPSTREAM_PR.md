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
dimer searches (C++ library `libgpridge`, Fortran 2018 module `gpridge`,
Python module `gpridge`, and drivers `gprd` and `gprn`). The software
paper is arXiv:2611.20591 (https://arxiv.org/abs/2611.20591). Documentation:
https://gpridge.rgoswami.me/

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
| `fortran` | on | Compiles and installs `libgpridge_fortran.a` and `gpridge.mod` |
| `rgmin` | required (`~rgmin` conflicts) | `use_rgmin=enabled` (`rust@1.91.1:`, `llvm+clang` for bindgen) |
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
- `test_cmake_consumer`: configures, builds, and runs `packaging/native/cmake` via `find_package(gpridge)`
- `test_fortran_consumer`: compiles and runs `examples/fortran_neb_muller_brown.f90` against `gpridge.mod` and `libgpridge_fortran.a`
- `test_python_smoke`: verifies `gpridge.check_abi()` and `python3 -m gpridge.wheel_smoke` when `+python`
- `test_driver_help`: checks `gprd --help` and `gprn --help`
- `test_lj_pentamer`: runs `gprn` on the built-in Lennard-Jones pentamer band

### Companion recipes

These projects are not in `spack-packages` yet. This commit adds companion recipes. Anneal, IRA, readcon-core, readcon-db, rgmin, and rgsaddle-headers are the revisions pinned by `subprojects/*.wrap`. linkcell, minimage, and rgpot are not: each of those bullets names the recipe archive and the wrap revision. Recipes were checked with `spack install` and `spack audit packages` when added; where a bullet says the archive sha256 is checked, `spack install` has not been re-run since that bump:

- `anneal@0.12.0` (`ace7218b814953965e311371d32afe4011691aa9`; the archive sha256 is checked, `spack install` has not been re-run since the bump from `071a501b6`)
- `ira@2.2.0` (`4bfee92d9cb3e5fced982549646cd2d2a04dac97`, `Apache-2.0 OR GPL-3.0-or-later`)
- `linkcell@0.4.3` (recipe `f345776edab1259a6cd6401da4ed1ca5d75ccb03`; wrap `216df974b3da24b1adfbb75971521dfbb52aac82`; the archive sha256 is checked, `spack install` has not been re-run since the bump from 0.4.0)
- `minimage@0.3.0` (recipe `e2f7742117aafef0488ddb1c60c3fb1f9aceaa6a`; wrap `3c451b170e8e916a5986337cf81d0dd479a012bd`; the archive sha256 is checked, `spack install` has not been re-run since the bump from 0.2.0)
- `readcon-core@0.23.2` (`524d878f93539f19e442490c934b53e2d96758db` + `frame-energy.patch`, `local-dynamic-staticlib.patch`, `macos-set-len.patch`)
- `readcon-db@0.2.5` (`d7a6d17b1f223afb6437cd812df17257b488f6fc`)
- `rgmin@0.10.0` (`41ab9232e4dd7a78c60b914b9d49c2962bd00e16`; the archive sha256 is checked, `spack install` has not been re-run since the bump)
- `rgpot@3.7.0` (recipe `eafe6c7ad4f24bda096486625962ba43d73ab701` + 5 recipe patches; wrap `90c0717e2b1551972abc6c22e9658992d946fbd0`; the archive has the same files as when `spack install` ran)
- `rgsaddle-headers@1.1.1` (`150b4211379f6dd2563b84f3eaf36f73315213cd`; GPRidge builds the shared library with `--features capi`; the archive sha256 is checked, `spack install` has not been re-run since the bump from 0.8.0)

`gpridge` does not declare `depends_on()` on these companion recipes because `rgpot` and `readcon-core` are unconditional `subproject()` calls and several wraps apply local `diff_files` patches that a `pkg-config` match would bypass; `MesonPackage`'s `-Dwrap_mode=nodownload` is overridden with `-Dwrap_mode=default`. Splitting companion packages into separate follow-up PRs is straightforward.

### Checks

- `spack style` / `ruff check` & `ruff format --check` (line-length 99) + `vermin -t=3.6-`
- `spack audit packages` on `gpridge` and all 9 companion packages
- `spack spec` across default, `+python +capnp +highway`, `+mpi`, `+uma +metatomic blas=flexiblas`, and `linalg=stdpar`
- `spack install` of all 9 companion packages, `gpridge@0.7.0` (verified via local mirror staging the `v0.7.0` archive while the repository is private), and `gpridge@develop +python +capnp +highway`
- `spack verify libraries` across all installed packages
- `spack test run` on `gpridge@0.7.0` (6 passed, 1 skipped) and `gpridge@develop +python +capnp +highway` (7 passed)
