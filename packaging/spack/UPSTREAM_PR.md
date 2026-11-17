# spack-packages pull request

File this against `develop` on https://github.com/spack/spack-packages.
Do not open it from this checkout. The patch is the `git format-patch`
of one commit that adds the files under
`repos/spack_repo/builtin/packages/`.

## Title

gpridge: new package

## Body

<!--
Remember that `spackbot` can help with your PR in multiple ways:
- `@spackbot help` shows all the commands that are currently available
- `@spackbot fix style` tries to push a commit to fix style issues in this PR
- `@spackbot re-run pipeline` runs the pipelines again, if you have write access to the repository
-->

### Summary

Add `gpridge`, a Meson package for GP-accelerated nudged-elastic-band and
dimer searches (C++ library `libgpr_optim`, drivers `gprd` and `gprn`).
The software paper is arXiv:2611.20591
(https://arxiv.org/abs/2611.20591). Documentation:
https://theochemui.github.io/gpridge/

There is no release tag or tarball yet. The package tracks
`version("develop", branch="develop")`. The commented
`version("0.7.0", sha256="REPLACE_WITH_RELEASE_TARBALL_SHA256")` line is
the slot for the first release. The digest is not filled in.

Maintainer: `HaoZeke`. License: MIT.

### Variants

| Variant | Default | Meson option |
| --- | --- | --- |
| `linalg` | `eigen` | `linalg_backend` (`eigen`, `cholmod`, `cusolver`, `kokkos`, `stdpar`, `scalapack`, `slate`) |
| `blas` | `openblas` | `use_openblas`, via the `blas` and `lapack` virtuals (`openblas`, `flexiblas`, `netlib-lapack`) |
| `mpi` | off | `use_mpi` |
| `hdf5` | on | `use_hdf5` (HDF5 >= 1.12, `~mpi`, because `H5Fis_accessible` is required and the default HDF5 variant would pull MPI) |
| `drivers` | on | `with_drivers` |
| `python` | off | `with_python` (Python >= 3.11, `py-nanobind@2.10:`, `py-numpy@2:`) |
| `rgmin` | on | `use_rgmin` (Rust >= 1.88, libclang for bindgen) |
| `anneal` | on when `+rgmin` | `use_anneal` (cbindgen 0.29.4 installed in the build stage; the builtin cbindgen recipe stops at 0.29.0) |
| `readcon` | on | `use_readcon` |
| `ira` | on when `+drivers` | `with_ira` |
| `highway` | off | `use_highway` |
| `openmp` | off | `use_openmp` |

`gpridge +mpi` keeps `linalg=eigen` in the spec and selects ScaLAPACK at
configure time. Meson rejects `use_mpi=true` for any other backend.
`linalg=scalapack` and `linalg=slate` require `+mpi`. `linalg=cholmod`,
`cusolver`, `kokkos` and `stdpar` conflict with `+mpi`. `linalg=stdpar`
requires the OpenBLAS provider (CBLAS and LAPACKE) and `intel-tbb`.
Eigen is pinned to `@3.4` (the project wants Eigen >= 3.4 and < 4; newer
Spack Eigen is 5.x).

Stand-alone tests: `test_driver_help` (`gprd` / `gprn --help`) and
`test_lj_pentamer` (the Lennard-Jones pentamer band from the project
tutorial). Run them with `spack test run gpridge`. `spack install
--test=root` runs the build-time Meson `test` target (`check`). The
recipe configures `-Dwith_tests=false`, so that target is the subproject
tests Meson still registers.

Cargo 1.91 hands C build scripts a fifo jobserver that GNU make 4.3
rejects, so the recipe depends on `gmake@4.4:` and sets
`CMAKE_GENERATOR=Ninja`. When the `lapack` virtual is OpenBLAS, the
recipe publishes `lapack.pc`, `blas.pc` and `lapacke.pc` (and
`liblapacke.so` aliases) inside the build stage and puts them first on
`PKG_CONFIG_PATH`. A distro `lapack.pc` that points at a pthread
OpenBLAS otherwise fails to link against Spack's `threads=none`
OpenBLAS. Those files are written again in a `run_before("meson")`
hook, because the stage cleanup after `setup_build_environment` drops
them.

### Companion recipes, and why gpridge does not depend on them

These projects are not in the builtin repository. This commit adds
recipes for the revisions pinned by `subprojects/*.wrap`:

- `linkcell` 0.4.0, commit `f930eca29981b5c59f41e29b453b548587dad17a`
- `minimage` 0.2.0, commit `78246fa3e9bdd1c392560674125189de790eaa1a`
- `rgmin` 0.6.0, commit `4ee5151f437380ae0f47ea18d289e9e9d0117157`, plus `scale-cap-comparison.patch`
- `anneal` 0.12.0, commit `071a501b62988256b8960722010c15ae96886f08` (Meson `project()` at that commit says 0.5.0)
- `rgpot` 3.7.0, commit `eb3576308e9d31df8ebfc573c206ebe3da69805d`, plus the five wrap patches
- `readcon-core` 0.23.2, archive of `524d878f93539f19e442490c934b53e2d96758db`, sha256 from the wrap, plus two patches
- `readcon-db` 0.2.1, archive of `8c09078ef55210d5272bb0ca812c3d2ad25be2c8`, sha256 from the wrap, plus one patch
- `rgsaddle-headers` 0.3.2, commit `31f48d2cb0f196bd28b2ac9774fecdaad8571688` (header install and `rgsaddle-headers.pc`; the wrap overlays a synthetic Meson file)

`gpridge` does not `depends_on` them. `rgpot` and `readcon-core` are
unconditional `subproject()` calls, so a Spack install would be ignored.
`rgmin`, `anneal`, `linkcell`, `minimage` and `readcon-db` are
`dependency()` lookups: a pkg-config hit would skip the wrap, its pin,
and its patches. `MesonPackage` passes `-Dwrap_mode=nodownload`. The
gpridge recipe appends `-Dwrap_mode=default` so Meson fetches those pins
during configure. Splitting the companions into follow-up pull requests
is fine; gpridge does not need them installed.

### Checks

- `spack style` / `ruff format` and `ruff check` (line length 99; the
  spack-packages style job is ruff, not black/flake8/isort)
- `spack audit packages gpridge` and the companion names
- `spack spec gpridge` and `spack spec gpridge +mpi`
- `spack install --test=root gpridge@develop` on GCC, then the installed
  `gprn` Lennard-Jones pentamer

`+rgmin` needs `libclang` visible to bindgen (`LIBCLANG_PATH`, or a
distro `libclang.so`). The recipe does not depend on `llvm`, which would
build LLVM from source.
