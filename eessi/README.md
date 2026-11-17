# GPRidge EESSI overlay (`eessi/`)

This directory is a second pixi manifest for building GPRidge on top of
[EESSI](https://www.eessi.io). It lives at `eessi/pixi.toml`, next to the
top-level `pixi.toml`, which is a conda-forge environment. The overlay takes
the compiler, MPI, BLAS, ScaLAPACK, Eigen, HDF5 and CMake from
`/cvmfs/software.eessi.io` through `module load`, and uses pixi only for the
packages the manifest comments say EESSI does not ship.

Status: the manifest parses (`pixi task list --manifest-path eessi/pixi.toml`
with pixi 0.84.2), but the build was not run for this README because the
documentation host has no `/cvmfs` mount. The how-to page is
`docs/orgmode/howto/eessi_overlay.org`.

pixi looks for a manifest named `pixi.toml` or `pyproject.toml`; with
`pixi-eessi.toml` it stops with `unrecognized manifest file format` (checked
with pixi 0.84.2). That is why the overlay is a subdirectory with its own
`pixi.toml`.

## Where every dependency comes from

The comparison is against the top-level `scalapack` environment. The
top-level default environment has no compiler, so it cannot build GPRidge on
its own. Exact module names and versions are in `eessi/env.sh`, which is the
source of truth.

| Dependency                      | Top-level `scalapack` environment      | Overlay (`eessi/pixi.toml`)            |
|---------------------------------|----------------------------------------|----------------------------------------|
| GCC, g++, gfortran              | conda-forge `gcc_linux-64` and friends | EESSI `foss` toolchain                 |
| OpenMPI, ScaLAPACK              | conda-forge                            | EESSI `foss` toolchain                 |
| CMake                           | conda-forge                            | EESSI module pinned in `env.sh`        |
| Eigen, HDF5, OpenBLAS           | conda-forge                            | EESSI modules pinned in `env.sh`       |
| Meson, Ninja, pkg-config        | conda-forge                            | none: must already be on `PATH`        |
| Rust (cargo, rustc)             | conda-forge                            | conda-forge (`rust` in the manifest)   |
| libclang                        | conda-forge                            | none: must already be available        |
| cbindgen                        | `pixi run -e scalapack install-cbindgen` | none: must already be on `PATH`      |
| libhwy (Google Highway)         | conda-forge                            | conda-forge (comment: not in EESSI)    |
| google benchmark, gtest         | conda-forge                            | conda-forge (comment: not in EESSI)    |
| chemfiles, capnproto (optional) | conda-forge                            | conda-forge                            |

The `foss` toolchain of EESSI 2025a contains GCC, OpenMPI, FlexiBLAS, FFTW and
ScaLAPACK (read from the `foss-2025a.eb` easyconfig in
`easybuilders/easybuild-easyconfigs`). It does not contain Meson, Ninja,
pkg-config, libclang or cbindgen. The overlay manifest and `env.sh` add none
of them either. A default GPRidge configure needs Meson, Ninja, libclang and
cbindgen, and the overlay's native file names `pkg-config` as the lookup
tool; see the Prerequisites section of
`docs/orgmode/getting-started/installation.org`. FFTW is part of `foss`, but
GPRidge's Meson files do not use it.

The top-level manifest declares `archspec = "x86_64"` for its platform, so its
conda-forge packages are not chosen for a specific CPU. On the EESSI side,
`archdetect` picks the CPU subtree when `env.sh` sources the EESSI init
script, so the modules come from the subtree for the CPU you run on.

## Prerequisites

- `/cvmfs/software.eessi.io` accessible, either natively (a root-owned mount
  on an HPC host) or through [cvmfsexec](https://github.com/cvmfs/cvmfsexec)
  for unprivileged laptop use.
- `pixi` on `PATH`. The top-level manifest requires pixi 0.81.0 or newer and
  this manifest sets no requirement.
- Linux x86_64. The manifest lists only the `linux-64` platform.
- `git`, `curl`, `rpm2cpio` and `cpio`: the bootstrap script clones
  cvmfsexec and extracts an el9 `fuse3-libs` rpm on Arch.
- Meson, Ninja, pkg-config, libclang and cbindgen from the host (see above).

## Quick start

```bash
cd eessi

# One-shot: build cvmfsexec and apply the three fixes (Arch laptop only).
pixi run bootstrap-eessi

# Drop into an EESSI-aware shell.
~/cvmfsexec/cvmfsexec -N software.eessi.io -- bash -l

# ... now inside the cvmfsexec shell, in the same eessi/ directory ...

# Show what EESSI resolved to for this host.
pixi run probe

# Configure, compile and test.
pixi run setup
pixi run build
pixi run test

# Alternative: ScaLAPACK backend (the foss toolchain bundles OpenMPI and
# ScaLAPACK).
pixi run setup-scalapack
```

`pixi run probe` prints one line per tool, starting with `EESSI subdir:`
(for example `x86_64/intel/haswell` or `x86_64/amd/zen2`) and `gcc:`.

`pixi run setup` points Meson at `$GPR_SRC`, which is `$PIXI_PROJECT_ROOT/..`
(the repository root), and puts the build tree in `eessi/build/`, so neither
touches the build trees of the top-level environments. It passes
`-Duse_openblas=true -Duse_hdf5=true -Duse_highway=enabled -Duse_openmp=true
-Dwith_tests=true`. Feature options take `enabled`, `disabled` or `auto`;
`-Duse_highway=true` is rejected by Meson.

## How it wires together

```
eessi/
├── pixi.toml                  -- deps list (EESSI-gap packages only) + tasks
├── env.sh                     -- sourced by every task: sources the EESSI
│                                 init script, then `module load` of the
│                                 toolchain and the pinned modules
├── nativeFiles/
│   └── eessi.ini              -- Meson native file: picks gcc, g++,
│                                 gfortran, pkg-config and cmake by name
│                                 from the PATH that `module load` set up
├── scripts/
│   ├── bootstrap_eessi.sh     -- one-shot: cvmfsexec clone + dist build +
│   │                             el9 libfuse3 + EESSI public key + the
│   │                             Stratum-1 URL list. Idempotent.
│   └── bench_compare.sh       -- EESSI vs top-level benchmark comparison
├── results/                   -- committed benchmark and observable runs
├── build/                     -- Meson build tree (gitignored)
└── install/                   -- install prefix (gitignored)
```

`[activation.env]` in `eessi/pixi.toml` sets `EESSI_VERSION`,
`EESSI_TOOLCHAIN`, `GPR_SRC`, `GPR_BUILDDIR` and `GPR_PREFIX`, and `env.sh`
respects all of them as defaults. Override them on the command line to target
a different EESSI release or to move the build tree.

## Reproducibility model

The overlay pins two axes:

1. `EESSI_VERSION`, the CVMFS tree epoch.
2. `EESSI_TOOLCHAIN`, the `foss` bundle.

The CPU subtree is chosen by `archdetect`, so the same manifest on a
different x86-64 CPU loads a different subtree of the same toolchain. The
manifest lists only `linux-64`. To use it on aarch64, add the
`linux-aarch64` platform and re-solve the lock file; that was not tried.

`eessi/pixi.lock` is out of date with `eessi/pixi.toml`: `pixi lock --check
--manifest-path eessi/pixi.toml` reports "lock file not up-to-date with the
workspace" (pixi 0.84.2). Run the tasks without `--locked` so that pixi can
update the lock file.

## Pitfall catalogue

These come from the comments in `env.sh` and `scripts/bootstrap_eessi.sh`.
They are EESSI properties and were not reproduced for this README.

| # | error                                                   | why                                                                                                       | fix                                                      |
|---|---------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|----------------------------------------------------------|
| 1 | `libstdc++.so.6: version CXXABI_1.3.15 not found`       | EESSI modules are RPATH-linked and leave `LD_LIBRARY_PATH` empty; a binary built here resolves libstdc++ to the compatibility-layer GCC 13 | `env.sh` prepends `$EBROOTGCCCORE/lib64` to `LD_LIBRARY_PATH` |
| 2 | Lmod "following modules reloaded with a version change" | `module load` of OpenBLAS, Eigen or HDF5 without a version swaps in siblings built with a newer GCCcore    | `env.sh` pins the module versions                        |
| 3 | `g++: fatal error: cannot execute 'as': posix_spawnp`   | reported on a loaded machine at a high `-j`, not a missing binary                                         | lower the job count, for example `meson compile -j2`     |
| 4 | `as` in the cvmfsexec `dist/` fails on Arch             | Arch's fuse3 has SONAME `libfuse3.so.4`, while the EESSI client wants `libfuse3.so.3`                     | `bootstrap_eessi.sh` injects the el9 `fuse3-libs` rpm    |

## When each entry in `[dependencies]` can disappear

The `[dependencies]` block holds packages that the manifest comments say the
EESSI 2025.06 `foss/2025a` tree does not carry. These statements were not
re-checked against the CVMFS tree. As EESSI grows:

- `libhwy`: drop when EESSI ships Google Highway.
- `benchmark`: drop when EESSI ships google benchmark.
- `gtest`: drop when EESSI exposes GoogleTest as a consumable module.
- `chemfiles`, `capnproto`: drop if EESSI packages them.
- `rust`: drop when a Rust toolchain from EESSI can supply cargo and rustc.
- `hyperfine`: no script in the repository calls it.

If the list shrinks to zero, the overlay reduces to `env.sh` plus the native
file, and the pixi file becomes a task runner.
