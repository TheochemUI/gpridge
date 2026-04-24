# gpr_optim EESSI overlay (in-tree, `eessi/` subdirectory)

This is a subdirectory pixi environment for developing `gpr_optim` on top
of [EESSI](https://www.eessi.io). It lives at `eessi/pixi.toml`, alongside
the top-level `pixi.toml` (which is a portable conda-forge environment).
Unlike the top-level env, this overlay delegates the entire HPC toolchain
to CVMFS, so `pixi` only pins packages that EESSI 2025.06 does not yet
ship.

Pixi 0.67+ only recognizes `pixi.toml`/`pyproject.toml` as manifest
filenames, so the overlay cannot be a sibling `pixi-eessi.toml`. The
subdirectory layout (`eessi/pixi.toml`) is the in-tree equivalent.

Companion notes in the obsidian vault:

- `Software/HPC/eon_eessi_overlay_session.org` (the parent pattern for eOn)
- `Software/HPC/cvmfsexec_arch_linux_eessi_mount_debug.org` (the three
  gotchas `bootstrap_eessi.sh` automates)
- `Software/eOn/packaging-strategy-spack-easybuild-eessi.org` (upstream
  packaging plan)

## Where every dependency comes from

The default `pixi.toml` conda-forge env vs. this overlay:

| Dependency            | Default `pixi.toml` (conda) | Overlay `pixi-eessi.toml` |
|-----------------------|------------------------------|---------------------------|
| GCC / gfortran / g++  | conda-forge generic `x86_64-v3` | **EESSI `foss/2025a` (GCC 14.2.0, microarch-tuned)** |
| CMake                 | conda-forge                  | **EESSI `CMake/3.31.3-GCCcore-14.2.0`** |
| meson / ninja         | conda-forge                  | **EESSI toolchain** |
| pkgconf               | conda-forge                  | **EESSI toolchain** |
| Eigen                 | conda-forge `eigen`          | **EESSI `Eigen/3.4.0-GCCcore-14.2.0`** |
| OpenBLAS              | conda-forge `openblas`       | **EESSI `OpenBLAS/0.3.29-GCC-14.2.0` (microarch-tuned)** |
| HDF5                  | conda-forge `hdf5`           | **EESSI `HDF5/1.14.6-gompi-2025a`** |
| OpenMPI               | conda-forge `openmpi`        | **EESSI `foss/2025a`** |
| FFTW                  | conda-forge `fftw`           | **EESSI `foss/2025a`** |
| ScaLAPACK             | conda-forge `scalapack`      | **EESSI `foss/2025a`** |
| HighFive              | conda-forge `highfive`       | conda-forge (not in EESSI yet) |
| libhwy                | conda-forge `libhwy`         | conda-forge (not in EESSI) |
| gtest                 | conda-forge `gtest`          | conda-forge (not exposed in EESSI) |
| google benchmark      | conda-forge `benchmark`      | conda-forge |
| chemfiles (opt)       | conda-forge                  | conda-forge |
| capnproto (opt)       | conda-forge                  | conda-forge |
| rust (for cbindgen)   | conda-forge                  | conda-forge |

The "conda-forge generic `x86_64-v3`" row is the point of this overlay.
EESSI's compiler picks the microarch subtree at `archdetect` time
(x86_64/intel/haswell, x86_64/amd/zen2, aarch64/neoverse_n1, ...), so the
GCC, BLAS, and FFT are tuned for the CPU you actually run on rather than
a generic fallback.

## Prerequisites

- `/cvmfs/software.eessi.io` accessible, either natively (root-owned mount
  on an HPC host) or via [cvmfsexec](https://github.com/cvmfs/cvmfsexec)
  for unprivileged laptop use.
- `pixi` on `$PATH` (0.67.0+ tested).
- `git`, `curl`, `rpm2cpio`, `cpio` (the bootstrap script extracts an el9
  libfuse3-libs rpm on Arch).

## Quick start

```bash
cd ~/Git/Github/TheochemUI/gpr_optim/eessi

# One-shot: build cvmfsexec + inject the three fixes (Arch laptop only).
pixi run bootstrap-eessi

# Drop into an EESSI-aware shell.
~/cvmfsexec/cvmfsexec -N software.eessi.io -- bash -l

# ... now inside the cvmfsexec shell ...
cd ~/Git/Github/TheochemUI/gpr_optim/eessi

# Verify what EESSI resolved to for this host.
pixi run probe
# expected on a Haswell laptop:
#   EESSI subdir:   x86_64/intel/haswell
#   gcc:            gcc (GCC) 14.2.0
#   ...
# expected on rg.cosmolab (Zen 2):
#   EESSI subdir:   x86_64/amd/zen2
#   gcc:            gcc (GCC) 14.2.0
#   ...

# Configure + compile + test. No path edits needed for a different CPU.
# The meson setup points at $GPR_SRC = $PIXI_PROJECT_ROOT/.. (the repo root)
# with $GPR_BUILDDIR under eessi/build/, so neither pollutes the top-level
# pixi env's build trees.
pixi run setup
pixi run build
pixi run test

# Alternative: ScaLAPACK backend (foss/2025a already bundles OpenMPI +
# ScaLAPACK, so no extra deps are needed).
pixi run setup-scalapack
```

## How it wires together

```
eessi/
├── pixi.toml                  -- deps list (EESSI-gap packages only) + tasks
├── env.sh                     -- sourced by every task; `. $EESSI/init/bash` +
│                                 `module load foss/2025a OpenBLAS Eigen HDF5 CMake`
├── nativeFiles/
│   └── eessi.ini              -- meson native file; tells meson to pick up
│                                 `gcc`, `g++`, `pkg-config`, `cmake` from
│                                 the `module load`ed EESSI PATH
├── scripts/
│   └── bootstrap_eessi.sh     -- one-shot: cvmfsexec clone + dist build +
│                                 el9 libfuse3 + real EESSI pub key + S1
│                                 URL pool. Idempotent.
├── build/                     -- meson build tree (gitignored)
└── install/                   -- install prefix for overlay host-injection
                                  (gitignored)
```

`eessi/pixi.toml`'s `[activation.env]` sets `EESSI_VERSION`,
`EESSI_TOOLCHAIN`, `GPR_SRC`, `GPR_BUILDDIR`, and `GPR_PREFIX`, all of
which `env.sh` respects as defaults. Override on the command line to
target a different EESSI release or redirect the build tree.

## Reproducibility model

This overlay pins exactly two axes:

1. `EESSI_VERSION = 2025.06` (the CVMFS tree epoch).
2. `EESSI_TOOLCHAIN = foss/2025a` (GCC 14.2 + OpenBLAS + FFTW + OpenMPI +
   ScaLAPACK, coherent bundle).

Everything else (CPU microarch, OS, distro) is absorbed by `archdetect`.
The same file on an aarch64 host loads the aarch64 EESSI subtree and
the aarch64-tuned OpenBLAS/Eigen without any edits. That is a property
the default `pixi.toml` cannot provide -- conda-forge binaries are built
once for generic `x86_64-v3` and shipped to everyone.

## Pitfall catalogue

These are the ones the eOn overlay hit; all apply equally here because
they are EESSI properties, not eOn specifics.

| # | error                                                     | why                                                                                                       | fix                                                      |
|---|-----------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|----------------------------------------------------------|
| 1 | `libstdc++.so.6: version CXXABI_1.3.15 not found`         | EESSI modules are RPATH-linked; LD_LIBRARY_PATH is empty; our binary resolves libstdc++ to compat GCC 13 | `env.sh` exports `LD_LIBRARY_PATH=$EBROOTGCCCORE/lib64` |
| 2 | Lmod "following modules reloaded with a version change"   | `module load foss/2025a OpenBLAS Eigen` without version pins swaps to GCCcore-14.3-built siblings         | pin `OpenBLAS/0.3.29-GCC-14.2.0`, `Eigen/3.4.0-GCCcore-14.2.0`, `HDF5/1.14.6-gompi-2025a` explicitly |
| 3 | `g++: fatal error: cannot execute 'as': posix_spawnp`     | memory pressure under high `-j`, not a real missing binary                                                | drop to `meson compile -j2` or wait for load to drop     |
| 4 | `as` in cvmfsexec dist/ is broken on Arch                 | Arch fuse3 SONAME is libfuse3.so.4 (v4 ABI); compat-layer binutils wants libfuse3.so.3                    | `bootstrap_eessi.sh` injects el9 libfuse3-libs rpm       |

## When each entry in `[dependencies]` can disappear

Every line in the `[dependencies]` block of `pixi-eessi.toml` is there
because EESSI 2025.06's foss/2025a tree does not carry that package. As
EESSI grows:

- `highfive` -> drop when EESSI ships a HighFive module.
- `libhwy` -> drop when EESSI ships Google Highway.
- `benchmark` -> drop when EESSI ships google-benchmark.
- `gtest` -> drop when EESSI exposes GoogleTest as a consumable module
  (its `foss` builds of other packages already use gtest internally).
- `chemfiles`, `capnproto` -> drop if/when EESSI packages these.
- `rust` -> drop when EESSI's rust-toolchain layer is stable enough to
  rely on for cbindgen.

If this list shrinks to zero, the overlay collapses to env.sh + the
native file and the pixi file becomes a pure task runner.
