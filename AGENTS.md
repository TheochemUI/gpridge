# GPRidge agent guide

Build, test and change `TheochemUI/gpridge` (`libgpr_optim` in C and C++, the `gpr_optim` Python package, and the `gprn` and `gprd` drivers). The longer reference is `docs/maintainer/development.md`. Open pull requests against `develop`. `main` holds released source.

Commands below are run from the repository root.

## Build and test

The configure step needs Meson 1.8 or newer, Ninja, CMake, pkg-config, a C++20 compiler, gfortran, Rust 1.88 or newer (`cargo` on `PATH`), cbindgen 0.29.4, LAPACK, and Google Benchmark. A fresh tree downloads the Eigen, gtest, readcon, rgmin, anneal, IRA and rgpot wraps, so configure needs network access. Eigen, the Rust subprojects and IRA are built as part of the library.

`-Dwith_tests=true` builds the test binaries, the `gprd` and `gprn` drivers those tests launch, and the timing executables under `benchmarks/`. Google Benchmark is a configure dependency of that last directory. The timing executables are not Meson tests.

HDF5 logging is the default (`-Duse_hdf5=true`). `managers/io/H5Dump.cpp` calls `H5Fis_accessible`, which HDF5 gained in 1.12. Ubuntu 24.04 `libhdf5-dev` is 1.10 and does not declare that function, so this platform configures with `-Duse_hdf5=false`. A machine whose HDF5 is 1.12 or newer can leave the option at its default.

```bash :eval no :why configures a test build; the documentation runner does not compile the library
CC=gcc CXX=g++ FC=gfortran meson setup builddir -Dwith_tests=true -Duse_hdf5=false
meson compile -C builddir
```

List the registered tests, then run the C ABI check against the library that compile produced:

```bash :eval no :why lists the meson tests and runs the C ABI symbol check
meson test -C builddir --list
meson test -C builddir test_capi_abi_symbols --print-errorlogs
```

`meson test -C builddir --suite NAME` selects one suite. The default suite is `gpr_optim`. `gpr_optim:docs` runs the documentation example lint and coverage checks.

## Repository layout

| Path | Contents |
| --- | --- |
| `gpr/` | C++ library (`ml/`, `neb/`, `dimer/`, `linalg/`, `covariance_functions/`, `potentials/`, `capi/`, `cli/`, `quantum/`, `prior/`, `optimization/`). |
| `backend/`, `data_types/`, `structures/`, `managers/` | Shared data structures and I/O (`managers/io/` reads TOML, Cap'n Proto, `.con` and HDF5). |
| `main_neb.cpp`, `main.cpp` | Drivers `gprn` (GP-NEB) and `gprd` (GP dimer). |
| `python/gpr_optim/`, `python/tests/` | Nanobind package `gpr_optim` and its pytest suite. |
| `fortran/`, `rust/gpr_optim-sys/`, `julia/GPRidge.jl/`, `r/gpridge/` | Bindings over the installed C library. |
| `schema/` | Cap'n Proto schemas and ordinal ledgers. |
| `abi/` | Exported C symbol ledger `abi/gpr_optim_c.symbols`. |
| `tests/` | C++ suites and `tests/integration/`. |
| `benchmarks/`, `bench/`, `bench_data/` | Timing executables, determinism harnesses, reference structures. |
| `docs/orgmode/`, `docs/source/`, `docs/newsfragments/` | Org sources, Sphinx configuration, towncrier fragments. |
| `proofs/`, `formal/` | Rocq/Coq, Lean 4, and the TLA+ models under `docs/verification/`. |
| `packaging/`, `easybuild/`, `eessi/` | Conda, Spack, EasyBuild and EESSI recipes. |
| `scripts/`, `tools/` | Reference generators and ABI, schema, version and copyright checks. |
| `subprojects/`, `thirdparty/` | Meson wraps and vendored headers. |

## Bindings

Every binding calls `libgpr_optim` through `gpr/capi/gpr_optim_c.h`. The header is C99 and C++ and is the ABI. Downstream packages are built against an installed prefix (`gpr_optim.pc` and the CMake package); they do not recompile the C++ library.

| Language | Tree | Manifest |
| --- | --- | --- |
| C | `gpr/capi/gpr_optim_c.h`, `gpr/capi/gpr_optim_c.cpp` | the Meson `libgpr_optim` target |
| C++ | headers under `gpr/` | the same library |
| Fortran | `fortran/gpr_optim.f90` | `fpm.toml` (`source-dir = "fortran"`) |
| Python | `python/gpr_optim/_core.cpp`, stub `python/gpr_optim/_core.pyi` | `pyproject.toml` (meson-python, nanobind) |
| Rust | `rust/gpr_optim-sys/` | `rust/gpr_optim-sys/Cargo.toml` |
| Julia | `julia/GPRidge.jl/` | `julia/GPRidge.jl/Project.toml` |
| R | `r/gpridge/` | `r/gpridge/DESCRIPTION` |

`docs/orgmode/reference/bindings/` is the reference for each of those interfaces, and `docs/orgmode/howto/native_packages.org` is the install contract for a downstream program. The Python module is built by the meson-python path (`-Dwith_python=true`); the default C++ configure leaves that option off.

## C API and ABI

`GPR_C_ABI_MAJOR` and `GPR_C_ABI_MINOR` live in `gpr/capi/gpr_optim_c.h`. The major changes when an existing declaration breaks a compiled caller: a struct layout, a signature, or a removed symbol. The minor counts additions. `GPR_ABI_CHECK()` calls `gpr_abi_check` and succeeds when the majors match and the caller's minor is at most the library's minor.

`abi/gpr_optim_c.symbols` is the ledger. Its first entry is `abi MAJOR.MINOR`, and every following line is one exported `gpr_*` function. `scripts/check_c_abi.py` fails when the header, the ledger and the built `libgpr_optim` disagree. An addition bumps `GPR_C_ABI_MINOR` and appends a line. A removal or a changed signature bumps `GPR_C_ABI_MAJOR`. `scripts/check_c_api_reference.py` requires every ledger name to appear in `docs/orgmode/reference/bindings/c.org`. `scripts/abidiff_capi.sh` diffs two built libraries.

Other native stamps, checked at configure time and again at startup, are declared in `gpr/ml/RgminAbi.h`, `managers/io/ReadconAbi.h`, `managers/io/ReadconDbAbi.h`, `gpr/potentials/RgpotAbi.h`, `gpr/potentials/rgpot_engine_c_abi.h`, `gpr/neb/rgsaddle_c_abi.h` and `gpr/OptimAbi.h`. `docs/orgmode/reference/native_library_abi.org` lists the mismatch messages.

Cap'n Proto field and enumerant ordinals in `schema/params.capnp` and `schema/gprd_params.capnp` are recorded in the matching `.ordinals` files and checked by `scripts/check_capnp_evolution.py`. Leave existing ordinals, types and lines in place. Append a new field at the next ordinal and record it in the same change. Unknown TOML keys are rejected in `managers/io/TomlConfigLoader.cpp`. New user-facing settings are CLI flags backed by the schema.

```bash :eval no :why reads the header ledger and the schema records; it does not build
python3 scripts/check_c_api_reference.py
python3 scripts/check_capnp_evolution.py schema/params.capnp schema/params.capnp.ordinals
python3 scripts/check_capnp_evolution.py schema/gprd_params.capnp schema/gprd_params.capnp.ordinals
```

## Conventions

- Commits follow Conventional Commits (`fix`, `feat`, `docs`, `test`, `chore`, `perf`, `build`, `style`, `tools`), imperative, with no trailing period, one logical change per commit.
- A user-visible or developer-visible change adds one file `docs/newsfragments/<issue-or-+topic>.<type>.md`. The type is `security`, `removed`, `deprecated`, `added`, `dev`, `changed` or `fixed`, as `towncrier.toml` declares. `scripts/check_newsfragments.py` rejects any other name.
- Copyright lines on non-vendored files read `Copyright (c) gpridge developers`. `tools/check_copyright.py` checks that.
- Format changed C and C++ lines with `git clang-format` (clang-format 16, config in `.clang-format`). Python is formatted with ruff 0.9.7 and Meson files with `meson format`, both listed in `.pre-commit-config.yaml`. Public C++ declarations start their Doxygen comment with `@brief`.
- The `version:` line in `meson.build` is the only copy of the version. `scripts/check_version_sot.py` rejects any other literal.
- Edit Org sources under `docs/orgmode/`. The RST under `docs/source/` is generated. `README.md` and `CONTRIBUTING.md` are generated from `README.org` and `CONTRIBUTING.org` by `scripts/org_to_md.sh`. Leave `subprojects/`, `thirdparty/` and the reference inputs `paper/jcim/records/` unchanged; wrap patches belong in `subprojects/packagefiles/`.

```bash :eval no :why checks fragment names and copyright lines
python3 scripts/check_newsfragments.py
python3 tools/check_copyright.py
```

## Documentation site

The published site is `https://theochemui.github.io/gpridge/`. Org export, Doxygen, Sphinx and the doxyYoda HTML are one pixi task. That build writes `llms.txt` and `llms-full.txt` into the HTML tree from the doctrees (`scripts/gen_llms_txt.py`, hooked from `docs/source/conf.py`). `llms.txt` follows the [llms.txt](https://llmstxt.org/) layout: an H1, a blockquote summary, then H2 sections of `- [title](url): note` links. `llms-full.txt` concatenates the same prose pages. The validator fails when a non-generated page linked from the index is missing, at that URL, from the full file. Generated `api/` and `autoapi/` listings stay in the HTML sitemap exclusions and out of the full file.

```bash :eval no :why builds the docs site and checks the generated llms files
pixi run -e docs docbld
pixi run -e docs python scripts/gen_llms_txt.py --validate docs/build
```

`docs/source/conf.py` sets the canonical site URL (`html_baseurl`), the meta description and OpenGraph and Twitter card tags, the sitemap, and `schema.org` `SoftwareSourceCode` JSON-LD on the index page. The card image is `docs/source/_static/og-image.png`. `docs/source/_extra/robots.txt` points at the sitemap and is copied into the site. Search keywords for the README and the Python package are the terms in the opening of `README.md` and the `keywords` list in `pyproject.toml`.

Suggested GitHub description, website and topics are written in `docs/maintainer/github-settings.md`. A maintainer applies them in the GitHub settings UI. Automation leaves repository settings alone.
