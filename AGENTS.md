# GPRidge agent guide

Build, test and change `TheochemUI/gpridge` (`libgpridge` in C and C++, the `gpridge` Python package, and the `gprn` and `gprd` drivers). The longer reference is `docs/maintainer/development.md`. Open pull requests against `develop`. `main` holds released source.

Commands below are run from the repository root.

When this file disagrees with `CONTRIBUTING.org`, `docs/maintainer/development.md`, `meson_options.txt`, `.pre-commit-config.yaml`, or the workflows under `.github/workflows/`, those sources win and this file is what gets fixed. It is the contribution checklist for automated contributors.

## Build and test

The configure step needs Meson 1.8 or newer, Ninja, CMake, pkg-config, a C++20 compiler, gfortran, Rust 1.89 or newer (`cargo` on `PATH`), cbindgen 0.29.4, LAPACK, and Google Benchmark. A fresh tree downloads the Eigen, gtest, readcon, rgmin, anneal, IRA and rgpot wraps, so configure needs network access. Eigen is a library dependency. rgmin is required: `-Duse_rgmin=disabled` is a configure error, and the wrap needs Rust 1.89 or newer and libclang (`LIBCLANG_PATH`). `use_anneal` follows rgmin (anneal is built when rgmin is present, which is every successful configure, unless anneal is disabled). `use_anneal=enabled` without rgmin is a configure error. IRA is the gprn driver's endpoint matcher. `with_ira` applies only when that driver builds (`meson_options.txt`); a library-only configure never builds it.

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

`meson test -C builddir --suite NAME` selects one suite. The default suite is `gpridge`. `gpridge:docs` runs the documentation example lint and coverage checks.

## Toolchain and the full feature build

pixi 0.81.0 or newer solves the manifest for linux-64 only. `pixi run -e NAME TASK` runs one task and `pixi task list -e NAME` lists the tasks in that environment. The default pixi environment ships no C++ compiler; the `python` environment brings GCC 14. cbindgen 0.29.4 comes from `bash scripts/install_cbindgen_pixi.sh` inside `pixi shell`.

The full feature build used by the development quick reference is its own configure line. Meson keeps the last `-D` when an option is repeated, so the command is `CC=gcc CXX=g++ FC=gfortran pixi run meson setup builddir -Dwith_tests=true -Duse_openblas=true -Duse_anneal=enabled -Duse_hdf5=true -Duse_capnp=true -Duse_readcon=true -Drgpot:with_rpc=true --buildtype=release`. A configure that does not go through pixi needs HDF5 >= 1.12, or `-Duse_hdf5=false`. `-Dwith_python=true` builds the nanobind module in the meson tree. Every option, with its type and default, lives in `meson_options.txt` and in `docs/orgmode/reference/build_options.org`; keep the two in step.

Suites besides the default `gpridge` are `gpridge:quantum`, `gpridge:gp`, `gpridge:docs` (documentation examples and their lint), `gpridge:install` (checks of an installed library), and `rgpot` and `ira` for the vendored subprojects. `meson test -C builddir --no-suite gpridge:docs` skips the documentation examples. Python is `pixi run -e python build` and then `pixi run -e python test`, which runs pytest on `python/tests/` and `tests/integration/`. The `test-coverage` task fails below 100 percent line coverage of `python/gpridge`. `python3 scripts/run_doc_examples.py --lint` lints the examples, and `bash scripts/ci_docs_tests.sh` runs them against a build tree and an installed prefix. `pixi run -e docs lychee-check` checks links. `pixi run -e docs check-docs-reference` fails on a stale generated reference page, an undocumented C function, or an unmarked code block.

## Repository layout

| Path | Contents |
| --- | --- |
| `gpr/` | C++ library (`ml/`, `neb/`, `dimer/`, `linalg/`, `covariance_functions/`, `potentials/`, `capi/`, `cli/`, `quantum/`, `prior/`, `optimization/`). |
| `backend/`, `data_types/`, `structures/`, `managers/` | Shared data structures and I/O (`managers/io/` reads TOML, Cap'n Proto, `.con` and HDF5). |
| `main_neb.cpp`, `main.cpp`, `drivers/` | Drivers `gprn` (GP-NEB) and `gprd` (GP dimer): the two entry points and the driver sources in `drivers/gprn` and `drivers/gprd`. |
| `python/gpridge/`, `python/tests/` | Nanobind package `gpridge` and its pytest suite. |
| `fortran/`, `rust/gpridge-sys/`, `julia/GPRidge.jl/`, `r/gpridge/` | Bindings over the installed C library. |
| `schema/` | Cap'n Proto schemas and ordinal ledgers. |
| `abi/` | Exported C symbol ledger `abi/gpridge_c.symbols`. |
| `tests/` | C++ suites and `tests/integration/`. |
| `benchmarks/`, `bench/`, `bench_data/` | Timing executables, determinism harnesses, reference structures. |
| `docs/orgmode/`, `docs/source/`, `docs/newsfragments/` | Org sources, Sphinx configuration, towncrier fragments. |
| `proofs/`, `formal/` | Rocq/Coq, Lean 4, and the TLA+ models under `docs/verification/`. |
| `packaging/`, `easybuild/`, `eessi/` | Conda, Spack, EasyBuild and EESSI recipes. |
| `scripts/`, `tools/` | Reference generators and ABI, schema, version and copyright checks. |
| `subprojects/`, `thirdparty/` | Meson wraps and vendored headers. |

## Bindings

Fortran, Rust, Julia, R and the Python `gpr_*` entry points call `libgpridge` through `gpr/capi/gpridge_c.h`. That header is C99 and C++ and is the versioned C ABI. The Python module also binds the unversioned C++ classes. `docs/orgmode/reference/cpp_api.org` states that those classes have no version contract and that no C++ ABI is versioned. Downstream packages are built against an installed prefix (`gpridge.pc` and the CMake package); they do not recompile the C++ library.

| Language | Tree | Manifest |
| --- | --- | --- |
| C | `gpr/capi/gpridge_c.h`, `gpr/capi/gpridge_c.cpp` | the Meson `libgpridge` target |
| C++ | headers under `gpr/` | the same library |
| Fortran | `fortran/gpridge.f90` | `fpm.toml` (`source-dir = "fortran"`) |
| Python | `python/gpridge/_core.cpp`, stub `python/gpridge/_core.pyi` | `pyproject.toml` (meson-python, nanobind) |
| Rust | `rust/gpridge-sys/` | `rust/gpridge-sys/Cargo.toml` |
| Julia | `julia/GPRidge.jl/` | `julia/GPRidge.jl/Project.toml` |
| R | `r/gpridge/` | `r/gpridge/DESCRIPTION` |

`docs/orgmode/reference/bindings/` is the reference for each of those interfaces, and `docs/orgmode/howto/native_packages.org` is the install contract for a downstream program. The Python module is built by the meson-python path (`-Dwith_python=true`); the default C++ configure leaves that option off.

## C API and ABI

`GPR_C_ABI_MAJOR` and `GPR_C_ABI_MINOR` live in `gpr/capi/gpridge_c.h`. The major changes when an existing declaration breaks a compiled caller: a struct layout, a signature, or a removed symbol. A minor bump counts additions: a function, a field at the end of a size-versioned struct, and a new enumerator appended to its enumeration. `GPR_ABI_CHECK()` calls `gpr_abi_check` and succeeds when the majors match and the caller's minor is at most the library's minor.

`abi/gpridge_c.symbols` is the ledger. Its first entry is `abi MAJOR.MINOR`, and every following line is one exported `gpr_*` function. `scripts/check_c_abi.py` fails when the header, the ledger and the built `libgpridge` disagree. An addition bumps `GPR_C_ABI_MINOR` and appends a line. A removal or a changed signature bumps `GPR_C_ABI_MAJOR`. `scripts/check_c_api_reference.py` requires every ledger name to appear in `docs/orgmode/reference/bindings/c.org`. `scripts/abidiff_capi.sh` diffs two built libraries.

Each other native stamp is checked on its own. `gpr/ml/RgminAbi.h` is a Meson configure check on every build (`-Duse_rgmin=disabled` is a configure error) and a compile-time `static_assert`, then `rgmin_abi_compatible` before the first rgmin call. `managers/io/ReadconAbi.h` and `managers/io/ReadconDbAbi.h` are compile-time `static_assert`s, then a one-time run-time check. `gpr/potentials/RgpotAbi.h` is a Meson configure check and a `static_assert` (configure warns when `rgpot.h` is absent), then a one-time run-time check before the first rgpot potential. `gpr/potentials/rgpot_engine_c_abi.h` has no configure check; the engine stamp is checked when the plugin loads. `gpr/neb/rgsaddle_c_abi.h` is a compile-time `#error` below the floor, then `rgsaddle_abi_stamp` when the library loads. `gpr/OptimAbi.h` has no configure check; the driver compares result sizes and the layout version against `libgpridge` at run time. `docs/orgmode/reference/native_library_abi.org` lists the mismatch messages.

Cap'n Proto field and enumerant ordinals in `schema/params.capnp` and `schema/gprd_params.capnp` are recorded in the matching `.ordinals` files and checked by `scripts/check_capnp_evolution.py`. Leave existing ordinals, types and lines in place. Append a new field at the next ordinal and record it in the same change. Unknown TOML keys are rejected in `managers/io/TomlConfigLoader.cpp`. New user-facing settings are CLI flags backed by the schema.

```bash :eval no :why reads the header ledger and the schema records; it does not build
python3 scripts/check_c_api_reference.py
python3 scripts/check_capnp_evolution.py schema/params.capnp schema/params.capnp.ordinals
python3 scripts/check_capnp_evolution.py schema/gprd_params.capnp schema/gprd_params.capnp.ordinals
```

`gpr_dimer_report_t` and `gpr_neb_report_t` carry `struct_size`, so they can grow inside one major version. `gpr_model_config_t` is not size-versioned. Append each new function to `abi/gpridge_c.symbols` and bump `GPR_C_ABI_MINOR`. `python3 scripts/sync_binding_abi.py --write` updates only the Fortran, R and Julia pins (`fortran/gpridge.f90`, `r/gpridge/R/gpridge.R`, `julia/GPRidge.jl/src/capi.jl`). The history row in `docs/orgmode/reference/bindings/c.org` and the ABI named in `docs/orgmode/reference/cpp_api.org` and `docs/design/training-policy-hooks.md` are hand edits. `python/tests/test_docs_examples.py` checks those three. `scripts/check_bindings_parity.py` checks every binding.

## Conventions

- Commits follow Conventional Commits (`fix`, `feat`, `docs`, `test`, `chore`, `perf`, `build`, `style`, `tools`), imperative, with no trailing period, one logical change per commit.
- A user-visible or developer-visible change adds one file `docs/newsfragments/<issue-or-+topic>.<type>.md`. The type is `security`, `removed`, `deprecated`, `added`, `dev`, `changed` or `fixed`, as `towncrier.toml` declares. `scripts/check_newsfragments.py` rejects any other name.
- Copyright lines on non-vendored files read `Copyright (c) gpridge developers`. `tools/check_copyright.py` checks that.
- Format changed C and C++ lines with `git clang-format-16 --binary clang-format-16` (clang-format 16, config in `.clang-format`). Python is formatted with ruff 0.9.7 and Meson files with `meson format`, both listed in `.pre-commit-config.yaml`. Public C++ declarations start their Doxygen comment with `@brief`.
- The `version:` line in `meson.build` is authoritative. `scripts/check_version_sot.py` rejects any unregistered literal copy of the version string across tracked files.
- Edit Org sources under `docs/orgmode/`. The RST under `docs/source/` is generated. `README.md` and `CONTRIBUTING.md` are generated from `README.org` and `CONTRIBUTING.org` by `scripts/org_to_md.sh`. Leave `subprojects/`, `thirdparty/` and the reference inputs `paper/jcim/records/` unchanged; wrap patches belong in `subprojects/packagefiles/`.

```bash :eval no :why checks fragment names and copyright lines
python3 scripts/check_newsfragments.py
python3 tools/check_copyright.py
```

## Protected files

Generated pages are not edited by hand. That covers `docs/source/**/*.rst` (the source is `docs/orgmode/`), `README.md` and `CONTRIBUTING.md` (edit the Org file and run `bash scripts/org_to_md.sh <file>.org`), `docs/cli_reference.md` and `docs/cli_reference_gprd.md` (`python3 scripts/gen_cli_reference.py --write` with `docs/cli_overrides.toml`), `docs/orgmode/reference/config_keys.org` (`python3 scripts/gen_config_reference.py --write`), `docs/orgmode/reference/fortran_api.org` (`python3 scripts/gen_fortran_reference.py --write`), and `codemeta.json` (`pixi run -e docs python scripts/gen_codemeta.py --write`). Cog blocks are generated as well.

Vendored trees and fixtures stay untouched: `subprojects/*` (wrap patches belong in `subprojects/packagefiles/`), `thirdparty/`, `bench_data/baker/`, `bench_data/birkholz/`, and `paper/jcim/records/`.

Cap'n Proto ordinals are append-only. Never renumber, retype, or remove a field or enumerant in `schema/*.capnp`, and never edit or delete a line of `schema/*.ordinals`. Append the field at the next ordinal, increment `currentSchemaVersion`, and record it with `python3 scripts/check_capnp_evolution.py --write schema/params.capnp schema/params.capnp.ordinals`. A user-facing setting is a command-line flag backed by that schema, not a new `GPR_*` environment variable.

An issue closes with `Fixes #NUMBER` in the pull request description. `uvx prek -a` runs the hooks in `.pre-commit-config.yaml` before a pull request. Format only the C and C++ lines the change touches: `git clang-format-16 --binary clang-format-16 origin/develop`, using clang-format 16 and `.clang-format`. `meson format` covers `meson.build` files outside `subprojects/`. A new documentation page is added to a toctree of `docs/orgmode/index.org`. Every code block is executed by `scripts/run_doc_examples.py`, or the fence carries `:eval no` and a `:why` reason; `--coverage` fails when a tracked file has a block the runner does not read.

## Documentation site

The published site is `https://gpridge.rgoswami.me/`. Org export, Doxygen, Sphinx and the doxyYoda HTML are one pixi task. That build writes `llms.txt` and `llms-full.txt` into the HTML tree from the doctrees (`scripts/gen_llms_txt.py`, hooked from `docs/source/conf.py`). `llms.txt` follows the [llms.txt](https://llmstxt.org/) layout: an H1, a blockquote summary, then H2 sections of `- [title](url): note` links. `llms-full.txt` concatenates the same prose pages. The validator fails when a non-generated page linked from the index is missing the exact header line `URL: <url>` from `llms-full.txt`. A mention of that URL in another page is not that header line. Generated `api/` and `autoapi/` listings stay in the HTML sitemap exclusions and out of the full file.

```bash :eval no :why builds the docs site and checks the generated llms files
pixi run -e docs docbld
pixi run -e docs python scripts/gen_llms_txt.py --validate docs/build
```

`docs/source/conf.py` sets the canonical site URL (`html_baseurl`), the meta description and OpenGraph and Twitter card tags, the sitemap, and `schema.org` `SoftwareSourceCode` JSON-LD on the index page. The card image is `docs/source/_static/og-image.png`. `docs/source/_extra/robots.txt` points at the sitemap and is copied into the site. Search keywords for the README and the Python package are the terms in the opening of `README.md` and the `keywords` list in `pyproject.toml`.

Suggested GitHub description, website and topics are written in `docs/maintainer/github-settings.md`. A maintainer applies them in the GitHub settings UI. Automation leaves repository settings alone.
