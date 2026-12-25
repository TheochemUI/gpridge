# Development quick reference

Build, test and compatibility commands for GPRidge. The C and C++ library is
`libgpridge`, the Python module is `gpridge`, and the command-line drivers are
`gprn` and `gprd`.

## Build and test commands

Run commands from the repository root. Prerequisites on `linux-64`: `pixi >= 0.81.0`, host `gcc`/`g++`/`gfortran`, Rust `>= 1.89` (`cargo` on `PATH`), the libzstd development package (`libzstd.pc`, not only `libzstd.so.1`), and `libclang` (set `LIBCLANG_PATH` when `libclang.so` is not on the default library path).

### C++ library, drivers, and Meson test suites

```bash :eval no :why configures and compiles the whole tree under pixi, which the suite has already done
pixi run bash scripts/install_cbindgen_pixi.sh
# libzstd.pc must be on the pkg-config path. readcon-db and anneal link it
# once when the development package is present; two vendored copies error.
CC=gcc CXX=g++ FC=gfortran pixi run meson setup builddir -Dwith_tests=true -Duse_openblas=true -Duse_anneal=enabled -Duse_hdf5=true -Duse_capnp=true -Duse_readcon=true -Drgpot:with_rpc=true --buildtype=release
pixi run meson compile -C builddir
CC=gcc pixi run meson test -C builddir --no-suite gpridge:docs --print-errorlogs
```

Leave `HDF5_DISABLE_VERSION_CHECK` unset. It hides a mismatch between the HDF5 headers and the library, and a build whose pkg-config HDF5 is one release does not need it.

`meson test` exports `GPRIDGE_REQUIRE_MPMATH=1` on the shared test environment. The three spectrum comparisons that need the mpmath module then fail if that module is missing. Running one of those binaries without the variable skips the comparisons and exits 77, which Meson records as a skip rather than a pass. Configure sets `GPR_TEST_PYTHON` and `GPR_MPMATH_PYTHON` to the full path of the python3 that provides the mpmath module. `test_stable_basis_nd` is separate: it is registered either way and fails when `GPR_MPMATH_PYTHON` was not configured.

List or filter Meson tests:

```bash :eval no :why drives the meson suite that contains this check
pixi run meson test -C builddir --list
CC=gcc pixi run meson test -C builddir test_capi_abi_symbols --print-errorlogs
```

### Sanitizer + fuzzing matrix

```bash :eval no :why full sanitizer matrix runs as a dedicated CI workflow job
CC=clang CXX=clang++ FUZZ_SECONDS=300 SANITIZER_USE_OPENBLAS=false scripts/run_sanitizer_matrix.sh
```

The script configures ASan+UBSan and, when supported by the toolchain, TSan
and/or MSan. For each configured sanitizer build it runs the full Meson suite
and then the C API executables (`test_capi_c99`, `test_capi_surface`,
`test_capi_gp_neb`, `test_capi_periodic_band`). It then fuzzes each parser,
checked C API harness, and the `.con` structure parser for `FUZZ_SECONDS` per
target. `SANITIZER_PARTS` names the parts to run, by default
`address,fuzzers,optional`; CI gives each of them a job of its own.
`SANITIZER_USE_OPENBLAS` defaults to `false` in the matrix so sanitizer
runs stay on the deterministic Eigen backend while still exercising the same
front-end code paths.

`ASAN_DETECT_LEAKS` defaults to `1` and no leak is suppressed: a leak in
gpridge code is fixed, and a leak in a subproject is fixed by a patch listed in
that subproject's wrap file. Set `ASAN_DETECT_LEAKS=0` only
to look past leaks while triaging another report.

### Python tests under sanitizers

```bash :eval no :why configures a second sanitized build tree with the Python extension
CC=clang CXX=clang++ FC=gfortran meson setup build-sanitize-python \
    --buildtype=debugoptimized -Db_lundef=false -Db_sanitize=address,undefined \
    -Dwith_ira=false -Dwith_python=true -Dwith_tests=true -Duse_hdf5=false \
    -Ddo_install=false
scripts/run_sanitized_pytest.sh build-sanitize-python
```

`-Dwith_ira=false` is required, as in the matrix. IRA is built with the Fortran compiler and links that compiler's sanitizer runtime, which is not the Clang runtime of the rest of the build, so `gprn` aborts with "linked against incompatible ASan runtimes". `meson setup` refuses the combination and names the option. The script configures a missing build directory with these options, stops on an existing one that was configured differently, and builds the tree before it runs the tests.

`scripts/run_sanitized_pytest.sh` preloads the ASan and UBSan runtimes into the interpreter, which is not instrumented, and runs `python/tests` without the tests marked `sanitizer_incompatible`. It writes sanitizer reports to `sanitizer-logs/` in the build tree, because a report on a captured stream is lost when the process exits, and prints them when the run fails. Leak detection is off for this run: the interpreter and NumPy hold allocations until exit, and LeakSanitizer cannot tell them from a gpridge leak. `tests/sanitizers/ubsan.supp` lists the one nanobind report that UBSan raises.

A test is `sanitizer_incompatible` when it needs an interpreter without the preload or starts tools that would inherit it. `test_core_tls.py` removes `LD_PRELOAD` on purpose, and `test_docs_examples.py` starts compilers and `cargo`; the Meson `docs` suite runs the same blocks against the sanitized build.

### Python bindings and pytest

```bash :eval no :why builds the Python package and runs its whole pytest suite
pixi run -e python build
LD_LIBRARY_PATH="$PWD/.pixi/envs/default/lib:${LD_LIBRARY_PATH:-}" pixi run -e python test
```

### Documentation, references, and repository checks

```bash :eval no :why needs the docs pixi environment, network access and a clean git checkout
LD_LIBRARY_PATH="$PWD/.pixi/envs/default/lib:${LD_LIBRARY_PATH:-}" pixi run -e docs check-docs-reference
pixi run -e docs docbld
pixi run -e docs lychee-check
pixi run --locked -e docs python scripts/check_version_sot.py
pixi run --locked -e docs python scripts/gen_codemeta.py --check
pixi run --locked -e docs towncrier build --draft
python3 tools/check_copyright.py
```

With `builddir` compiled (`gprn`, `gprd`, `libgpridge`) and `gpridge` installed, execute all runnable Org code blocks:

```bash :eval no :why this is the runner itself
LD_LIBRARY_PATH="$PWD/.pixi/envs/default/lib:${LD_LIBRARY_PATH:-}" pixi run -e python docs-examples
```

## Repository layout

| Path | Contents |
| --- | --- |
| `gpr/` | C++ library (`ml/`, `neb/`, `dimer/`, `linalg/`, `covariance_functions/`, `potentials/`, `capi/`, `cli/`, `quantum/`, `prior/`, `optimization/`). |
| `backend/`, `data_types/`, `structures/`, `managers/` | Shared data structures and I/O loaders (`managers/io/`: TOML, Cap'n Proto, `.con`, HDF5). |
| `main_neb.cpp`, `main.cpp`, `drivers/` | CLI drivers `gprn` (GP-NEB path search) and `gprd` (GP-dimer saddle refinement): the two entry points and the driver sources in `drivers/gprn` and `drivers/gprd`. |
| `python/gpridge/`, `python/tests/` | Nanobind Python package `gpridge` (with ASE calculators and `_core.pyi` stub) and unit tests. |
| `fortran/`, `rust/gpridge-sys/`, `julia/GPRidge.jl/`, `r/gpridge/` | Downstream bindings over the `libgpridge` C API (`fpm.toml`, `Cargo.toml`, `Project.toml`, `DESCRIPTION`). |
| `schema/` | Cap'n Proto configuration schemas (`params.capnp`, `gprd_params.capnp`) and ordinal ledgers (`*.ordinals`). |
| `abi/` | Exported C symbol ledger (`abi/gpridge_c.symbols`). |
| `tests/` | C++ gtest/Catch2 suites, fuzz corpora (`tests/fuzz/corpus/`), and integration tests (`tests/integration/`). |
| `bench/`, `benchmarks/`, `bench_data/` | Determinism and scaling harnesses (`bench/determinism/`), `asv` benchmarks, and reference structures. |
| `docs/orgmode/`, `docs/source/`, `docs/newsfragments/` | Authoritative Org documentation, Sphinx configuration/static assets, and towncrier changelog fragments. |
| `proofs/`, `formal/` | Mechanised proofs (Rocq/Coq and Lean 4) and TLA+ models (`docs/verification/`). |
| `packaging/`, `easybuild/`, `eessi/` | Conda (`rattler-build`), Spack, EasyBuild, and EESSI recipes. |
| `scripts/`, `tools/` | Reference generators and ABI, schema, version, copyright, and publication checks. |
| `subprojects/`, `thirdparty/` | Meson `.wrap` pins, patch overlays (`subprojects/packagefiles/`), and vendored headers. |

## Conventions

- **Branches**: Target pull requests at `develop` (integration branch); `main` holds released source.
- **Commits**: Follow Conventional Commits (`fix`, `feat`, `docs`, `test`, `chore`, `perf`, `build`, `style`, `tools`), imperative mood, no trailing period, one logical change per commit.
- **Newsfragments**: User- or developer-visible changes add one Markdown file `docs/newsfragments/<issue-or-+topic>.<type>.md`, where `<type>` is `security`, `removed`, `deprecated`, `added`, `dev`, `changed`, or `fixed` (`towncrier.toml`). Checked by `python scripts/check_newsfragments.py`.
- **Copyright**: Non-vendored files with copyright notices must use `Copyright (c) gpridge developers` (`python3 tools/check_copyright.py`).
- **Formatting**: Configured in `.pre-commit-config.yaml` (`clang-format` v16.0.6, `ruff` v0.9.7, `meson format -i`). Public C++ declarations start Doxygen comments with `@brief`.
- **Single version source**: The `version:` line in `meson.build` is authoritative. `scripts/check_version_sot.py` rejects any unregistered literal copy of the version string across tracked files.

## Determinism gate

`bench/determinism/` guards run-to-run repeatability on the **44 UMA cells** listed in `bench/determinism/cells.txt` (Baker and Birkholz sets):

- Build with `bench/determinism/build_uma.sh`, replay archived `gprn` argvs via `bench/determinism/run_uma_cells.py`, and compare two runs with `bench/determinism/compare.py`.
- Runs execute single-threaded (`--linalg-threads 1 --kernel-threads 1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`), pinned to one CPU core with ASLR disabled.
- `compare.py` exits `0` only when all 44 cells have identical oracle call counts, IRC labels, convergence flags, exit codes, and **byte-identical `band.con` and `irc_certificate.txt`** (`sha256`).
- Changes that alter floating-point rounding cannot pass byte-identical comparison and must pass the seeded statistical perturbation gate (`perturb_uma_cells.py` and `compare_perturbed.py` with `bench/determinism/scales.json`).

## C ABI and configuration schema

- **C ABI**: Declared in `gpr/capi/gpridge_c.h` (`GPR_C_ABI_MAJOR`, `GPR_C_ABI_MINOR`, `GPR_ABI_CHECK()`) and recorded in `abi/gpridge_c.symbols`. Verified against `libgpridge` by `scripts/check_c_abi.py` (`test_capi_abi_symbols`), ABI diff script `scripts/abidiff_capi.sh`, and documentation check `scripts/check_c_api_reference.py`. Driver/library struct layout stamps are in `gpr/OptimAbi.h`; downstream crate ABI floors live in `gpr/ml/RgminAbi.h`, `managers/io/ReadconAbi.h`, `managers/io/ReadconDbAbi.h`, `gpr/potentials/RgpotAbi.h`, `gpr/potentials/rgpot_engine_c_abi.h`, and `gpr/neb/rgsaddle_c_abi.h`.
- **Schema**: `schema/params.capnp` (`gpr::schema::InputParameters`, `currentSchemaVersion`) and legacy `schema/gprd_params.capnp`. Field and enumerant ordinals are recorded in `schema/params.capnp.ordinals` and enforced by `scripts/check_capnp_evolution.py` (`test_capnp_evolution_params`). TOML configuration is parsed in `managers/io/TomlConfigLoader.cpp` (unknown keys rejected) and mapped in `managers/io/CapnProtoNebLoader.cpp`.

## What not to touch

- **Cap'n Proto ordinals**: Never renumber, retype, or remove existing fields or enumerants in `schema/*.capnp`, and never edit or delete existing lines in `schema/*.ordinals`. Append new fields with the next ordinal, increment `currentSchemaVersion`, and run `python scripts/check_capnp_evolution.py --write schema/params.capnp schema/params.capnp.ordinals`.
- **C ABI stability**: Never remove exported `gpr_*` symbols or alter existing signatures or struct layouts in `gpr/capi/gpridge_c.h` without bumping `GPR_C_ABI_MAJOR`. Additive functions bump `GPR_C_ABI_MINOR` and append to `abi/gpridge_c.symbols`.
- **Generated files**: Do not hand-edit `docs/source/**/*.rst` (edit `docs/orgmode/`), `README.md` or `CONTRIBUTING.md` (edit `README.org` or `CONTRIBUTING.org` and run `bash scripts/org_to_md.sh <file>.org`), `docs/cli_reference.md` or `docs/cli_reference_gprd.md` (`python scripts/gen_cli_reference.py --write` + `docs/cli_overrides.toml`), `docs/orgmode/reference/config_keys.org` (`python scripts/gen_config_reference.py --write`), `docs/orgmode/reference/fortran_api.org` (`python scripts/gen_fortran_reference.py --write`), `codemeta.json` (`pixi run -e docs python scripts/gen_codemeta.py --write`), or Cog blocks.
- **Vendored trees and fixtures**: Do not edit `subprojects/*` (place wrap patches under `subprojects/packagefiles/`), `thirdparty/`, or reference benchmark inputs (`bench_data/baker/`, `bench_data/birkholz/`, `paper/jcim/records/`).
- **User options**: Expose new user-facing settings as CLI flags backed by `schema/params.capnp`, not new `GPR_*` environment variables.
