# AGENTS.md

Working notes for automated contributors to GPRidge. Everything here is taken
from `CONTRIBUTING.org`, `docs/maintainer/development.md`, `meson_options.txt`,
`.pre-commit-config.yaml`, the CI workflows under `.github/workflows/` and the
check scripts they call. When this file and those sources disagree, the
sources win; fix this file.

## Branches and commits

- Open pull requests against `develop`, the integration branch. `main` holds
  released source.
- Commit subjects follow Conventional Commits, `type(scope): summary`, with
  the scope optional, in the imperative mood and without a trailing period.
  The types in the history are `fix`, `feat`, `docs`, `test`, `chore`,
  `perf`, `build`, `style` and `tools`.
- Keep one logical change per commit. Close an issue with `Fixes #NUMBER` in
  the pull request description.

## Toolchain

- pixi 0.81.0 or newer; the manifest solves for linux-64 only. Run a task
  with `pixi run -e NAME TASK`; `pixi task list -e NAME` lists the tasks.
- A C++20 compiler. The default pixi environment has none; the `python`
  environment brings GCC 14.
- Rust 1.88 or newer with `cargo` on the `PATH`, for the `anneal` and `rgmin`
  subprojects that the default build enables.
- `cbindgen` 0.29.4: `bash scripts/install_cbindgen_pixi.sh` from inside
  `pixi shell`.

## Build flags

- The basic build is `meson setup builddir -Dwith_tests=true`, then
  `meson compile -C builddir`. `-Dwith_tests=true` builds the test targets
  and the `gprd` and `gprn` drivers they need. The build type defaults to
  release.
- The full feature build of the development quick reference adds
  `-Duse_openblas=true -Duse_anneal=enabled -Duse_hdf5=true -Duse_capnp=true
  -Duse_readcon=true -Drgpot:with_rpc=true --buildtype=release`, with
  `CC=gcc CXX=g++ FC=gfortran`.
- `-Duse_hdf5=false` drops HDF5. With HDF5 enabled (the default) the floor is
  HDF5 1.12, the first release with `H5Fis_accessible`.
- `-Duse_capnp=true` enables Cap'n Proto configuration files.
- `-Dwith_python=true` builds the nanobind module in the meson tree.
- Every option, with its type and default, is in `meson_options.txt` and in
  `docs/orgmode/reference/build_options.org`; keep the two in step.

## Tests

- `meson test -C builddir` runs every suite; `--list` prints each test with
  its suite, `--suite NAME` selects one, and
  `meson test -C builddir NAME --print-errorlogs` runs one test.
- Suites: `gpr_optim` (unit and integration tests), `gpr_optim:quantum`,
  `gpr_optim:gp`, `gpr_optim:docs` (documentation examples and their lint),
  `gpr_optim:install` (checks of an installed library), and `rgpot` and `ira`
  for the vendored subprojects.
- `meson test -C builddir --no-suite gpr_optim:docs` skips the documentation
  examples.
- Python: `pixi run -e python build` (an editable install), then
  `pixi run -e python test`, which runs `pytest python/tests/
  tests/integration/`. `test-coverage` fails below 100 percent line coverage
  of `python/gpr_optim`.
- Documentation examples: `python3 scripts/run_doc_examples.py --lint`, and
  `bash scripts/ci_docs_tests.sh` for the full run against a build tree and an
  installed prefix.
- Documentation build: `pixi run -e docs docbld` builds the Sphinx site with
  `sphinx-build -n -W`; `pixi run -e docs lychee-check` checks the links;
  `pixi run -e docs check-docs-reference` fails on a stale generated
  reference page, an undocumented C function or an unmarked code block.

## Formatting and checks

- Run `uvx prek -a` before opening a pull request; it reads
  `.pre-commit-config.yaml`.
- C and C++ use `clang-format` v16.0.6 with `.clang-format`, outside
  `subprojects/` and `thirdparty/`. Format only the lines you change:
  `git clang-format-16 origin/develop` (or the commit your branch starts
  from). Do not reformat code you did not touch.
- Python uses `ruff` v0.9.7 and `ruff-format`; `meson.build` files use
  `meson format -i`, outside `subprojects/`.
- Public C++ declarations start their Doxygen comment with `@brief`.
- Every non-vendored file with a copyright notice uses
  `Copyright (c) gpridge developers` (`python3 tools/check_copyright.py`).
- The `version:` line of `meson.build` is the single version source;
  `scripts/check_version_sot.py` rejects unregistered literal copies.

## Protected files

- Generated files. Do not hand-edit `docs/source/**/*.rst` (edit
  `docs/orgmode/`); `README.md` or `CONTRIBUTING.md` (edit the `.org` file and
  run `bash scripts/org_to_md.sh FILE.org`); `docs/cli_reference.md` or
  `docs/cli_reference_gprd.md` (`python scripts/gen_cli_reference.py --write`
  with `docs/cli_overrides.toml`); `docs/orgmode/reference/config_keys.org`
  (`python scripts/gen_config_reference.py --write`);
  `docs/orgmode/reference/fortran_api.org`
  (`python scripts/gen_fortran_reference.py --write`); `codemeta.json`
  (`pixi run -e docs python scripts/gen_codemeta.py --write`); or Cog blocks.
- Vendored trees and fixtures. Do not edit `subprojects/*` (put wrap patches
  under `subprojects/packagefiles/`), `thirdparty/`, or the reference
  benchmark inputs `bench_data/baker/`, `bench_data/birkholz/` and
  `paper/jcim/records/`.
- Cap'n Proto ordinals. Never renumber, retype or remove fields or
  enumerants in `schema/*.capnp`, and never edit or delete lines of
  `schema/*.ordinals`. Append a field with the next ordinal, increment
  `currentSchemaVersion`, and run `python scripts/check_capnp_evolution.py
  --write schema/params.capnp schema/params.capnp.ordinals`.
- User options are command-line flags backed by `schema/params.capnp`, not
  new `GPR_*` environment variables.

## C ABI

- The C API is `gpr/capi/gpr_optim_c.h`, with `GPR_C_ABI_MAJOR`,
  `GPR_C_ABI_MINOR` and `GPR_ABI_CHECK()`. `abi/gpr_optim_c.symbols` records
  the version and every exported function.
- A minor bump counts additions: a function, a field at the end of a
  size-versioned struct, an enumerator. Append each new function to
  `abi/gpr_optim_c.symbols` and bump `GPR_C_ABI_MINOR`.
- A major bump is required for any change that breaks a compiled caller: a
  removed `gpr_*` symbol, a changed signature or a changed struct layout.
- `gpr_dimer_report_t` and `gpr_neb_report_t` carry `struct_size` so they can
  grow within a major version; `gpr_model_config_t` is not size-versioned.
- After a bump, run `python scripts/sync_binding_abi.py --write` to update the
  Fortran, R and Julia pins, add a row to the history table in
  `docs/orgmode/reference/bindings/c.org`, and update the ABI named in
  `docs/orgmode/reference/cpp_api.org` and
  `docs/design/training-policy-hooks.md`; `python/tests/test_docs_examples.py`
  checks all three.
- `test_capi_abi_symbols` (`scripts/check_c_abi.py`) fails when the header,
  the ledger and the library disagree; `scripts/check_bindings_parity.py`
  checks every binding; `scripts/abidiff_capi.sh` diffs the ABI against a
  reference library.

## News fragments

- A change that a user or developer would notice adds one file to
  `docs/newsfragments/`, named `NUMBER.TYPE.md` for an issue or
  `+TOPIC.TYPE.md` without one.
- `TYPE` is one of `security`, `removed`, `deprecated`, `added`, `dev`,
  `changed` or `fixed` (`towncrier.toml`).
- The file holds a short paragraph of plain Markdown.
  `python scripts/check_newsfragments.py` rejects any other name or location;
  `pixi run -e docs towncrier build --draft` previews the release notes.

## Documentation

- Org files under `docs/orgmode/` are the source of the documentation. A new
  page goes into a toctree of `docs/orgmode/index.org`.
- Every code block in the documentation runs under
  `scripts/run_doc_examples.py`, or carries `:eval no` with a `:why` reason
  that says why it cannot. `--coverage` fails on a tracked file with code
  blocks that the runner does not read.
