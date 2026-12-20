

# Contributing

This page is the single source for the contribution workflow of GPRidge: how
to set up a checkout, build and test, write a commit and a news fragment, add
a command-line flag or a configuration key, change the documentation, and what
the continuous integration (CI) checks. The published documentation shows the
same page under Development at
<https://gpridge.rgoswami.me/development/contributing.html>, next to the
guides on the documentation build, versions and releases, correctness checks
and performance.

By taking part in this project you agree to follow the
[code of conduct](https://github.com/TheochemUI/gpridge/blob/main/CODE_OF_CONDUCT.md).

The [development quick reference](https://github.com/TheochemUI/gpridge/blob/develop/docs/maintainer/development.md) lists build commands, source paths and
compatibility checks.


## Set up a checkout

Open pull requests against `develop`, the integration branch. The `main`
branch holds released source.

    git clone https://github.com/TheochemUI/gpridge.git
    cd gpridge

Dependencies come from [pixi](https://pixi.sh) (version 0.81.0 or newer;
the manifest solves for linux-64 only). Three tools are not in the default
environment:

-   A C++20 compiler. The default environment has meson, CMake and ninja but no
    compiler. The `python` environment brings GCC 14.
-   Rust 1.89 or newer with `cargo` on the `PATH`. The `rgsaddle`, `rgsafemath`,
    `anneal`, and `rgmin` Rust subprojects are enabled by default
    (`use_rgsafemath`, `use_anneal`, and `use_rgmin` in `meson_options.txt`), and
    `rgsafemath` declares `rust-version = "1.89"`. Only the
    `scalapack` environment installs Rust; elsewhere install it yourself.
-   `cbindgen` 0.29.4, which generates the C headers of those subprojects.
    `scripts/install_cbindgen_pixi.sh` installs it into the active pixi
    environment with `cargo install`. The `install-cbindgen` pixi task of the
    `python` and `scalapack` environments runs the script, and
    `pixi run -e python build` runs that task first. For a meson build in the
    default environment, run `bash scripts/install_cbindgen_pixi.sh` once from
    inside `pixi shell`.

The Prerequisites section of `docs/orgmode/getting-started/installation.org`
lists the full requirements of the library and the Python package.


## Pixi environments

Each environment adds one concern to the default one. Run a task with
`pixi run -e NAME TASK` and open a shell with `pixi shell -e NAME`.

<table border="2" cellspacing="0" cellpadding="6" rules="groups" frame="hsides">


<colgroup>
<col  class="org-left" />

<col  class="org-left" />
</colgroup>
<thead>
<tr>
<th scope="col" class="org-left">Environment</th>
<th scope="col" class="org-left">Purpose</th>
</tr>
</thead>
<tbody>
<tr>
<td class="org-left"><code>default</code></td>
<td class="org-left">C++ build and tests with meson: library dependencies, meson, CMake, ninja, gtest, Catch2, gcovr.</td>
</tr>

<tr>
<td class="org-left"><code>python</code></td>
<td class="org-left">Python bindings (nanobind, meson-python), pytest, GCC 14, Nim. Tasks <code>build</code>, <code>test</code>, <code>test-coverage</code>, <code>bench</code>.</td>
</tr>

<tr>
<td class="org-left"><code>docs</code></td>
<td class="org-left">Documentation: Emacs, Doxygen, doxyrest, Sphinx, lychee, towncrier, Cog.</td>
</tr>

<tr>
<td class="org-left"><code>analysis</code></td>
<td class="org-left">Python 3.11 with ASE, h5py and matplotlib, for plotting and analysing run output.</td>
</tr>

<tr>
<td class="org-left"><code>scalapack</code></td>
<td class="org-left">MPI and ScaLAPACK builds, Rust and libclang, GCC 14, the HPC benchmark and profiling tasks.</td>
</tr>

<tr>
<td class="org-left"><code>cutlass</code></td>
<td class="org-left">CUDA compiler and CUTLASS headers, for the optional CUTLASS GEMM path.</td>
</tr>

<tr>
<td class="org-left"><code>scalapack-cutlass</code></td>
<td class="org-left"><code>scalapack</code> and <code>cutlass</code> together.</td>
</tr>

<tr>
<td class="org-left"><code>gpu-scalapack</code></td>
<td class="org-left"><code>scalapack</code> with the CUDA 12.8 toolkit and the cu128 PyTorch wheels.</td>
</tr>

<tr>
<td class="org-left"><code>bench</code></td>
<td class="org-left">asv benchmark tasks on top of <code>scalapack</code>.</td>
</tr>

<tr>
<td class="org-left"><code>symbolic</code></td>
<td class="org-left">SymPy derivations (tasks <code>derive-*</code>).</td>
</tr>

<tr>
<td class="org-left"><code>proofs</code></td>
<td class="org-left">Coq and Lean proofs under <code>proofs/</code>.</td>
</tr>

<tr>
<td class="org-left"><code>petmad-assets</code></td>
<td class="org-left">Fetches the PET-MAD model and configuration (tasks <code>prepare-petmad-*</code>).</td>
</tr>

<tr>
<td class="org-left"><code>jcim</code></td>
<td class="org-left">Builds the figures of the JCIM manuscript (<code>paper/jcim/build.sh</code>).</td>
</tr>
</tbody>
</table>

Run `pixi task list -e NAME` for the tasks of an environment.


## Build and test


### C++ library and drivers

    pixi shell
    meson setup builddir -Dwith_tests=true
    meson compile -C builddir
    meson test -C builddir

`-Dwith_tests=true` builds the test targets and the `gprd` and `gprn` drivers
they need. The build type defaults to release. The default build compiles the
Rust subprojects, so install `cbindgen` first (see above).

Meson groups the tests into suites. `meson test -C builddir --list` prints
every test with its suite, and `--suite NAME` selects one.

<table border="2" cellspacing="0" cellpadding="6" rules="groups" frame="hsides">


<colgroup>
<col  class="org-left" />

<col  class="org-left" />
</colgroup>
<thead>
<tr>
<th scope="col" class="org-left">Suite</th>
<th scope="col" class="org-left">Content</th>
</tr>
</thead>
<tbody>
<tr>
<td class="org-left"><code>gpridge</code></td>
<td class="org-left">The default suite: unit and integration tests of the library.</td>
</tr>

<tr>
<td class="org-left"><code>gpridge:quantum</code></td>
<td class="org-left">The quantum-path tests.</td>
</tr>

<tr>
<td class="org-left"><code>gpridge:gp</code></td>
<td class="org-left">Five checks of pair-local directional curvature and GP iteration limits.</td>
</tr>

<tr>
<td class="org-left"><code>gpridge:docs</code></td>
<td class="org-left">The documentation examples and their lint, see below.</td>
</tr>

<tr>
<td class="org-left"><code>gpridge:install</code></td>
<td class="org-left">Checks of an installed library.</td>
</tr>

<tr>
<td class="org-left"><code>rgpot</code>, <code>ira</code></td>
<td class="org-left">Tests of the vendored subprojects.</td>
</tr>
</tbody>
</table>

Run a single test by name, for example
`meson test -C builddir test_kernel_properties --print-errorlogs`.


### Python bindings

    pixi run -e python build
    pixi run -e python test

`build` runs `pip install --no-build-isolation -e .` and depends on
`install-cbindgen`. `test` runs `pytest python/tests/ tests/integration/`.
`test-coverage` runs the same tests with `pytest-cov` and fails below 100
percent line coverage of `python/gpridge`.


### Optional features

Optional dependencies are meson options, listed in `meson_options.txt`: for
example `-Duse_capnp=true` for Cap'n Proto configuration files,
`-Duse_hdf5=false` to drop HDF5, and `-Dlinalg_backend=scalapack` for the
distributed backend. The CUTLASS path has its own pixi tasks,
`test-cutlass-gemm` and `test-cutlass-rff`, in the `cutlass` environment.


## Commit messages

Commit subjects follow [Conventional Commits](https://www.conventionalcommits.org/):
`type(scope): summary`, with the scope optional, in the imperative mood and
without a trailing period. The types in the history are `fix`, `docs`,
`test`, `chore`, `feat`, `style`, `perf`, `build` and `tools`. Examples from
the history:

    fix(env): declare the locked Linux virtual packages
    perf(gp): use pair tiles for open-boundary directional curvature
    docs(contributing): bring CONTRIBUTING.org in line with the markdown

Keep one logical change per commit. Close an issue with `Fixes #NUMBER` in
the pull request description.


## News fragments

The release notes in `CHANGELOG.md` are assembled by
[towncrier](https://towncrier.readthedocs.io/) from files in
`docs/newsfragments/`. A change that a user or developer would notice adds
one fragment. The file name is `TOPIC.TYPE.md`, with a leading `+` when no
issue number applies, as in `+irc-vibrational-minimum.changed.md`; with an
issue number, the name is `NUMBER.TYPE.md`. `TYPE` is one of the directories
declared in `towncrier.toml`:

<table border="2" cellspacing="0" cellpadding="6" rules="groups" frame="hsides">


<colgroup>
<col  class="org-left" />

<col  class="org-left" />
</colgroup>
<thead>
<tr>
<th scope="col" class="org-left">Type</th>
<th scope="col" class="org-left">Section in the release notes</th>
</tr>
</thead>
<tbody>
<tr>
<td class="org-left"><code>security</code></td>
<td class="org-left">Security</td>
</tr>

<tr>
<td class="org-left"><code>removed</code></td>
<td class="org-left">Removed</td>
</tr>

<tr>
<td class="org-left"><code>deprecated</code></td>
<td class="org-left">Deprecated</td>
</tr>

<tr>
<td class="org-left"><code>added</code></td>
<td class="org-left">Added</td>
</tr>

<tr>
<td class="org-left"><code>dev</code></td>
<td class="org-left">Developer</td>
</tr>

<tr>
<td class="org-left"><code>changed</code></td>
<td class="org-left">Changed</td>
</tr>

<tr>
<td class="org-left"><code>fixed</code></td>
<td class="org-left">Fixed</td>
</tr>
</tbody>
</table>

The file holds a short paragraph in plain Markdown. Preview the notes without
writing any file:

    pixi run -e docs towncrier build --draft

Towncrier drops a file whose name does not end in `.TYPE.md` for a declared
type, without a warning. The pre-commit hook `newsfragments` runs
`scripts/check_newsfragments.py`, which rejects such files and fragments
outside `docs/newsfragments/`.


## Formatting and pre-commit

Run the hooks before opening a pull request. The configuration is
`.pre-commit-config.yaml`:

    uvx prek -a
    uvx prek install

The first command checks every file. The second installs the git hook. The
standard `pre-commit run --all-files` reads the same configuration. The hooks
are:

-   Trailing whitespace and end-of-file fixes, a YAML check and a check for
    large files.
-   `clang-format` v16.0.6 with the style in `.clang-format`, on C and C++
    files outside `subprojects/` and `thirdparty/`.
-   `ruff` v0.9.7 with its default rules, and `ruff-format`, on Python files.
-   `meson format -i` on `meson.build` files outside `subprojects/`.
-   `scripts/check_newsfragments.py`, described above.

CI also runs `tools/check_copyright.py`. Every file that is not vendored
carries the notice `Copyright (c) gpridge developers`, and the check fails on
any other copyright line.

Conventions for the code:

-   C++20. Public declarations carry a Doxygen comment (`///` or `/** */`)
    that starts with `@brief`, because the C++ API reference is generated from
    these comments.
-   A new option is a command-line flag backed by a field of the Cap'n Proto
    schema, as described below, and not a new environment variable.
-   Python follows the ruff defaults.


## Add a command-line flag

`gprn` and `gprd` are separate drivers with separate parsers.


### A `gprn` flag

All of the steps are in `drivers/gprn`:

1.  Add a member with its default to the `CliArgs` struct in `Gprn.h`.
2.  Add a row to the `kFlagDocs` table in `FlagDocs.h`: `{"Group", "--flag <ARG>", "Meaning.
       Default X."}`. `gprn --help` prints this table, and the CLI reference page
    is generated from it. State the default in the text; the generator checks
    it against the `CliArgs` initializer.
3.  Register the flag in `parseCli` in `Cli.cpp`: `boolOpt`, `intOpt`, `longOpt`,
    `doubleOpt`, `strOpt` or `cstrOpt` for a plain value, or
    `parser.add(Option("--flag").argName("ARG").handler(...))` when the value
    needs parsing.
4.  Copy the value into the configuration object where `NebConfig.cpp` builds
    `GPNEBConfig`, for example `config.rff_features = cli.rff_features;`.
5.  Add a `add("name", ...)` line to `cliArgLines` in `Cli.cpp`. It feeds
    `gprn --dump-cli-args` and the parameters logged to MLflow. The CLI tests
    in `tests/gpr/GprnCliTest.cpp` use the dump.
6.  If the option also has a TOML key, copy it from the configuration message
    in `applyConfigFileToCliArgs`, see the next section.

Then regenerate the reference and run the check:

    python scripts/gen_cli_reference.py --write
    python scripts/gen_cli_reference.py --check

The generator reads `kFlagDocs`, the registrations and the `CliArgs`
initializers. It fails when a flag has no row, when a row has no flag, or when
a default in the text differs from the initializer. Hand-written text for a
flag goes in `docs/cli_overrides.toml`, never in the generated pages.


### A `gprd` flag

Register the flag with `parser.add(Option("--flag")...)` in
`drivers/gprd/Cli.cpp`, with
`.argName(...)`, a `.help(...)` text that says more than the flag name, and a
`.handler(...)` that writes a member of the `CliArgs` struct in
`drivers/gprd/Gprd.h`.
Options shared by both drivers, such as `--potential`, live in
`gpr/cli/PotentialOptions.h`. Run the same generator and check.


## Add a TOML configuration key

`gprn --config run.toml` reads TOML and also accepts a binary Cap'n Proto
message. Both end in the schema `schema/params.capnp`, and the code that
reads them is built only with `-Duse_capnp=true`. A new key touches these
files:

1.  `schema/params.capnp`: add a field to the sub-struct that owns it. Give it
    the next free ordinal of that struct and a default that reproduces the
    behaviour without the field. Never renumber, retype or remove a field.
    Raise `currentSchemaVersion` by one. Name the matching flag in the field's
    comment.
2.  `schema/params.capnp.ordinals`: record the field. Run
    `python scripts/check_capnp_evolution.py --write schema/params.capnp
       schema/params.capnp.ordinals` and review the added line. The meson test
    `test_capnp_evolution_params` compares the two files.
3.  `managers/io/TomlConfigLoader.cpp`: add the key to the allowed-key list of
    its table (`rejectUnknownKeys`, which makes an unknown key an error) and
    read it with `setIfPresent<T>(table, "key", setter)`.
4.  `managers/io/CapnProtoNebLoader.cpp`: copy the field into `GPNEBConfig`.
5.  `drivers/gprn/ConfigFile.cpp`: copy the value in
    `applyConfigFileToCliArgs`. The file
    fills the `CliArgs` baseline and the parser overwrites only the fields
    whose flags are on the command line, so a flag wins over the file.

Then regenerate the reference page and run the check:

    python scripts/gen_config_reference.py
    python scripts/gen_config_reference.py --check

The generator takes the key list from the `setIfPresent` calls, resolves each
field in the schema and the flag it mirrors, and takes the default and the
meaning from the CLI reference. A key without a flag needs an entry in the
`NO_FLAG` table of the script. The design page
`docs/orgmode/development/design/params_capnp.org` explains the schema.


## Documentation

The sources are org files under `docs/orgmode/`. The page
`docs/orgmode/development/docs.org` describes the build in full. The steps for
a new or changed page:

1.  Pick the page type, one of tutorial, how-to, explanation or reference, and
    put the file in `tutorials/`, `howto/`, `explanation/` or `reference/`.
    Theory and design pages that are not user guides live in
    `explanation/theory/` and `development/design/`.
2.  Start the file with `#+TITLE:` and `#+OPTIONS: toc:nil todo:nil num:nil
       author:nil`. Write math in `\( \)` and link other pages with
    `[[file:../howto/gpneb.org][text]]`.
3.  Add the page to the toctree in `docs/orgmode/index.org`.
4.  Mark every code block. A `python`, `bash`, `sh`, `c`, `cpp` or `fortran`
    block runs in CI against the build. Use `#+begin_src bash :eval no :why
       REASON` for a block that must not run, and put output in a
    `#+begin_example` block. Put `#+DOC_OUTPUT:` directly before that block to
    have the runner check it against the output of the block, and write a
    value that varies between machines as `<s>`, `<n>` or another placeholder.
    The docstring of `scripts/run_doc_examples.py` lists the header arguments
    and the placeholders.
5.  Run the example runner, the lint and the export:

    python3 scripts/run_doc_examples.py --lint docs/orgmode/howto/PAGE.org
    pixi run -e python python scripts/run_doc_examples.py docs/orgmode/howto/PAGE.org -v --build-dir builddir
    pixi run -e docs mkrst

After a change to a flag, a key or a Fortran symbol, regenerate the reference
instead of editing it by hand: `scripts/gen_cli_reference.py`,
`scripts/gen_config_reference.py` or `scripts/gen_fortran_reference.py`.
`pixi run -e docs check-docs-reference` runs the reference checks and verifies that every flag in a documented `gprn` or `gprd` command exists.

Files that exist both as org and markdown, such as this one, have the org file
as the source. Regenerate the markdown with
`scripts/org_to_md.sh CONTRIBUTING.org` and never edit it by hand.


## What CI checks

The workflows are in `.github/workflows/`. Each runs on pushes and pull
requests unless the table says otherwise.

<table border="2" cellspacing="0" cellpadding="6" rules="groups" frame="hsides">


<colgroup>
<col  class="org-left" />

<col  class="org-left" />
</colgroup>
<thead>
<tr>
<th scope="col" class="org-left">Workflow</th>
<th scope="col" class="org-left">Checks</th>
</tr>
</thead>
<tbody>
<tr>
<td class="org-left"><code>c-cpp.yml</code></td>
<td class="org-left">Release build and <code>meson test</code> with and without Cap'n Proto; a debug build with coverage that fails below 66.5 percent line coverage; the Python build and <code>test-coverage</code>.</td>
</tr>

<tr>
<td class="org-left"><code>pre-commit.yml</code></td>
<td class="org-left">The pre-commit hooks, <code>tools/check_copyright.py</code>, and an audit of files larger than 1 MB.</td>
</tr>

<tr>
<td class="org-left"><code>docbuilder.yml</code></td>
<td class="org-left">The reference pages against the sources, the flags of every documented <code>gprn</code> and <code>gprd</code> command, the documentation code blocks (lint, then every block run against a build), the Sphinx HTML build with warnings as errors, a lychee link check, and deployment of the site from <code>main</code> when the repository variable <code>DOCS_DEPLOY</code> is <code>true</code>.</td>
</tr>

<tr>
<td class="org-left"><code>version-sot.yml</code></td>
<td class="org-left">That every copy of the version matches <code>meson.build</code> and that the news fragments render.</td>
</tr>

<tr>
<td class="org-left"><code>correctness.yml</code></td>
<td class="org-left">The kernel and parser tests under AddressSanitizer and UndefinedBehaviorSanitizer, and a short fuzzing run of the TOML and binary parsers.</td>
</tr>

<tr>
<td class="org-left"><code>wheels.yml</code></td>
<td class="org-left">The source distribution and the wheels, an install of each in a clean environment, and the PyPI upload for stable tags.</td>
</tr>

<tr>
<td class="org-left"><code>native-registries.yml</code></td>
<td class="org-left">The pkg-config and CMake package, the Fortran fpm package, the Rust <code>gpridge-sys</code> crate, the R and Julia packages, and the conda recipe. Nothing is uploaded.</td>
</tr>

<tr>
<td class="org-left"><code>formal.yml</code></td>
<td class="org-left">The Lean and Rocq developments, and that no proof is admitted or left unfinished.</td>
</tr>

<tr>
<td class="org-left"><code>lammps-oracle.yml</code></td>
<td class="org-left">The LAMMPS pair style through <code>gprn</code> and <code>gprd</code>.</td>
</tr>

<tr>
<td class="org-left"><code>ci_benchmark.yml</code></td>
<td class="org-left">Pull requests into <code>main</code>: asv benchmarks of the head against <code>main</code>, reported by <code>ci_bench_commenter.yml</code>.</td>
</tr>
</tbody>
</table>

To reproduce a CI failure, run the command that the failing step prints from
the repository root, in the pixi environment the workflow selects.


## Benchmarks and performance changes

A change that is meant to make code faster needs a measurement before and
after. The pixi task `pixi run -e python bench` runs
`scripts/bench_compare.nim`. It builds the base branch (`main` by default)
and the current `HEAD` in separate worktrees, runs the asv benchmarks of
`benchmarks/` on both, and compares them with `asv-spyglass`. Pass another
base branch after `nim r scripts/bench_compare.nim`. Add a benchmark as a
class in `benchmarks/` that follows the asv conventions. The page
`docs/orgmode/development/developer/performance.org` lists the hot paths and
the coding patterns that matter in them.


## Submit the change

Push the branch to your fork and
[open a pull request](https://github.com/TheochemUI/gpridge/compare).
A maintainer reviews it and may ask for changes. Before opening it:

-   The hooks pass (`uvx prek -a`).
-   `meson test -C builddir` passes, and `pixi run -e python test` passes when
    the change touches the Python package.
-   A news fragment is present when the change is user-visible.
-   Generated reference pages are regenerated, and every new documentation page
    is in the toctree.
