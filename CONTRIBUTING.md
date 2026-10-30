# Contributing

We love pull requests from everyone. By participating in this project, you
agree to abide by the [code of conduct].

[code of conduct]: https://github.com/TheochemUI/gpridge/blob/main/CODE_OF_CONDUCT.md

## Getting Started

```bash
# Clone and set up
git clone https://github.com/TheochemUI/gpridge.git
cd gpridge
pixi shell

# Build and test
meson setup builddir -Dwith_tests=true
meson compile -C builddir
meson test -C builddir
```

For the Python bindings:

```bash
pixi run -e python build
pixi run -e python test
```

## Submitting Changes

**Do** run `pre-commit` before actually submitting pull requests!

```bash
uvx prek -a
```

For best results, consider installing the `git` hook as well.

```bash
uvx prek install
```

Push to your fork and [submit a pull request][pr].

[pr]: https://github.com/TheochemUI/gpridge/compare

At this point you're waiting on us. We like to at least comment on pull requests
within four business days (and, typically, three business days). We may suggest
some changes or improvements or alternatives.

Some things that will increase the chance that your pull request is accepted:

- Write tests.
- Follow the commit style below.
- Add a [towncrier] news fragment to `docs/newsfragments/`.

[towncrier]: https://towncrier.readthedocs.io/

## Pixi Tasks

| Task       | Command                       | Environment | Description                      |
|------------|-------------------------------|-------------|----------------------------------|
| Build      | `pixi run -e python build`    | `python`    | Build Python bindings            |
| Test       | `pixi run -e python test`     | `python`    | Run pytest suite                 |
| Bench      | `pixi run -e python bench`    | `python`    | A/B benchmark comparison vs main |
| Docs       | `pixi run -e docs docbld`     | `docs`      | Sphinx book + doxyYoda C++ HTML  |
| Sphinx     | `pixi run -e docs sphinxbld`  | `docs`      | Build Sphinx user docs           |
| Serve docs | `pixi run -e docs srv_docs`   | `docs`      | Build and serve docs locally     |

## Commit Style

A sample **good commit** is:

```
GaussianProcessRegression: refactor Cholesky solve path

Replaced inline Eigen LLT calls with gpr::linalg::cholesky() so the
backend abstraction is used consistently.

Co-authored-by: Joel Doe <joel@iexistreally.com>
```

The commit should clearly have:

- The name of the file, topic, or namespace you changed **something:**
- A line describing **something:**
- An _(optional)_ paragraph explaining why the change was done.
- **Co-authorship** is mandatory if applicable.

## Benchmarking

Before submitting performance-related PRs, run the A/B benchmark comparison
to verify there's no regression:

```bash
pixi run -e python bench
```

This compiles and runs `scripts/bench_compare.nim`, which creates isolated
`uv` venvs and a git worktree, builds both branches in parallel, benchmarks
them sequentially (to avoid CPU contention), then compares with
[asv-spyglass](https://github.com/airspeed-velocity/asv_spyglass).

```bash
# Compare against a different base branch
pixi run -e python -- nim r scripts/bench_compare.nim develop

# Keep venvs and results for debugging
pixi run -e python -- nim r scripts/bench_compare.nim main --keep-venvs
```

## Code Style

- C++ code is formatted with `clang-format` (configuration at `.clang-format`).
- Python code follows standard formatting conventions.
- Nim scripts use standard Nim style (camelCase procs, 2-space indent).
- Doxygen docstrings use Javadoc style (`/** @brief ... */`).

## Performance Guidelines

When working on performance-critical code (distance computation, gradient
evaluation, optimizer iteration loops):

- **Prefer Eigen block operations** over scalar pointer loops
  (`setZero()`, `setConstant()`, `.block()`, `.diagonal()`)
- **Pre-compute loop-invariant quantities** outside inner loops (e.g.,
  x2-dependent inverse distances, frozen atom positions)
- **Avoid heap allocations** inside iteration loops: pre-allocate vectors
  before the loop and reuse with `.noalias()`
- **Use `.noalias()`** for matrix products where destination doesn't alias source
- **Always benchmark** before and after with `pixi run -e python bench`
- Add a [towncrier] news fragment under `docs/newsfragments/` (category: `changed`)

## Sphinx Documentation

User-facing documentation lives in `docs/orgmode/` as Org-mode files,
arranged as tutorials, how-to guides, explanation, reference and
development pages, and is published at
<https://theochemui.github.io/gpridge/>. The C++ API is generated two
ways. Doxygen XML is folded into the Sphinx site via doxyrest. A sibling
doxyYoda HTML tree lands in `docs/build/api-cpp/`.

```bash
# Full site (org -> rst, Doxygen, Sphinx) + sibling doxyYoda HTML
pixi run -e docs docbld

# Sphinx only; nitpicky, and any warning fails the build
pixi run -e docs sphinxbld

# Reference pages: TOML keys, CLI flags and the Fortran API
pixi run -e docs check-docs-reference
```

`check-docs-reference` fails when a TOML key, a CLI flag or a public
Fortran symbol is missing from its reference page;
`pixi run -e docs gen-config-reference` and
`pixi run -e docs gen-fortran-reference` regenerate the two generated
pages.
