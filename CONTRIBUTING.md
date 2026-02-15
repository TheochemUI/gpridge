# Contributing

We love pull requests from everyone. By participating in this project, you
agree to abide by the [code of conduct].

[code of conduct]: https://github.com/TheochemUI/gpr_optim/blob/main/CODE_OF_CONDUCT.md

## Getting Started

```bash
# Clone and set up
git clone https://github.com/TheochemUI/gpr_optim.git
cd gpr_optim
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
pipx run pre-commit run --all-files
```

For best results, consider installing the `git` hook as well.

```bash
pipx run pre-commit install
```

Push to your fork and [submit a pull request][pr].

[pr]: https://github.com/TheochemUI/gpr_optim/compare

At this point you're waiting on us. We like to at least comment on pull requests
within four business days (and, typically, three business days). We may suggest
some changes or improvements or alternatives.

Some things that will increase the chance that your pull request is accepted:

- Write tests.
- Follow the commit style below.
- Add a [towncrier] news fragment to `docs/newsfragments/`.

[towncrier]: https://towncrier.readthedocs.io/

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

## Code Style

- C++ code is formatted with `clang-format` (configuration at `.clang-format`).
- Python code follows standard formatting conventions.
- Doxygen docstrings use Javadoc style (`/** @brief ... */`).
