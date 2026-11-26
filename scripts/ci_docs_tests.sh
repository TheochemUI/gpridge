#!/usr/bin/env bash
# Run every code example of the documentation against a build and against the
# installed library. This is the entry point for CI and developer checks:
#
#   scripts/ci_docs_tests.sh            # build tree ./builddir
#   BUILD_DIR=out scripts/ci_docs_tests.sh
#   BUILD_DIR_CAPNP=builddir-capnp scripts/ci_docs_tests.sh   # also the use_capnp blocks
#
# The examples use the small potentials only (Lennard-Jones, Morse, the rgpot
# test surfaces, EMT). None of them calls GFN2, xtb or a UMA model.
#
# Steps:
#   1. annotation lint and coverage (every doc file with code is a source or
#      explained in EXCLUDED)
#   2. meson test --suite docs: shell, C, C++, Fortran and Rust blocks and
#      the output listings against the build tree
#   3. meson install into a scratch DESTDIR, then the C, Fortran, Rust, R
#      and Julia pages again, against the installed library through
#      pkg-config (R and Julia blocks run where Rscript and julia exist)
#   4. pytest python/tests/test_docs_examples.py: the Python blocks, and the
#      docstring examples of the package
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

build="${BUILD_DIR:-builddir}"
python="${PYTHON:-python3}"
destdir="$(mktemp -d "${TMPDIR:-/tmp}/gpridge-docs-install.XXXXXX")"
trap 'rm -rf "$destdir"' EXIT

echo "== lint and coverage"
"$python" scripts/run_doc_examples.py --lint
"$python" scripts/run_doc_examples.py --coverage

if [ ! -f "$build/build.ninja" ]; then
    echo "== configure $build"
    meson setup "$build"
fi
echo "== build"
meson compile -C "$build"

echo "== meson test --suite docs"
meson test -C "$build" --suite docs --print-errorlogs

if [ -n "${BUILD_DIR_CAPNP:-}" ]; then
    echo "== blocks that need a use_capnp=true build"
    capnp_pages=$(
        "$python" scripts/run_doc_examples.py --list --kinds shell \
            | xargs grep -l "needs-option use_capnp"
    )
    # shellcheck disable=SC2086
    "$python" scripts/run_doc_examples.py --build-dir "$BUILD_DIR_CAPNP" \
        --strict $capnp_pages
fi

echo "== installed library"
meson install -C "$build" --no-rebuild --destdir "$destdir" >/dev/null
installed_pages=$(
    {
        "$python" scripts/run_doc_examples.py --list --kinds c,fortran,rust,r,julia
        "$python" scripts/run_doc_examples.py --list --kinds shell \
            | xargs grep -l -- ":needs-install" || true
    } | sort -u
)
# shellcheck disable=SC2086
"$python" scripts/run_doc_examples.py --build-dir "$build" \
    --prefix "$destdir" --strict $installed_pages

echo "== python blocks and docstring examples"
GPRIDGE_BUILD_DIR="$build" "$python" -m pytest -q \
    python/tests/test_docs_examples.py python/tests/test_docstring_examples.py \
    tests/integration/test_doc_example_runner.py
