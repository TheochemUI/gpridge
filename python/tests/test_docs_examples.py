"""The code blocks of the org documentation pages run as written.

scripts/run_doc_examples.py executes each page as one session. Python
blocks use this interpreter. Shell, C, C++ and Fortran blocks need the
meson build tree (gprn, gprd, libgpr_optim): set GPRIDGE_BUILD_DIR or
build into ./builddir. Without it those blocks are skipped, not failed.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "run_doc_examples.py"
DOCS = ROOT / "docs" / "orgmode"

pytest.importorskip("ase")

spec = importlib.util.spec_from_file_location("run_doc_examples", SCRIPT)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)

PAGES = [
    page
    for page in sorted(DOCS.rglob("*.org"))
    if any(
        b.args.get("eval", "").lower() not in ("no", "never")
        for b in runner.blocks_of(page)
    )
]


def test_every_executable_block_is_run_or_justified():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--lint"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "page",
    [
        DOCS / "howto" / "engine_integration.org",
        DOCS / "tutorials" / "first_gp_dimer.org",
    ],
)
def test_no_python_mode_excludes_python_shell_commands(page):
    blocks = runner.runnable_blocks(page, no_python=True)
    assert all(not runner.needs_python(block) for block in blocks)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_page_runs(page):
    command = [sys.executable, str(SCRIPT), str(page), "--python", sys.executable]
    build = os.environ.get("GPRIDGE_BUILD_DIR")
    if build:
        command += ["--build-dir", build]
    result = subprocess.run(command, capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr
