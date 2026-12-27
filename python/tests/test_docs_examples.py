"""The code blocks of the documentation run as written.

scripts/run_doc_examples.py executes each page (org pages, README, python
README, Markdown pages) as one session and checks every ``#+DOC_OUTPUT:``
listing against the output of the block before it. Python blocks use this
interpreter. Shell, C, C++, Fortran and Rust blocks need the meson build
tree (gprn, gprd, libgpridge): set GPRIDGE_BUILD_DIR or build into
./builddir. Without it those blocks are skipped, not failed.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

# Each block starts a compiler, cargo or a shell that would inherit the
# sanitizer runtime preloaded into this interpreter, and rustc hangs on it.
# The meson docs suite runs the same blocks against the sanitized build.
pytestmark = pytest.mark.sanitizer_incompatible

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
    for page in runner.source_pages()
    if runner.runnable_blocks(page, no_python=False)
]


def test_every_documentation_file_with_code_is_a_source():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--coverage"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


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


def _documentation_build_dir():
    configured = os.environ.get("GPRIDGE_BUILD_DIR")
    candidates = [Path(configured)] if configured else []
    candidates += [ROOT / "builddir", ROOT / "build"]
    for candidate in candidates:
        if (candidate / "gprn").is_file():
            return candidate
    return None


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_page_runs(page):
    command = [sys.executable, str(SCRIPT), str(page), "--python", sys.executable]
    build = _documentation_build_dir()
    if build is not None:
        command += ["--build-dir", str(build)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr


def header_abi():
    import re

    header = (ROOT / "gpr" / "capi" / "gpridge_c.h").read_text()
    major = re.search(r"#define GPR_C_ABI_MAJOR (\d+)", header).group(1)
    minor = re.search(r"#define GPR_C_ABI_MINOR (\d+)", header).group(1)
    return f"{major}.{minor}"


def test_cpp_reference_names_the_current_abi():
    text = (DOCS / "reference" / "cpp_api.org").read_text()
    assert f"ABI {header_abi()}," in text


def test_c_abi_history_ends_at_the_current_version():
    text = (DOCS / "reference" / "bindings" / "c.org").read_text()
    assert f"| {header_abi()}  |" in text


def test_policy_hooks_note_names_the_current_abi():
    minor = header_abi().split(".")[1]
    text = (ROOT / "docs" / "design" / "training-policy-hooks.md").read_text()
    assert f"current C ABI is {header_abi()}" in text
    assert f"`GPR_C_ABI_MINOR` is {minor}" in text


def test_termination_reason_table_lists_every_name_the_binding_returns():
    import re

    binding = (ROOT / "python" / "gpridge" / "_core.cpp").read_text()
    start = binding.index('"get_termination_reason"')
    returned = set(re.findall(r'return "([a-z_]+)";', binding[start : start + 2500]))
    page = (DOCS / "reference" / "bindings" / "python.org").read_text()
    table = page[page.index("** Termination reasons") :]
    listed = set(re.findall(r"^\| =([a-z_]+)=", table, re.M))
    assert returned
    assert returned <= listed, sorted(returned - listed)


def test_doxygen_header_comments_avoid_rst_substitutions():
    """Doxygen comments rendered by doxyrest must not trigger reST substitutions."""
    import re

    dox_comment = re.compile(r"/\*\*[\s\S]*?\*/|/\*![\s\S]*?\*/|///[^\n]*|//![^\n]*")
    inline_verbatim = re.compile(r"``[^`\n]*``|`[^`\n]*`|@f\$[^$]*@f\$")
    markdown_table_row = re.compile(r"^[ \t*]*(?:\|[^\n|]+)+\|[ \t]*$", re.MULTILINE)
    rst_substitution = re.compile(
        r"""(?<![^\s\-:/'"<(\[{])\|(?!\|)(?:[^\s|\n]|[^\s|\n][^|\n]*[^\s|\n])\|(?!\|)(?=$|[\s\-.,:;!?\\/'"\)\]\}>^])"""
    )
    # docutils does not end a substitution at a bar followed by another bar,
    # so `|L||L^T|` is one reference named L||L^T. `||norm||` does not match.
    rst_adjacent = re.compile(
        r"""(?<![^\s\-:/'"<(\[{])\|(?!\|)[^\s|\n][^|\n]*\|(?:\|[^\s|\n][^|\n]*)+\|(?!\|)(?=$|[\s\-.,:;!?\\/'"\)\]\}>^])"""
    )

    def _blank(match: re.Match[str]) -> str:
        return re.sub(r"[^\n]", " ", match.group(0))

    findings: list[str] = []
    for header in sorted((ROOT / "gpr").rglob("*")):
        if header.suffix not in (".h", ".hpp"):
            continue
        text = header.read_text(encoding="utf-8")
        for comment in dox_comment.finditer(text):
            cleaned = markdown_table_row.sub(
                _blank, inline_verbatim.sub(_blank, comment.group(0))
            )
            for pattern in (rst_substitution, rst_adjacent):
                for match in pattern.finditer(cleaned):
                    line = text.count("\n", 0, comment.start() + match.start()) + 1
                    rel = header.relative_to(ROOT)
                    findings.append(f"{rel}:{line}: {match.group(0)}")

    assert not findings, (
        "Doxygen comments contain reST substitution syntax (write abs(...) or norm(...) instead): "
        + ", ".join(findings)
    )
