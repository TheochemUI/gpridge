"""The python code blocks of the tutorials run as written.

Blocks are executed in order, as one script per tutorial, up to the first
block that needs a machine-learned potential (it names metatomic), because
the model file is not part of the repository.
"""

import re
from pathlib import Path

import pytest

pytest.importorskip("ase")

DOCS = Path(__file__).resolve().parents[2] / "docs" / "orgmode"
TUTORIALS = [
    "tutorials/ase_functional_dimer.org",
    "tutorials/first_gp_dimer.org",
    "tutorials/pt111_morse.org",
    "reference/bindings/python.org",
]


def runnable_blocks(path: Path) -> list[str]:
    blocks = re.findall(
        r"#\+begin_src python[^\n]*\n(.*?)#\+end_src", path.read_text(), re.S
    )
    out = []
    for block in blocks:
        if "metatomic" in block:
            break
        out.append(block)
    return out


@pytest.mark.parametrize("name", TUTORIALS)
def test_tutorial_code_runs(name, tmp_path, monkeypatch):
    blocks = runnable_blocks(DOCS / name)
    assert blocks, f"{name} has no runnable python block"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GPRIDGE_ROOT", str(DOCS.parents[1]))
    exec(compile("\n".join(blocks), name, "exec"), {"__name__": "__tutorial__"})
