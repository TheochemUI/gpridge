import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def test_missing_generated_schema_hint_names_the_dimer_schema(tmp_path):
    (tmp_path / "tomli.py").write_text("")
    (tmp_path / "capnp.py").write_text("raise ImportError('missing test schema')\n")
    rich = tmp_path / "rich"
    rich.mkdir()
    (rich / "__init__.py").write_text("")
    (rich / "logging.py").write_text("class RichHandler: pass\n")
    (rich / "console.py").write_text("class Console: pass\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, str(ROOT / "schema" / "gen_capnp_params.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "gprd_params.capnp" in result.stderr
    assert "gpr_dimer.capnp" not in result.stderr
