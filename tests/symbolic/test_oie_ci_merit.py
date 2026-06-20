from pathlib import Path
import runpy


def test_oie_ci_merit_derivation_script():
    script = Path(__file__).resolve().parents[2] / "scripts" / "derive_oie_ci_merit.py"
    runpy.run_path(str(script), run_name="__main__")
