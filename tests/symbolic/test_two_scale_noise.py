import runpy
from pathlib import Path


def test_two_scale_noise_reports_nlml_derivative_sign(capsys):
    root = Path(__file__).resolve().parents[2]

    runpy.run_path(str(root / "scripts" / "two_scale_noise.py"))
    out = capsys.readouterr().out

    assert "0.5(tr_E Cinv - ||alpha_E||^2)" in out
    assert "0.5(tr_G Cinv - ||alpha_G||^2)" in out
