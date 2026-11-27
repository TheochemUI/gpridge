import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "score_baker_uma", ROOT / "bench" / "baselines" / "score_baker_uma.py"
)
assert spec is not None and spec.loader is not None
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def _board(tmp_path, barrier_line):
    base = tmp_path / "fsm" / "cell"
    base.mkdir(parents=True)
    (base / "summary.json").write_text(
        json.dumps(
            {
                "total_wrapper_calls": 10,
                "forward_barrier_eV": 1.0,
                "fsm_secs": 5.0,
                "ts_secs": 1.0,
            }
        )
    )
    gp = tmp_path / "gp" / "cell"
    gp.mkdir(parents=True)
    (gp / "gprn.out").write_text(
        "Converged: yes\n"
        f"{barrier_line}\n"
        "Oracle calls: 3\n"
        "Elapsed time: 1.0\n"
    )
    return tmp_path / "gp", tmp_path / "fsm"


def test_printed_nan_barrier_is_flagged(tmp_path, monkeypatch, capsys):
    gp, base = _board(
        tmp_path,
        "Barrier energy (eV): nan  (forward: E_saddle - E_reactant)",
    )
    monkeypatch.setattr("sys.argv", ["score_baker_uma.py", str(gp), str(base)])
    assert score.main() == 0
    out = capsys.readouterr().out
    assert "CHANNEL?" in out
    assert "bar=nan" in out


def test_finite_barrier_on_the_reference_is_not_flagged(tmp_path, monkeypatch, capsys):
    gp, base = _board(tmp_path, "Barrier energy (eV): 1.0")
    monkeypatch.setattr("sys.argv", ["score_baker_uma.py", str(gp), str(base)])
    assert score.main() == 0
    out = capsys.readouterr().out
    assert "CHANNEL?" not in out
    assert "bar=1.0000" in out


@pytest.mark.parametrize(
    ("line", "bar_text", "rejected"),
    [
        ("Barrier energy (eV): 2", "bar=2.0000", None),
        ("Barrier energy (eV): 0", "bar=0.0000", None),
        ("Barrier energy (eV): 9e-05", "bar=0.0001", "bar=9.0000"),
        ("Barrier energy (eV): 1e-05", "bar=0.0000", "bar=1.0000"),
        ("Barrier energy (eV): -0.5", "bar=-0.5000", None),
        ("Barrier energy (eV): nan", "bar=nan", None),
    ],
)
def test_iostream_barrier_spellings(tmp_path, monkeypatch, capsys, line, bar_text, rejected):
    gp, base = _board(tmp_path, line)
    monkeypatch.setattr("sys.argv", ["score_baker_uma.py", str(gp), str(base)])
    assert score.main() == 0
    out = capsys.readouterr().out
    assert bar_text in out
    if rejected is not None:
        assert rejected not in out
