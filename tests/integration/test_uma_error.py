# Copyright (c) gpridge developers
"""A refused coordinate has a measured cost and no reusable surface data."""

import ctypes
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from rgpot_uma_calculator import UmaEngineCalculator


@pytest.mark.parametrize(
    "reason", [b"", b"edge_index shape is [2, 54]", b"model " + b"x" * 4096]
)
def test_rejected_evaluation_clears_results_and_reports_engine_error(reason):
    calculator = UmaEngineCalculator.__new__(UmaEngineCalculator)
    Calculator.__init__(calculator)
    calculator.oracle_calls = 5
    calculator.results = {"energy": -2.0, "forces": [[1.0, 0.0, 0.0]]}
    calculator._handle = 42

    def last_error(handle, dest, length):
        assert handle == calculator._handle
        if dest is None:
            assert length == 0
        else:
            assert length == len(reason) + 1
            ctypes.memmove(dest, reason + b"\0", length)
        return len(reason)

    calculator._library = SimpleNamespace(
        rgpot_engine_force=lambda *_: 2, rgpot_engine_last_error=last_error
    )
    with pytest.raises(RuntimeError, match="status 2") as error:
        calculator.calculate(Atoms("H"))
    assert reason.decode() in str(error.value)
    assert calculator.oracle_calls == 6
    assert calculator.results == {}
