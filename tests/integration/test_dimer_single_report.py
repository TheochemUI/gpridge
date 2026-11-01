"""The final dimer result has one writer at every launcher rank count."""

import pytest

from test_rank_invariance import GPRD, MPIRUN, RANKS, _run_dimer


@pytest.mark.skipif(GPRD is None, reason="gprd binary not built")
@pytest.mark.skipif(MPIRUN is None, reason="mpirun not available")
@pytest.mark.parametrize("ranks", RANKS)
def test_dimer_emits_one_complete_result(ranks):
    stdout = _run_dimer(ranks)
    assert stdout.count("Oracle calls (dimer total):") == 1, stdout
    assert stdout.count("Final midpoint energy (eV):") == 1, stdout
    assert stdout.count("Final midpoint coordinates (") == 1, stdout
    assert stdout.count("End of final midpoint coordinates") == 1, stdout
