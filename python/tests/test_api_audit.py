# SPDX-License-Identifier: MIT
"""The local band and its certificate through the Python binding."""

from __future__ import annotations

import numpy as np

from gpr_optim.neb import search_local


def _bowl(positions):
    x = np.asarray(positions, dtype=np.float64)
    return float(0.5 * np.dot(x, x)), x.copy()


def test_search_local_returns_a_band_and_a_separate_certificate():
    result = search_local(
        _bowl,
        np.array([0.3, 0.0, 0.0]),
        np.array([-0.2, 0.0, 0.0]),
        n_images=1,
        fmax=1.0,
        steps=2,
    )
    assert result.n_certificate_calls >= 0
    assert result.index >= 0
    assert result.certified in (True, False)
    assert (
        result.oracle_calls_to_convergence + result.n_certificate_calls
        <= result.oracle_calls
    )


def test_search_local_rejects_a_ragged_pair():
    try:
        search_local(_bowl, np.zeros(3), np.zeros(6), n_images=1, steps=1)
    except ValueError as exc:
        assert "same length" in str(exc)
    else:
        raise AssertionError("a ragged pair was accepted")
