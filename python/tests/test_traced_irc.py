# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Two resolved wells, a repeated basin and malformed path measurements."""

import numpy as np
import pytest

from gpridge import assess_traced_irc


def geometry(q):
    return np.array([[0.0, 0.0, 0.0], [0.0, 1.5, 0.0], [q, 0.0, 0.0]])


def run(oracle, forward, reverse, numbers=(8, 6, 1)):
    return assess_traced_irc(
        oracle, numbers, np.ones(3), geometry(1), geometry(0), geometry(2),
        forward, reverse, 0.005,
    )


@pytest.mark.parametrize("end", [0, 2])
def test_measured_ends_need_opposite_wells(end):
    requests = []

    def wells(x):
        requests.append(x)
        q = x[2, 0]
        f = q * (q - 2)
        delta = x - geometry(q)
        grad = 40 * delta
        grad[2, 0] = 160 * f * (q - 1)
        return 20 * np.sum(delta**2) + 40 * f**2, grad

    report = run(wells, geometry(2), geometry(end))
    assert report["connected"] == report["graph_connected"] == (end == 0)
    assert report["oracle_calls"] == len(requests) == sum(
        report[key] for key in ("deposit_calls", "forward_calls", "reverse_calls", "energy_calls")
    )
    np.testing.assert_array_equal(report["forward"], geometry(2))
    np.testing.assert_array_equal(report["reverse"], geometry(end))
    assert report["reactant_bonds"] != report["product_bonds"]


def test_rejects_incomplete_geometry_and_missing_radius_before_oracle():
    def unused(x):
        pytest.fail("invalid input reached the oracle")

    with pytest.raises(ValueError, match="one finite xyz"):
        run(unused, geometry(0)[:-1], geometry(2))
    with pytest.raises(ValueError, match="radius"):
        run(unused, geometry(0), geometry(2), (8, 97, 1))


def test_oracle_exception_survives_native_relaxation():
    def unavailable(x):
        raise LookupError("surface unavailable")

    with pytest.raises(LookupError, match="surface unavailable"):
        run(unavailable, geometry(0), geometry(2))
