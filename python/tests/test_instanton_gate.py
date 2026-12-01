# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Verify the instanton GP gate on an analytic quartic potential."""

import numpy as np

from gpridge.instanton.gate import Gate


class QuarticBarrier:
    """The potential (x² − 1)² / 4 with unit mass has saddle frequency one."""

    @staticmethod
    def eval(positions, hessian=False):
        x = positions[:, 0]
        return (
            (x**2 - 1.0) ** 2 / 4.0,
            (x * (x**2 - 1.0))[:, None],
            (3.0 * x**2 - 1.0)[:, None, None] if hessian else None,
        )


def test_quartic_gate_keeps_a_bounded_training_set_and_counts_hessian_shifts():
    mass = np.array([2.0])
    potential = QuarticBarrier()

    def raw(positions, derivative_order):
        assert derivative_order in (0, 1)
        return potential.eval(positions)

    gate = Gate(raw, [0.0], 0.25, [0.0], [[-1.0]], mass, budget=2)
    points = np.array([[-0.4], [0.21], [0.41]])
    x = points[:, 0]
    energy, gradient, hessian = gate.mean_pes(points, 2)
    np.testing.assert_allclose(energy, 0.25 - x**2 / 2)
    np.testing.assert_allclose(gradient[:, 0], -x)
    np.testing.assert_allclose(hessian[:, 0, 0], -np.ones_like(x))
    assert gate.as_dict()["gradient_evaluations"] == 0

    exact_energy, exact_gradient, _ = potential.eval(points)
    energy, _, _ = gate.pes(points, 0)
    np.testing.assert_allclose(energy, exact_energy)
    assert gate.as_dict()["observations"] == 0
    gate.observe(points)
    energy, gradient, _ = gate.eval(points[-2:])
    np.testing.assert_allclose(energy, exact_energy[-2:], atol=1e-8, rtol=0)
    np.testing.assert_allclose(gradient, exact_gradient[-2:], atol=1e-8, rtol=0)

    _, measured_hessian, _ = gate.hessian_check(points[-2:])
    np.testing.assert_allclose(
        measured_hessian[:, 0, 0], 3.0 * x[-2:] ** 2 - 1, atol=1e-9, rtol=0
    )
    counts = gate.as_dict()
    assert counts["observations"] == 2
    assert counts["hessian"] == 2
    assert counts["displaced_gradients"] == 4
    assert counts["gradient_evaluations"] == 9
