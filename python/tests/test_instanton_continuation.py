# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Continue a quartic-barrier instanton across its analytic crossover."""

import numpy as np
import pytest

from gpr_optim.instanton.bead.continuation import (
    Solver,
    prepare_saddle,
    run_temperature_curve,
)
from gpr_optim.instanton.bead.ring import GRAD_TOL, KB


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

    @staticmethod
    def snapshot():
        return {}


def test_quartic_temperature_curve_certifies_both_branches():
    potential = QuarticBarrier()
    mass = np.ones(1)
    saddle = prepare_saddle(potential, np.array([0.05]), mass, expect_rank=0)
    assert saddle["gradient"] < GRAD_TOL
    assert saddle["omega"] == pytest.approx(1.0)

    crossover = 1.0 / (2.0 * np.pi * KB)
    temperatures = crossover * np.array([1.15, 0.94, 0.90])
    solver = Solver(potential, mass, saddle, expect_rank=0)
    curve = run_temperature_curve(
        solver, saddle["omega"], saddle["mode_cart"], temperatures, max_n=160
    )
    assert curve["Tc"] == pytest.approx(crossover)
    by_temperature = {point["T"]: point for point in curve["points"]}
    classical, warm, cold = (by_temperature[t] for t in temperatures)
    assert [point["branch"] for point in (warm, cold, classical)] == [
        "instanton",
        "instanton",
        "saddle",
    ]
    assert 0.0 < warm["radius"] < cold["radius"]
    for point in (warm, cold):
        certificate = point["certificate"]
        assert certificate["native_rate_computed"]
        assert certificate["negative_modes_excluding_phase"] == 1
        assert point["gradient"] < GRAD_TOL

    theta = 1.0 / (2.0 * KB * temperatures[0])
    assert classical["certificate"]["native_rate_computed"]
    assert classical["kappa"] == pytest.approx(theta / np.sin(theta))
