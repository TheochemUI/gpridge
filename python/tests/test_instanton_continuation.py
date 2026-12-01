# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Check bead and spectral instantons on a quartic barrier."""

import numpy as np
import pytest

from gpridge.instanton.bead.continuation import (
    Solver,
    prepare_saddle,
    run_temperature_curve,
)
from gpridge.instanton.bead.ring import GRAD_TOL, KB
from gpridge.instanton.gate import Gate
from gpridge.instanton.outer import outer_newton, retrain_loop
from gpridge.instanton.spectral.cc_galerkin import newton_cc, potential_integral
from gpridge.instanton.spectral.spectral import CallCounter, kinetic_integrals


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


def test_quartic_spectral_instanton_recovers_the_one_mode_stationary_action():
    # For x = A cos(ωτ), the first cosine projection of V'(x) is
    # 3 A³/4 − A. Balancing the kinetic term gives A² = 4(1 − ω²)/3.
    omega = 0.8
    beta = 2.0 * np.pi / omega
    amplitude = np.sqrt(4.0 * (1.0 - omega**2) / 3.0)
    masses = np.ones(1)
    potential = QuarticBarrier()

    def evaluate(positions, derivative_order):
        return potential.eval(positions, hessian=derivative_order == 2)

    evaluations = CallCounter()
    seed = np.array([[0.03], [1.1 * amplitude]])
    coefficients, history = newton_cc(
        seed, beta, masses, evaluate, evaluations, tol=1e-12, max_iter=16, cap=0.2
    )
    np.testing.assert_allclose(coefficients[:, 0], [0.0, amplitude], atol=1e-12, rtol=0)
    assert history[-1]["residual"] < 1e-12

    kinetic, _ = kinetic_integrals(coefficients, beta, masses)
    action = kinetic + potential_integral(
        coefficients, beta, evaluate, evaluations, e_ts=0.25, M=4
    )
    expected = beta * (
        (omega**2 - 1.0) * amplitude**2 / 4.0 + 3.0 * amplitude**4 / 32.0
    )
    assert action == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("solver", [outer_newton, retrain_loop])
def test_gp_backed_quartic_reports_all_true_gradient_evaluations(solver):
    omega = 0.8
    beta = 2.0 * np.pi / omega
    amplitude = np.sqrt(4.0 * (1.0 - omega**2) / 3.0)
    mass = np.ones(1)
    calls = []

    def raw(positions, derivative_order):
        calls.append((derivative_order, len(positions)))
        return QuarticBarrier.eval(positions)

    hessian = np.array([[-1.0]])
    gate = Gate(raw, [0.0], 0.25, [0.0], hessian, mass)
    seed = np.array([[0.0], [1.03 * amplitude]])
    extra = {"h_ref": hessian} if solver is retrain_loop else {}
    coefficients, records, residual = solver(
        seed, beta, mass, gate, raw, tol=1e-7, quad_m=4, **extra
    )
    centre, first_mode = coefficients[:, 0]
    assert first_mode == pytest.approx(amplitude, abs=1e-6)
    exact_residual = beta * max(
        abs(centre * (centre**2 + 1.5 * first_mode**2 - 1.0)),
        abs(
            first_mode * (3.0 * centre**2 - 1.0 + omega**2) / 2.0
            + 3.0 * first_mode**3 / 8.0
        ),
    )
    assert residual == pytest.approx(exact_residual, abs=1e-13)
    assert residual < 3e-6
    assert {order for order, _ in calls} == {1}
    assert gate.as_dict()["gradient_evaluations"] == sum(size for _, size in calls)
    if solver is retrain_loop:
        initial_seed_evaluations = 5 + 4  # five orbit beads and two shifts at each end
        assert sum(row["calls"]["gradient_evaluations"] for row in records) == (
            gate.as_dict()["gradient_evaluations"] - initial_seed_evaluations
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
