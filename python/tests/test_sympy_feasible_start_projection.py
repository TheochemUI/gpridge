"""Symbolic proof that the SCG warm-start repair is an exact projection.

The startup logic in ``performHyperparameterOptimization()`` repairs the
unconstrained hyperparameter guess by clamping

- ``log(magnSigma2)`` to a strict upper interior point, and
- each tail ``log(lengthscale)`` to a strict lower interior point.

This file proves that these clamp operations are not heuristics: they are the
exact KKT solution of the minimum-perturbation quadratic program

    min 1/2 ||w - z||^2

over the corresponding strict feasible box.
"""

import numpy as np
import sympy as sp


def test_upper_barrier_projection_satisfies_kkt_symbolically():
    """min(z, u) is the exact Euclidean projection onto x <= u."""
    u = sp.Symbol("u", real=True)
    delta = sp.Symbol("delta", positive=True)

    interior_x = u - delta
    interior_lambda = sp.Integer(0)
    assert sp.simplify(interior_x - interior_x + interior_lambda) == 0
    assert interior_lambda >= 0
    assert sp.simplify(interior_x - u) <= 0
    assert sp.simplify(interior_lambda * (interior_x - u)) == 0

    violating_z = u + delta
    boundary_x = u
    boundary_lambda = delta
    assert sp.simplify(boundary_x - violating_z + boundary_lambda) == 0
    assert boundary_lambda >= 0
    assert sp.simplify(boundary_x - u) == 0
    assert sp.simplify(boundary_lambda * (boundary_x - u)) == 0


def test_tail_floor_projection_satisfies_kkt_symbolically():
    """max(z, l) is the exact Euclidean projection onto y >= l."""
    lower_bound = sp.Symbol("l", real=True)
    delta = sp.Symbol("delta", positive=True)

    interior_y = lower_bound + delta
    interior_mu = sp.Integer(0)
    assert sp.simplify(interior_y - interior_y - interior_mu) == 0
    assert interior_mu >= 0
    assert sp.simplify(lower_bound - interior_y) <= 0
    assert sp.simplify(interior_mu * (lower_bound - interior_y)) == 0

    violating_z = lower_bound - delta
    boundary_y = lower_bound
    boundary_mu = delta
    assert sp.simplify(boundary_y - violating_z - boundary_mu) == 0
    assert boundary_mu >= 0
    assert sp.simplify(lower_bound - boundary_y) == 0
    assert sp.simplify(boundary_mu * (lower_bound - boundary_y)) == 0


def _repair_start(z0, z_tail, max_log_magnsigma2, tail_floor):
    return np.concatenate(
        [
            np.array([min(z0, max_log_magnsigma2)], dtype=float),
            np.maximum(z_tail, tail_floor),
        ]
    )


def _sample_feasible_box(rng, count, max_log_magnsigma2, tail_floor, tail_dim):
    first = rng.uniform(max_log_magnsigma2 - 6.0, max_log_magnsigma2, size=(count, 1))
    tail = rng.uniform(tail_floor, tail_floor + 6.0, size=(count, tail_dim))
    return np.hstack([first, tail])


def test_strict_box_projection_matches_warm_start_rule_numerically():
    """The implemented repair is the minimum-change point in the strict box."""
    rng = np.random.default_rng(11)
    max_log_magnsigma2 = np.log(2.0) - 1e-3
    range_x = 37.5
    tail_floor = np.log(max(1e-6, range_x * 1e-3) * 1.05)

    z = np.array([max_log_magnsigma2 + 0.7, tail_floor - 2.0, tail_floor + 0.3])
    projected = _repair_start(z[0], z[1:], max_log_magnsigma2, tail_floor)
    feasible = _sample_feasible_box(
        rng,
        count=5000,
        max_log_magnsigma2=max_log_magnsigma2,
        tail_floor=tail_floor,
        tail_dim=2,
    )

    projected_obj = 0.5 * np.sum((projected - z) ** 2)
    sampled_obj = 0.5 * np.sum((feasible - z) ** 2, axis=1)

    assert projected[0] <= max_log_magnsigma2 + 1e-12
    assert np.all(projected[1:] >= tail_floor)
    assert projected_obj <= sampled_obj.min() + 1e-12
