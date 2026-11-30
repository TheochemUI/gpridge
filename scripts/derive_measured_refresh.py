#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["sympy==1.14.0", "numpy>=2", "pysr>=1.5"]
# ///
"""Check measured-block identities and optionally discover Bofill's drift law.

The optional symbolic regression uses synthetic dimensionless update data;
it supplies no parameters to the optimizer or benchmark cases.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sympy as sp


def derive() -> None:
    prior = sp.diag(-10, sp.Rational(1, 20), sp.Rational(1, 10))
    exact = sp.Matrix(
        [[-11, 0, 1], [0, sp.Rational(1, 20), 0], [1, 0, sp.Rational(1, 10)]]
    )
    basis = sp.eye(3)[:, :2]
    action = exact * basis
    residual = action[:, 0] - prior * basis[:, 0]
    step = basis[:, 0]
    ss, rr, rs = step.dot(step), residual.dot(residual), residual.dot(step)
    phi = rs**2 / (rr * ss)
    psb = (residual * step.T + step * residual.T) / ss - rs * step * step.T / ss**2
    sequential = prior + (1 - phi) * psb + phi * residual * residual.T / rs
    assert sequential * basis == action
    assert sequential[2, 2] == -sp.Rational(2, 5)
    block_indices = [0, 2]
    assert exact.extract(block_indices, block_indices).det() == -sp.Rational(21, 10)
    assert sequential.extract(block_indices, block_indices).det() == sp.Rational(17, 5)
    assert sequential.extract(block_indices, block_indices).trace() < 0
    print(
        "Exact quadratic: measured columns agree; sequential refresh has two negative modes."
    )

    symbols = sp.symbols("b0:10")
    b = sp.zeros(4)
    for value, (i, j) in zip(symbols, [(i, j) for i in range(4) for j in range(i, 4)]):
        b[i, j] = b[j, i] = value
    q = sp.eye(4)[:, :2]
    y = sp.Matrix(4, 2, sp.symbols("y0:8"))
    r = y - b * q
    measured = q.T * r
    completed = b + r * q.T + q * r.T - q * ((measured + measured.T) / 2) * q.T
    p = sp.eye(4) - q * q.T
    ysym = y - q * (q.T * y - y.T * q) / 2
    assert sp.simplify(completed - completed.T) == sp.zeros(4)
    assert sp.simplify(completed * q - ysym) == sp.zeros(4, 2)
    assert sp.simplify(p * (completed - b) * p) == sp.zeros(4)
    print(
        "Block identities: symmetry, simultaneous actions and unchanged complement hold."
    )

    a, c = sp.symbols("a c", nonzero=True, real=True)
    complement_drift = a * c**2 / (a**2 + c**2)
    t = sp.symbols("t", real=True)
    assert sp.simplify(complement_drift.subs(c, a * t) / a - t**2 / (1 + t**2)) == 0
    hidden = t**2 * (t - 1) ** 2
    assert all(
        hidden.diff(t, order).subs(t, endpoint) == 0
        for order in (0, 1)
        for endpoint in (0, 1)
    )
    assert hidden.diff(t, 2).subs(t, 1) == 2
    print(
        "Drift law verified; endpoint energy/gradient cannot identify endpoint curvature."
    )


def discover(output: Path) -> None:
    import importlib.metadata
    import numpy as np
    from pysr import PySRRegressor

    print("PySR", importlib.metadata.version("pysr"))
    rng = np.random.default_rng(42)
    x = np.exp(rng.uniform(np.log(1e-2), np.log(16), size=192))[:, None]
    # The complement drift is normalized by its longitudinal residual a.
    residual_sq = 1 + x[:, 0] ** 2
    phi = 1 / residual_sq
    y = phi * x[:, 0] ** 2
    model = PySRRegressor(
        niterations=80,
        populations=4,
        population_size=32,
        ncycles_per_iteration=200,
        binary_operators=["+", "*", "/"],
        unary_operators=["square"],
        maxsize=12,
        precision=64,
        parallelism="serial",
        deterministic=True,
        random_state=42,
        dimensionless_constants_only=True,
        complexity_of_constants=2,
        progress=False,
        verbosity=0,
        timeout_in_seconds=180,
        model_selection="accuracy",
        output_directory=str(output),
        run_id="normalized_complement_drift",
    )
    model.fit(x, y, variable_names=["t"], X_units=["1"], y_units="1")
    held = np.geomspace(0.007, 20, 127)[:, None]
    error = np.max(
        np.abs(model.predict(held) - held[:, 0] ** 2 / (1 + held[:, 0] ** 2))
    )
    expression = model.sympy()
    candidate = sp.nsimplify(expression, tolerance=1e-10, rational=True)
    variable = next(iter(candidate.free_symbols), sp.Symbol("t"))
    verified = sp.simplify(candidate - variable**2 / (1 + variable**2)) == 0
    print("Native selected expression:", expression)
    print("Independent held-out maximum absolute error:", error)
    print("Rational candidate:", candidate)
    print("Exact derived identity recovered:", verified)
    print(model.equations_.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("pysr-output"))
    args = parser.parse_args()
    derive()
    if args.discover:
        discover(args.output)
