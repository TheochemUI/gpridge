#!/usr/bin/env python3
"""Check supplied-factor identities and explicit binary64 witnesses."""

from collections import Counter
from pathlib import Path
import subprocess

import sympy as sp


EXPECTED = Counter(
    noncommuting=1,
    first_precision_solution=1,
    second_precision_solution=1,
    wrong_factor_changes_solution=1,
    physical_factor_scaling=1,
    positive_scaled_diagonal=1,
)


def verify() -> None:
    if not __debug__:
        raise RuntimeError("mathematical verification requires assertions")
    diagonal = sp.symbols("a b c", nonzero=True, real=True)
    off = sp.symbols("d e f", real=True)
    lower = sp.Matrix(
        [[diagonal[0], 0, 0], [off[0], diagonal[1], 0], [off[1], off[2], diagonal[2]]]
    )
    inverse_lower = lower.inv()
    covariance = lower * lower.T
    precision = inverse_lower.T * inverse_lower
    assert sp.simplify(covariance * precision) == sp.eye(3)
    rhs = sp.Matrix(sp.symbols("y0:3", real=True))
    assert sp.simplify(
        precision * rhs - lower.T.inv() * (lower.inv() * rhs)
    ) == sp.zeros(3, 1)
    cross = sp.Matrix(3, 2, sp.symbols("k0:6", real=True))
    whitened = inverse_lower * cross
    assert sp.simplify(cross.T * precision * cross - whitened.T * whitened) == sp.zeros(
        2
    )

    first = sp.Matrix([[2, 0, 0], [1, 2, 0], [-1, sp.Rational(1, 2), 4]])
    second = sp.Matrix([[1, 0, 0], [2, 4, 0], [sp.Rational(1, 2), -1, 2]])
    matrices = [first * first.T, second * second.T]
    assert matrices[0] * matrices[1] != matrices[1] * matrices[0]
    assert (matrices[0] * matrices[1] - matrices[1] * matrices[0])[0, 1] == 42
    expected = sp.Matrix([1, sp.Rational(-1, 2), 2])
    for factor, matrix in zip([first, second], matrices):
        actual_precision = factor.inv().T * factor.inv()
        assert actual_precision * (matrix * expected) == expected
        assert matrix * actual_precision == sp.eye(3)
        assert matrix.cholesky() == factor
    assert matrices[1].inv() * (matrices[0] * expected) != expected
    assert (matrices[0] * matrices[0].T).inv() != matrices[0].inv()

    script = Path(__file__).with_name("verify_cholmod_precision.sollya")
    result = subprocess.run(
        ["sollya", "--flush", str(script)], capture_output=True, text=True, check=False
    )
    if result.returncode != 0 or result.stderr:
        raise RuntimeError(
            f"Sollya failed: {result.returncode}\n{result.stderr}\n{result.stdout}"
        )
    seen = Counter()
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 3 or fields[0] != "CHECK" or fields[2] != "true":
            raise RuntimeError(f"Invalid precision witness: {line}")
        seen[fields[1]] += 1
    if seen != EXPECTED:
        raise RuntimeError(f"Precision witnesses differ: {seen}")
    print("Exact supplied-factor identities and six binary64 witnesses verified")


if __name__ == "__main__":
    verify()
