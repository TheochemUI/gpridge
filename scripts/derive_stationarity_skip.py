#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.13"]
# ///
"""Symbolic checks for the stationarity-shift and BB2 scaling formulas."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

from sympy import Matrix, diag, simplify, symbols


def main() -> None:
    g1, g2, d1, d2 = symbols("g1 g2 d1 d2", positive=True)
    s1, s2, y1, y2 = symbols("s1 s2 y1 y2", real=True)

    grad = Matrix([g1, g2])
    diagonal_hessian = diag(d1, d2)
    shift = -diagonal_hessian.inv() * grad
    shift_sq = simplify((shift.T * shift)[0])

    secant_step = Matrix([s1, s2])
    secant_grad = Matrix([y1, y2])
    sy = simplify((secant_step.T * secant_grad)[0])
    yy = simplify((secant_grad.T * secant_grad)[0])
    bb2_inverse_scale = simplify(sy / yy)
    bb2_shift_sq = simplify((bb2_inverse_scale * grad).T * (bb2_inverse_scale * grad))[
        0
    ]

    expected_diagonal = simplify(g1**2 / d1**2 + g2**2 / d2**2)
    expected_bb2 = simplify((sy / yy) ** 2 * (g1**2 + g2**2))

    assert simplify(shift_sq - expected_diagonal) == 0
    assert simplify(bb2_shift_sq - expected_bb2) == 0

    print("Diagonal stationarity shift squared:")
    print(shift_sq)
    print("BB2 scalar inverse-Hessian shift squared:")
    print(bb2_shift_sq)
    print("BB2 DOI: 10.1093/imanum/8.1.141")


if __name__ == "__main__":
    main()
