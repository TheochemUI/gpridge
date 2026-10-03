# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13,<2"]
# ///
"""Symbolic check for the BB scalar stationarity predictor.

Barzilai-Borwein BB1 uses alpha = (s.T s) / (s.T y), where
s = theta_k - theta_{k-1} and y = grad_k - grad_{k-1}
(doi:10.1093/imanum/8.1.141). For a one-dimensional quadratic, and for a
multidimensional isotropic quadratic, this equals the exact inverse Hessian
scale. The stationarity predictor alpha * ||g_new|| is therefore the Newton
shift norm in those local models.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    h, theta0, theta1, theta_star = sp.symbols(
        "h theta0 theta1 theta_star", positive=True
    )
    g0 = h * (theta0 - theta_star)
    g1 = h * (theta1 - theta_star)
    s = theta1 - theta0
    y = g1 - g0
    alpha_bb = sp.simplify(s**2 / (s * y))
    assert sp.simplify(alpha_bb - 1 / h) == 0

    g_new = h * sp.symbols("delta", real=True)
    predicted_shift = sp.simplify(alpha_bb * g_new)
    exact_newton_shift = sp.simplify(g_new / h)
    assert sp.simplify(predicted_shift - exact_newton_shift) == 0

    lam = sp.symbols("lam", positive=True)
    s1, s2 = sp.symbols("s1 s2", real=True)
    s_vec = sp.Matrix([s1, s2])
    y_vec = lam * s_vec
    alpha_iso = sp.simplify((s_vec.dot(s_vec)) / (s_vec.dot(y_vec)))
    assert sp.simplify(alpha_iso - 1 / lam) == 0

    print("BB stationarity derivation passed")


if __name__ == "__main__":
    main()
