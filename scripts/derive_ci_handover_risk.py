# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.12"]
# ///
"""Derive the posterior-majority OCI handover gate.

For a candidate climbing image i, define p_j = P(E_j >= E_i) for every
challenger image j. The union bound gives

    P(any challenger beats i) <= sum_j p_j = R_i.

The Bayes action for a binary "handover/abstain" decision changes at posterior
probability 1/2, so R_i < 1/2 is a scale-free sufficient certificate that image
i has posterior majority support as the band maximum.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    risk = sp.symbols("R_i", nonnegative=True, real=True)
    p_top_lower_bound = 1 - risk
    bayes_boundary = sp.Rational(1, 2)

    margin = sp.simplify(p_top_lower_bound - bayes_boundary)
    assert margin == bayes_boundary - risk

    mu_i, mu_j = sp.symbols("mu_i mu_j", real=True)
    var_i, var_j = sp.symbols("var_i var_j", positive=True, real=True)
    z = (mu_i - mu_j) / sp.sqrt(var_i + var_j)
    challenger_probability = sp.Rational(1, 2) * sp.erfc(z / sp.sqrt(2))

    shifted = challenger_probability.subs({mu_i: mu_i + 7, mu_j: mu_j + 7})
    assert sp.simplify(shifted - challenger_probability) == 0

    scaled = challenger_probability.subs(
        {mu_i: 3 * mu_i, mu_j: 3 * mu_j, var_i: 9 * var_i, var_j: 9 * var_j}
    )
    assert sp.simplify(scaled - challenger_probability) == 0

    print("posterior-majority handover gate: sum_j P(E_j >= E_i) < 1/2")
    print("challenger probability:", challenger_probability)


if __name__ == "__main__":
    main()
