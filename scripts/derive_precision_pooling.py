# /// script
# dependencies = ["sympy>=1.13"]
# ///
"""Derive precision pooling without a variance floor."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    mu_g, mu_l = sp.symbols("mu_g mu_l", real=True)
    var_g, var_l = sp.symbols("var_g var_l", positive=True)

    precision_g = 1 / var_g
    precision_l = 1 / var_l
    pooled_var = sp.simplify(1 / (precision_g + precision_l))
    pooled_mu = sp.simplify(pooled_var * (precision_g * mu_g + precision_l * mu_l))

    expected_var = sp.simplify(var_g * var_l / (var_g + var_l))
    expected_mu = sp.simplify((mu_g * var_l + mu_l * var_g) / (var_g + var_l))

    assert sp.simplify(pooled_var - expected_var) == 0
    assert sp.simplify(pooled_mu - expected_mu) == 0
    assert sp.simplify(sp.limit(expected_mu, var_l, 0) - mu_l) == 0
    assert sp.simplify(sp.limit(expected_var, var_l, 0)) == 0
    assert sp.simplify(sp.limit(expected_mu, var_g, 0) - mu_g) == 0
    assert sp.simplify(sp.limit(expected_var, var_g, 0)) == 0

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
