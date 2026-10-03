# /// script
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the closed posterior-variance certificate interval."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    variance, threshold = sp.symbols("variance threshold", nonnegative=True)
    scale, eps = sp.symbols("scale eps", positive=True)
    mu_g, mu_l = sp.symbols("mu_g mu_l", real=True)
    var_g, var_l = sp.symbols("var_g var_l", positive=True)

    pooled_var = sp.simplify(var_g * var_l / (var_g + var_l))
    pooled_mu = sp.simplify((mu_g * var_l + mu_l * var_g) / (var_g + var_l))

    assert sp.simplify(sp.limit(pooled_var, var_l, 0)) == 0
    assert sp.simplify(sp.limit(pooled_mu, var_l, 0) - mu_l) == 0

    normalized_deficit = variance / threshold
    scaled_deficit = (scale**2 * variance) / (scale**2 * threshold)
    assert sp.simplify(scaled_deficit - normalized_deficit) == 0

    assert sp.simplify(normalized_deficit.subs(variance, 0)) == 0
    assert sp.simplify(normalized_deficit.subs(variance, threshold) - 1) == 0
    assert (
        sp.simplify(
            normalized_deficit.subs(variance, threshold * (1 + eps)) - (1 + eps)
        )
        == 0
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
