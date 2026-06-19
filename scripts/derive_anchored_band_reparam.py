# /// script
# dependencies = ["sympy>=1.13"]
# ///
"""Derive anchored piecewise arc-length reparameterization invariants."""

import sympy as sp


def main() -> None:
    left_length, right_length = sp.symbols(
        "left_length right_length", positive=True
    )
    left_segments, right_segments = sp.symbols(
        "left_segments right_segments", positive=True, integer=True
    )
    j, k = sp.symbols("j k", integer=True, nonnegative=True)
    scale = sp.symbols("scale", positive=True)
    shift = sp.symbols("shift", real=True)
    theta = sp.symbols("theta", real=True)
    x0, x1 = sp.symbols("x0 x1", real=True)

    left_j = j * left_length / left_segments
    left_next = (j + 1) * left_length / left_segments
    assert sp.simplify((left_next - left_j) - left_length / left_segments) == 0
    assert sp.simplify(left_j.subs(j, 0)) == 0
    assert sp.simplify(left_j.subs(j, left_segments) - left_length) == 0

    right_k = k * right_length / right_segments
    right_next = (k + 1) * right_length / right_segments
    assert (
        sp.simplify((right_next - right_k) - right_length / right_segments)
        == 0
    )
    assert sp.simplify(right_k.subs(k, 0)) == 0
    assert sp.simplify(right_k.subs(k, right_segments) - right_length) == 0

    interp = (1 - theta) * x0 + theta * x1
    affine_after = scale * interp + shift
    affine_before = (1 - theta) * (scale * x0 + shift) + theta * (
        scale * x1 + shift
    )
    assert sp.simplify(affine_after - affine_before) == 0

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
