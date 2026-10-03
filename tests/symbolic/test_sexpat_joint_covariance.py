"""Verify the sparse pair contraction for joint energy/gradient covariance."""

import sympy as sp


def test_joint_pair_contraction():
    x, y = sp.symbols("x y", real=True)
    lengths = sp.symbols("l0:2", positive=True)
    magnitude = sp.symbols("magnitude", positive=True)
    left = [sp.Function(f"q{i}")(x) for i in range(2)]
    right = [sp.Function(f"q{i}")(y) for i in range(2)]
    delta = [a - b for a, b in zip(left, right)]
    metric = sum(r**2 / ell**2 for r, ell in zip(delta, lengths))
    kernel = magnitude * sp.exp(-metric)
    p_left = sum(r * sp.diff(a, x) / ell**2 for r, a, ell in zip(delta, left, lengths))
    p_right = sum(
        r * sp.diff(b, y) / ell**2 for r, b, ell in zip(delta, right, lengths)
    )
    jacobian_cross = sum(
        sp.diff(a, x) * sp.diff(b, y) / ell**2
        for a, b, ell in zip(left, right, lengths)
    )
    assert sp.simplify(sp.diff(kernel, x) + 2 * kernel * p_left) == 0
    assert sp.simplify(sp.diff(kernel, y) - 2 * kernel * p_right) == 0
    assert (
        sp.simplify(
            sp.diff(kernel, x, y) - kernel * (2 * jacobian_cross - 4 * p_left * p_right)
        )
        == 0
    )


def test_infinite_length_omits_a_pair_type():
    r, t = sp.symbols("r t", real=True)
    ell, other = sp.symbols("ell other", positive=True)
    kernel = sp.exp(-(r**2) / ell**2 - t**2 / other**2)
    reduced = sp.exp(-(t**2) / other**2)
    assert sp.limit(kernel, ell, sp.oo) == reduced
    assert sp.limit(sp.diff(kernel, r), ell, sp.oo) == 0
    assert sp.limit(sp.diff(kernel, r, t), ell, sp.oo) == 0


if __name__ == "__main__":
    test_joint_pair_contraction()
    test_infinite_length_omits_a_pair_type()
    print("Verified energy/gradient signs and mixed sparse pair contraction")
