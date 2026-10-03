"""Verify structured chart contractions against explicit differential blocks.

The joint weight is L R^T. Each geometry has an energy row and Cartesian
rows. The Jacobian projects those Cartesian rows into chart coordinates.
The symbolic matrix audit uses independent Jacobians and rectangular factors;
the scalar audit differentiates the contracted covariance in log length.
"""

import sympy as sp


def symbolic_matrix(name, rows, columns):
    return sp.Matrix(rows, columns, sp.symbols(f"{name}:" + str(rows * columns)))


def frobenius(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def verify_contraction():
    dimensions, rank, columns = 2, 2, 2
    left = symbolic_matrix("l", dimensions + 1, columns)
    right = symbolic_matrix("r", dimensions + 1, columns)
    jl = symbolic_matrix("j", rank, dimensions)
    jr = symbolic_matrix("h", rank, dimensions)
    delta = symbolic_matrix("d", rank, 1)
    kernel, a, s = sp.symbols("k a s", real=True)
    vl, vr, metric = jl.T * delta, jr.T * delta, jl.T * jr
    projected_left = jl * left[1:, :]
    projected_right = jr * right[1:, :]
    pl, pr = delta.T * projected_left, delta.T * projected_right
    ee = frobenius(left[0, :], right[0, :])
    eg = frobenius(left[0, :], pr)
    ge = frobenius(pl, right[0, :])
    gg = frobenius(projected_left, projected_right)
    outer = frobenius(pl, pr)
    weight = left * right.T
    for energy_scale, mixed_scale, outer_scale in ((1, 1, 1), (s, s - 2, s - 4)):
        block = sp.zeros(dimensions + 1)
        block[0, 0] = kernel * energy_scale
        block[0, 1:] = kernel * a * mixed_scale * vr.T
        block[1:, 0] = -kernel * a * mixed_scale * vl
        block[1:, 1:] = kernel * (
            a * mixed_scale * metric - a**2 * outer_scale * vl * vr.T
        )
        structured = kernel * (
            energy_scale * ee
            + a * mixed_scale * (eg - ge + gg)
            - a**2 * outer_scale * outer
        )
        assert sp.expand(frobenius(weight, block) - structured) == 0
    print("PASS: rectangular factor contraction equals explicit channel blocks")


def verify_log_derivative():
    a, r2, magnitude = sp.symbols("a r2 m", positive=True)
    ee, eg, ge, gg, outer = sp.symbols("ee eg ge gg outer", real=True)
    kernel = magnitude * sp.exp(-a * r2 / 2)
    value = kernel * (ee + a * (eg - ge + gg) - a**2 * outer)
    length = kernel * (
        a * r2 * ee
        + a * (a * r2 - 2) * (eg - ge + gg)
        - a**2 * (a * r2 - 4) * outer
    )
    assert sp.simplify(-2 * a * sp.diff(value, a) - length) == 0
    assert sp.simplify(magnitude * sp.diff(value, magnitude) - value) == 0
    print("PASS: both log-parameter derivatives preserve every chart term")


def main():
    verify_contraction()
    verify_log_derivative()


if __name__ == "__main__":
    main()
