"""Exact identities for dimer rotation, covariance and complement acquisition.

Source: gpr/dimer/Dimer.cpp, Dimer::rotateWithHessian.
Source: gpr/ml/gp/Variance.cpp, subtractStableBasisProjectedCrossCovariance.
Source: gpr/AtomicDimer.cpp, AtomicDimer::resolveAdditionalNegativeMode.
The checks certify algebra over exact inputs, not compiled floating point
execution, eigensolver accuracy, or global saddle-search convergence.
"""

if not __debug__:
    raise RuntimeError("symbolic verification requires assertions; omit -O")

import sympy as sp


def symbolic_matrix(name, rows, columns):
    return sp.Matrix(rows, columns, sp.symbols(f"{name}:{rows * columns}"))


def verify_plane():
    a, b, c, theta = sp.symbols("a b c theta", real=True)
    value = a * sp.cos(theta) ** 2 + 2 * b * sp.cos(theta) * sp.sin(theta)
    value += c * sp.sin(theta) ** 2
    derivative = (c - a) * sp.sin(2 * theta) + 2 * b * sp.cos(2 * theta)
    assert sp.trigsimp(sp.diff(value, theta) - derivative) == 0

    low, high, cosine, sine, x, y = sp.symbols("low high co si x y", real=True)
    aa = low * cosine**2 + high * sine**2
    bb = (low - high) * cosine * sine
    cc = low * sine**2 + high * cosine**2
    form = aa * x**2 + 2 * bb * x * y + cc * y**2
    diagonal = low * (cosine * x + sine * y) ** 2
    diagonal += high * (-sine * x + cosine * y) ** 2
    assert sp.expand(form - diagonal) == 0
    gap = form - low * (cosine**2 + sine**2) * (x**2 + y**2)
    assert sp.expand(gap - (high - low) * (-sine * x + cosine * y) ** 2) == 0

    seed = sp.Matrix([sp.Rational(3, 5), sp.Rational(4, 5), 0])
    hessian = symbolic_matrix("h", 3, 3)
    hessian = (hessian + hessian.T) / 2
    action = hessian * seed
    curvature = (seed.T * action)[0]
    tangent = action - curvature * seed
    assert sp.expand((seed.T * tangent)[0]) == 0
    print("PASS plane: spherical derivative, orthogonal residual, lower Ritz bound")


def verify_endpoint():
    x, y, h, beta = sp.symbols("x y h beta", real=True)
    energy = -(x**2) + y**2 + beta * x**3
    gradient = sp.Matrix([sp.diff(energy, x), sp.diff(energy, y)])
    hessian = sp.hessian(energy, (x, y)).subs({x: 0, y: 0})
    linear_endpoint = hessian * sp.Matrix([h, 0])
    measured_endpoint = gradient.subs({x: h, y: 0})
    assert measured_endpoint - linear_endpoint == sp.Matrix([3 * beta * h**2, 0])
    assert sp.diff(energy.subs(y, 0), x, 2).subs(x, 0) == -2
    print("PASS endpoint: a cubic potential requires finite endpoint recomputation")


def verify_centered_projection():
    channels, queries = 2, 2
    count = channels * queries
    cross = symbolic_matrix("k", 3, count)
    project = symbolic_matrix("p", 2, 3)
    lift = project.T
    transform, restore = sp.eye(count), sp.eye(count)
    for first in range(0, count, queries):
        for column in range(first + 1, first + queries):
            transform[first, column] = -1
            restore[first, column] = 1
    assert transform * restore == sp.eye(count)
    contrasts = cross * transform
    projected = project * contrasts
    residual = contrasts - lift * projected
    z = projected * restore
    r = residual * restore
    assert sp.simplify(z - project * cross) == sp.zeros(2, count)
    assert sp.simplify(r - (cross - lift * project * cross)) == sp.zeros(3, count)

    prior = symbolic_matrix("c", count, count)
    inverse = sp.diag(*sp.symbols("d0:2", real=True))
    complement = sp.symbols("wc", real=True)
    direct_z = project * cross
    direct_r = cross - lift * direct_z
    direct = (
        prior - direct_z.T * inverse * direct_z - complement * direct_r.T * direct_r
    )
    centered = prior - z.T * inverse * z - complement * r.T * r
    assert sp.simplify(centered - direct) == sp.zeros(count, count)

    weights = sp.Matrix([0, 0, 1, -1])
    assert sp.simplify(z * weights + projected[:, 3]) == sp.zeros(2, 1)
    assert sp.simplify(r * weights + residual[:, 3]) == sp.zeros(3, 1)
    contracted = (weights.T * prior * weights)[0]
    contracted -= ((z * weights).T * inverse * (z * weights))[0]
    contracted -= complement * ((r * weights).T * (r * weights))[0]
    assert sp.expand((weights.T * centered * weights)[0] - contracted) == 0
    print(
        "PASS covariance: centered projection, complement, and joint functional agree"
    )


def verify_projection_error():
    basis = symbolic_matrix("p", 3, 2)
    z, e = symbolic_matrix("z", 2, 1), symbolic_matrix("e", 2, 1)
    r, f = symbolic_matrix("r", 3, 1), symbolic_matrix("f", 3, 1)
    inverse = sp.diag(*sp.symbols("d0:2", real=True))
    complement = sp.symbols("wc", real=True)
    pe = basis * e
    exact = (z.T * inverse * z)[0] + complement * (r.T * r)[0]
    computed = ((z + e).T * inverse * (z + e))[0]
    computed += complement * ((r - pe + f).T * (r - pe + f))[0]
    retained_error = 2 * (z.T * inverse * e)[0] + (e.T * inverse * e)[0]
    residual_error = -2 * (r.T * pe)[0] + (pe.T * pe)[0]
    residual_error += 2 * ((r - pe).T * f)[0] + (f.T * f)[0]
    assert (
        sp.expand(computed - exact - retained_error - complement * residual_error) == 0
    )
    # Zero residual makes the range-complement cross term vanish, while
    # the retained error still contains a term linear in the projection error.
    scale = sp.symbols("t", real=True)
    directional = retained_error.subs({e[i]: scale * e[i] for i in range(2)})
    assert sp.diff(directional, scale).subs(scale, 0) == 2 * (z.T * inverse * e)[0]
    print("PASS covariance error: retained and complement contributions are explicit")



def verify_unmeasured_curvature():
    hessian = symbolic_matrix("h", 3, 3)
    hessian = (hessian + hessian.T) / 2
    # A rotated rational basis checks the identity without coordinate axes.
    direction = sp.Matrix([sp.Rational(3, 5), sp.Rational(4, 5), 0])
    basis = sp.Matrix([[sp.Rational(-4, 5), 0], [sp.Rational(3, 5), 0], [0, 1]])
    assert basis.T * basis == sp.eye(2)
    assert basis.T * direction == sp.zeros(2, 1)
    assert direction.dot(direction) == 1
    shift = sp.symbols("shift", real=True)
    perturbed = hessian + shift * direction * direction.T
    assert sp.expand(perturbed * basis - hessian * basis) == sp.zeros(3, 2)
    assert perturbed == perturbed.T
    assert sp.expand(direction.dot((perturbed - hessian) * direction) - shift) == 0
    target = sp.symbols("target", real=True)
    selected = perturbed.subs(shift, target - direction.dot(hessian * direction))
    assert sp.expand(selected * basis - hessian * basis) == sp.zeros(3, 2)
    assert sp.expand(direction.dot(selected * direction) - target) == 0
    print("PASS complement: measured actions permit either curvature sign")


def verify_complement_acquisition():
    basis = sp.eye(3)[:, :2]
    skew = sp.Rational(1, 100)
    hint = -sp.Rational(1, 1000)
    prior = sp.diag(-4, 1, hint)
    error = sp.Matrix([[0, skew], [-skew, 0], [0, 0]])
    actions = prior * basis + error
    residual = actions - prior * basis
    projected = basis.T * residual
    completed = prior + residual * basis.T + basis * residual.T
    completed -= basis * ((projected + projected.T) / 2) * basis.T
    completed = (completed + completed.T) / 2
    assert completed == prior
    projected = basis.T * actions
    symmetric = (projected + projected.T) / 2
    resolution = ((projected - projected.T) / 2).norm()
    assert symmetric == sp.diag(-4, 1)
    assert resolution == sp.sqrt(2) / 100
    second_ritz_residual = (actions[:, 1] - basis[:, 1]).norm()
    assert second_ritz_residual == skew
    assert second_ritz_residual < resolution
    # This is the source-defined acquisition floor, not an eigensolver bound.
    roundoff = sp.Rational(1, 2**52) * 3 * completed.norm()
    assert 0 < roundoff < -hint < resolution
    for flat in [0, -hint / 2]:
        assert not (hint < -sp.Max(resolution, roundoff, flat))
        assert hint < -sp.Max(roundoff, flat)
    assert not (hint < -sp.Max(roundoff, -hint))
    assert not (-roundoff < -sp.Max(roundoff, 0))
    # Both Hessians produce the same measured columns and the same skew error.
    # Only a measurement outside the span distinguishes their transverse signs.
    positive_truth = sp.diag(-4, 1, -hint)
    negative_truth = sp.diag(-4, 1, hint)
    assert positive_truth * basis + error == actions
    assert negative_truth * basis + error == actions
    assert positive_truth[2, 2] > 0 and negative_truth[2, 2] < 0
    print("PASS acquisition: weak model hint requests a probe, not a sign verdict")


def main():
    verify_plane()
    verify_endpoint()
    verify_centered_projection()
    verify_projection_error()
    verify_unmeasured_curvature()
    verify_complement_acquisition()


if __name__ == "__main__":
    main()
