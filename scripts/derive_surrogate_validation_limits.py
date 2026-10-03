"""Exact examples delimiting what finite energy/gradient data can certify."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def check_finite_observations_do_not_determine_index():
    x, y = sp.symbols("x y", real=True)
    coordinates = (x, y)
    minimum = (x**2 + y**2) / 2
    saddle = minimum + (x**2 - 1) ** 2
    difference = saddle - minimum
    for location in (-1, 1):
        row = {x: location, y: 0}
        assert difference.subs(row) == 0
        assert all(sp.diff(difference, q).subs(row) == 0 for q in coordinates)
    origin = {x: 0, y: 0}
    assert all(sp.diff(saddle, q).subs(origin) == 0 for q in coordinates)
    assert sp.hessian(minimum, coordinates) == sp.diag(1, 1)
    assert sp.hessian(saddle, coordinates).subs(origin) == sp.diag(-3, 1)
    print("PASS: identical joint observations admit index-zero and index-one points")


def check_soft_stable_mode_controls_displacement():
    x, y = sp.symbols("x y", real=True)
    error = sp.symbols("error", positive=True)
    potential = -(x**2) + y**2 / 200
    surrogate = potential - error * y
    location = sp.solve([sp.diff(surrogate, q) for q in (x, y)], (x, y))
    assert location == {x: 0, y: 100 * error}
    hessian = sp.hessian(potential, (x, y))
    assert hessian == sp.diag(-2, sp.Rational(1, 100))
    assert sp.hessian(surrogate, (x, y)) == hessian
    force_error = sp.Matrix([sp.diff(potential - surrogate, q) for q in (x, y)])
    displacement = sp.Matrix([location[x], location[y]])
    assert force_error.norm() == error
    assert displacement.norm() == 100 * error
    assert sp.simplify(displacement.norm() / (error / 2)) == 200
    print("PASS: the smallest absolute curvature controls saddle displacement")


def check_symmetry_does_not_bound_stencil_error():
    x, h = sp.symbols("x h", real=True)
    curvature, quartic = sp.symbols("curvature quartic", positive=True)
    potential = -curvature * x**2 / 2 + quartic * x**4 / 4
    gradient = sp.diff(potential, x)
    stencil = sp.cancel((gradient.subs(x, h) - gradient.subs(x, -h)) / (2 * h))
    assert stencil == -curvature + quartic * h**2
    assert sp.diff(gradient, x).subs(x, 0) == -curvature
    assert stencil.subs({curvature: 1, quartic: 2, h: 1}) == 1
    print("PASS: a symmetric force stencil can give the wrong curvature sign")


def check_derivatives_carry_length_scale_information():
    x, z = sp.symbols("x z", real=True)
    variance, length = sp.symbols("variance length", positive=True)
    kernel = variance * sp.exp(-((x - z) ** 2) / (2 * length**2))
    energy_variance = kernel.subs(z, x)
    gradient_variance = sp.diff(kernel, x, z).subs(z, x)
    assert energy_variance == variance
    assert gradient_variance == variance / length**2
    assert sp.simplify(energy_variance / gradient_variance) == length**2
    assert sp.diff(gradient_variance, length) == -2 * variance / length**3
    print(
        "PASS: joint energy/gradient covariance identifies a scale without row spacing"
    )


def check_conditional_derivative_variance():
    a, b, c, u, v, prior = sp.symbols("a b c u v prior", real=True)
    observations = sp.Matrix([[a, b], [b, c]])
    cross = sp.Matrix([u, v])
    joint = prior - (cross.T * observations.inv() * cross)[0]
    energy_only = prior - u**2 / a
    residual = v - b * u / a
    schur = c - b**2 / a
    assert sp.cancel(energy_only - joint - residual**2 / schur) == 0
    # Marginally uncorrelated derivative data can carry conditional information.
    example = {a: 1, b: sp.Rational(1, 2), c: 1, u: sp.Rational(1, 2), v: 0}
    assert (energy_only - joint).subs(example) == sp.Rational(1, 12)
    print("PASS: derivative variance reduction uses the conditional cross-covariance")


def check_quadratic_joint_observation_rank():
    x, y, z = sp.symbols("x y z", real=True)
    basis = sp.Matrix([[1, x, y, z, x**2, x * y, x * z, y**2, y * z, z**2]])
    rows = []
    for point in ((0, 0, 0), (1, 0, 0), (0, 1, 0)):
        location = dict(zip((x, y, z), point))
        rows.append(basis.subs(location))
        rows.extend(basis.diff(q).subs(location) for q in (x, y, z))
    design = sp.Matrix.vstack(*rows)
    assert design.shape == (12, 10)
    assert design.rank() == 9
    assert design * sp.eye(10)[:, 9] == sp.zeros(12, 1)
    print("PASS: three joint observations need not determine a 3D quadratic")


def check_small_dimer_force_residual_does_not_certify_orientation():
    h = sp.symbols("h", positive=True)
    hessian = sp.Matrix(
        [[sp.Rational(-1, 5), sp.Rational(2, 5)], [sp.Rational(2, 5), 2]]
    )
    axis = sp.Matrix([1, 0])
    curvature = (axis.T * hessian * axis)[0]
    residual = h * (hessian * axis - curvature * axis)
    assert curvature == -sp.Rational(1, 5)
    assert residual.norm() == 2 * h / 5
    assert residual.norm().subs(h, sp.Rational(1, 100)) < sp.Rational(1, 20)
    lowest = (9 - sp.sqrt(137)) / 10
    assert lowest in hessian.eigenvals()
    assert sp.simplify(curvature - lowest) > 0
    assert sp.limit(residual.norm(), h, 0) == 0
    print("PASS: shrinking dimer separation hides a fixed orientation error")


def check_unresolved_modes_do_not_determine_index():
    tolerance = sp.Rational(1, 100)
    for soft in (-sp.Rational(1, 10000), 0, sp.Rational(1, 10000)):
        hessian = sp.diag(-1, soft, 2)
        eigenvalues = list(hessian.eigenvals())
        assert sum(1 for value in eigenvalues if value < -tolerance) == 1
        assert sum(1 for value in eigenvalues if abs(value) <= tolerance) == 1
        assert sum(1 for value in eigenvalues if value < 0) == (2 if soft < 0 else 1)
    print("PASS: one resolved negative mode does not determine the full index")


def check_full_basis_is_needed_to_preserve_index():
    hessian = sp.diag(-2, -1, 3)
    start = sp.Matrix([1, 0, 0])
    krylov = sp.Matrix.hstack(start, hessian * start, hessian**2 * start)
    assert krylov.rank() == 1
    assert hessian * start + 2 * start == sp.zeros(3, 1)
    assert list(hessian.eigenvals()) == [-2, -1, 3]
    # An exact eigenvector residual leaves the second negative mode unseen.
    full = sp.Matrix(
        [
            [sp.Rational(3, 5), -sp.Rational(4, 5), 0],
            [sp.Rational(4, 5), sp.Rational(3, 5), 0],
            [0, 0, 1],
        ]
    )
    assert full.T * full == sp.eye(3)
    reduced = full.T * hessian * full
    assert reduced.charpoly().as_expr() == hessian.charpoly().as_expr()
    assert reduced.eigenvals() == hessian.eigenvals()
    print("PASS: invariant-subspace termination does not certify the full index")


def check_matrix_resolution_bounds_every_direction():
    matrix = sp.Matrix(3, 3, sp.symbols("a:9", real=True))
    vector = sp.Matrix(sp.symbols("v:3", real=True))
    gap = sum(value**2 for value in matrix) * vector.dot(vector)
    gap -= (matrix * vector).dot(matrix * vector)
    squares = [
        (matrix[i, j] * vector[k] - matrix[i, k] * vector[j]) ** 2
        for i in range(3)
        for j in range(3)
        for k in range(j + 1, 3)
    ]
    assert sp.expand(gap - sum(squares)) == 0
    assert all(square.is_nonnegative for square in squares)
    print("PASS: the matrix Frobenius norm bounds every directional residual")


if __name__ == "__main__":
    check_finite_observations_do_not_determine_index()
    check_soft_stable_mode_controls_displacement()
    check_symmetry_does_not_bound_stencil_error()
    check_derivatives_carry_length_scale_information()
    check_conditional_derivative_variance()
    check_quadratic_joint_observation_rank()
    check_small_dimer_force_residual_does_not_certify_orientation()
    check_unresolved_modes_do_not_determine_index()
    check_full_basis_is_needed_to_preserve_index()
    check_matrix_resolution_bounds_every_direction()
