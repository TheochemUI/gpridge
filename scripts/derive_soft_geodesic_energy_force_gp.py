#!/usr/bin/env python3
"""Exact checks for a soft geodesic joint energy-force Gaussian process.

The molecular path is represented by a weighted reference graph. Its
mass-normalized graph Laplacian supplies a finite heat-kernel feature map.
Queries are extended to that map through smooth, normalized affinities in the
ordinary atomistic GP metric. The geodesic component is added to, rather than
substituted for, the atomistic scalar-energy kernel:

    k(x, y) = k_atom(x, y) + gamma * h(x).T * h(y),  gamma >= 0.

Energy and every Cartesian force component remain differential observations of
this one scalar process. Pair-distance query affinities are finite at linear
geometries, unlike ordinary bond-angle charts.

Run: pixi run -e symbolic derive-soft-geodesic-energy-force-gp
"""

from __future__ import annotations

import sympy as sp


def require(name: str, condition) -> None:
    if condition is True or condition is sp.true:
        print(f"{name}: ok")
        return
    simplified = sp.simplify(condition)
    if simplified is not sp.true:
        raise AssertionError(f"{name} FAILED ({simplified!r})")
    print(f"{name}: ok")


def require_zero(name: str, expression) -> None:
    require(name, sp.simplify(expression) == 0)


def require_zero_matrix(name: str, matrix: sp.MatrixBase) -> None:
    require(name, all(sp.simplify(value) == 0 for value in matrix))


def theorem_mass_normalized_path_laplacian_is_psd() -> None:
    """A weighted path discretization gives a PSD Laplace-Beltrami operator."""
    print("== Mass-normalized path Laplacian ==")
    c0, c1 = sp.symbols("c0 c1", positive=True)
    m0, m1, m2 = sp.symbols("m0 m1 m2", positive=True)
    z0, z1, z2 = sp.symbols("z0 z1 z2", real=True)

    incidence = sp.Matrix([[-1, 1, 0], [0, -1, 1]])
    conductance = sp.diag(c0, c1)
    mass_inverse_half = sp.diag(
        1 / sp.sqrt(m0), 1 / sp.sqrt(m1), 1 / sp.sqrt(m2)
    )
    laplacian = sp.simplify(
        mass_inverse_half
        * incidence.T
        * conductance
        * incidence
        * mass_inverse_half
    )
    z = sp.Matrix([z0, z1, z2])
    quadratic = sp.expand((z.T * laplacian * z)[0])
    edge_norm = sp.expand(
        (
            sp.sqrt(conductance)
            * incidence
            * mass_inverse_half
            * z
        ).dot(
            sp.sqrt(conductance)
            * incidence
            * mass_inverse_half
            * z
        )
    )

    require_zero_matrix("laplacian_is_symmetric", laplacian - laplacian.T)
    require_zero("laplacian_quadratic_is_edge_norm", quadratic - edge_norm)
    constant_mode = sp.Matrix([sp.sqrt(m0), sp.sqrt(m1), sp.sqrt(m2)])
    require_zero_matrix(
        "mass_weighted_constant_is_null", laplacian * constant_mode
    )
    print("Mass-normalized path Laplacian: PASS")


def theorem_heat_features_are_positive_semidefinite() -> None:
    """Every finite spectral heat kernel is a Gram covariance."""
    print("== Spectral heat covariance ==")
    t = sp.symbols("t", positive=True)
    lam0, lam1, lam2 = sp.symbols(
        "lambda0 lambda1 lambda2", nonnegative=True
    )
    v00, v01, v02, v10, v11, v12 = sp.symbols(
        "v00 v01 v02 v10 v11 v12", real=True
    )
    features = sp.Matrix(
        [
            [
                v00 * sp.exp(-t * lam0 / 2),
                v01 * sp.exp(-t * lam1 / 2),
                v02 * sp.exp(-t * lam2 / 2),
            ],
            [
                v10 * sp.exp(-t * lam0 / 2),
                v11 * sp.exp(-t * lam1 / 2),
                v12 * sp.exp(-t * lam2 / 2),
            ],
        ]
    )
    covariance = features * features.T
    a0, a1 = sp.symbols("a0 a1", real=True)
    a = sp.Matrix([a0, a1])
    quadratic = sp.expand((a.T * covariance * a)[0])
    gram_norm = sp.expand((features.T * a).dot(features.T * a))

    require_zero_matrix(
        "heat_covariance_is_symmetric", covariance - covariance.T
    )
    require_zero("heat_covariance_is_gram", quadratic - gram_norm)
    print("Spectral heat covariance: PASS")


def theorem_normalized_affinity_jacobian() -> None:
    """The smooth query extension has the softmax covariance derivative."""
    print("== Smooth geodesic query extension ==")
    x = sp.symbols("x", real=True)
    a0 = sp.exp(-(x + 1) ** 2 / 2)
    a1 = sp.exp(-(x - 1) ** 2 / 2)
    affinities = sp.Matrix([a0, a1])
    probabilities = affinities / sum(affinities)
    log_gradients = sp.Matrix(
        [sp.diff(sp.log(a0), x), sp.diff(sp.log(a1), x)]
    )
    expected = sp.Matrix(
        [
            probabilities[i]
            * (
                log_gradients[i]
                - (probabilities.T * log_gradients)[0]
            )
            for i in range(2)
        ]
    )
    direct = probabilities.diff(x)

    require_zero_matrix("normalized_affinity_derivative", direct - expected)
    require_zero(
        "normalized_affinity_derivatives_sum_to_zero", sum(direct)
    )
    print("Smooth geodesic query extension: PASS")


def theorem_constant_heat_mode_is_redundant() -> None:
    """The path-Laplacian null mode duplicates the scalar constant kernel."""
    print("== Constant heat-mode projection ==")
    x, y = sp.symbols("x y", real=True)
    p = sp.Function("p")
    q = sp.Function("q")
    c, v0, v1 = sp.symbols("c v0 v1", real=True)

    probability_x = sp.Matrix([[p(x), 1 - p(x)]])
    probability_y = sp.Matrix([[q(y), 1 - q(y)]])
    nodal_features = sp.Matrix([[c, v0], [c, v1]])
    query_x = sp.simplify(probability_x * nodal_features)
    query_y = sp.simplify(probability_y * nodal_features)

    require_zero(
        "normalized_affinity_maps_null_mode_to_constant",
        query_x[0, 0] - c,
    )
    require_zero(
        "constant_query_mode_has_zero_cartesian_derivative",
        sp.diff(query_x[0, 0], x),
    )

    full_kernel = sp.expand((query_x * query_y.T)[0])
    projected_kernel = sp.expand(query_x[0, 1] * query_y[0, 1])
    require_zero(
        "null_mode_is_exact_constant_covariance",
        full_kernel - projected_kernel - c**2,
    )

    joint_x = sp.Matrix(
        [
            [query_x[0, 1]],
            [sp.diff(query_x[0, 1], x)],
        ]
    )
    joint_covariance = sp.simplify(joint_x * joint_x.T)
    a0, a1 = sp.symbols("a0 a1", real=True)
    coefficients = sp.Matrix([a0, a1])
    quadratic = sp.expand(
        (coefficients.T * joint_covariance * coefficients)[0]
    )
    feature_norm = sp.expand((joint_x.T * coefficients)[0] ** 2)
    require_zero(
        "projected_joint_energy_force_covariance_is_psd",
        quadratic - feature_norm,
    )
    print("Constant heat-mode projection: PASS")


def theorem_soft_joint_energy_force_blocks() -> None:
    """The atomistic and heat terms form one conservative joint E/F tensor."""
    print("== Soft joint energy-force covariance ==")
    sigma2, ell, gamma = sp.symbols(
        "sigma2 ell gamma", positive=True
    )
    x1, x2, y1, y2 = sp.symbols("x1 x2 y1 y2", real=True)
    x = sp.Matrix([x1, x2])
    y = sp.Matrix([y1, y2])

    delta = x - y
    atomistic = sigma2 * sp.exp(-delta.dot(delta) / (2 * ell**2))
    hx = sp.Matrix([sp.sin(x1), x1 * x2])
    hy = sp.Matrix([sp.sin(y1), y1 * y2])
    heat = gamma * hx.dot(hy)
    kernel = atomistic + heat

    direct_eg = sp.Matrix([[sp.diff(kernel, yi) for yi in y]])
    direct_ge = sp.Matrix([sp.diff(kernel, xi) for xi in x])
    direct_gg = sp.Matrix(
        [[sp.diff(kernel, xi, yi) for yi in y] for xi in x]
    )

    jx = hx.jacobian(x)
    jy = hy.jacobian(y)
    expected_eg = sp.Matrix(
        [[sp.diff(atomistic, yi) for yi in y]]
    ) + gamma * (hx.T * jy)
    expected_ge = sp.Matrix(
        [sp.diff(atomistic, xi) for xi in x]
    ) + gamma * (jx.T * hy)
    expected_gg = sp.Matrix(
        [[sp.diff(atomistic, xi, yi) for yi in y] for xi in x]
    ) + gamma * (jx.T * jy)

    require_zero_matrix("energy_gradient_heat_block", direct_eg - expected_eg)
    require_zero_matrix("gradient_energy_heat_block", direct_ge - expected_ge)
    require_zero_matrix(
        "gradient_gradient_heat_block", direct_gg - expected_gg
    )
    require_zero(
        "zero_geodesic_weight_recovers_atomistic_kernel",
        kernel.subs(gamma, 0) - atomistic,
    )
    print("Soft joint energy-force covariance: PASS")


def theorem_joint_feature_factor_reconstruction() -> None:
    """The stacked [h; grad h] factor reconstructs the joint E/F blocks."""
    print("== Joint feature-factor reconstruction ==")
    gamma = sp.symbols("gamma", positive=True)
    x1, x2, y1, y2 = sp.symbols("x1 x2 y1 y2", real=True)
    x = sp.Matrix([x1, x2])
    y = sp.Matrix([y1, y2])

    # Three reference nodes and their nodal heat features. Each column is one
    # retained mode; the constant null mode is appended separately below.
    nodal_features = sp.Matrix(
        [
            [sp.Rational(2, 5), -sp.Rational(1, 3)],
            [-sp.Rational(1, 7), sp.Rational(4, 9)],
            [sp.Rational(1, 2), sp.Rational(1, 5)],
        ]
    )
    nodes = [sp.Matrix([-1, 0]), sp.Matrix([0, 1]), sp.Matrix([1, 0])]

    def query_feature(point: sp.MatrixBase, features: sp.MatrixBase):
        affinities = sp.Matrix(
            [sp.exp(-(point - c).dot(point - c) / 2) for c in nodes]
        )
        probabilities = (affinities / sum(affinities)).T
        return probabilities * features

    hx = query_feature(x, nodal_features)
    hy = query_feature(y, nodal_features)
    mode_count = nodal_features.cols
    kernel = gamma * (hx * hy.T)[0]

    def stacked_factor(
        point: sp.MatrixBase, query: sp.MatrixBase
    ) -> sp.MatrixBase:
        rows = [sp.sqrt(gamma) * query]
        for coordinate in point:
            rows.append(
                sp.sqrt(gamma)
                * query.applyfunc(lambda e: sp.diff(e, coordinate))
            )
        return sp.Matrix.vstack(*rows)

    factor_x = stacked_factor(x, hx)
    factor_y = stacked_factor(y, hy)
    gram = factor_x * factor_y.T

    dimensions = x.shape[0]
    blocks = sp.zeros(dimensions + 1, dimensions + 1)
    blocks[0, 0] = kernel
    for d in range(dimensions):
        blocks[0, d + 1] = sp.diff(kernel, y[d])
        blocks[d + 1, 0] = sp.diff(kernel, x[d])
    for c in range(dimensions):
        for d in range(dimensions):
            blocks[c + 1, d + 1] = sp.diff(kernel, x[c], y[d])

    require_zero_matrix("stacked_gram_equals_joint_blocks", gram - blocks)
    require_zero(
        "feature_factor_has_one_column_per_mode",
        sp.Integer(factor_x.cols - mode_count),
    )

    # Appending the constant null mode only adds a constant to the energy block
    # and carries a zero force feature, so it duplicates ConstantCF and is
    # dropped: the identifiable factor keeps exactly the nonconstant modes.
    with_constant = nodal_features.row_join(sp.Matrix([[1], [1], [1]]))
    hx_full = query_feature(x, with_constant)
    hy_full = query_feature(y, with_constant)
    energy_full = gamma * (hx_full * hy_full.T)[0]
    require_zero(
        "constant_mode_adds_constant_to_energy_block",
        sp.diff(energy_full - kernel, x1),
    )
    require_zero(
        "constant_mode_has_zero_force_feature",
        sp.diff(hx_full[0, with_constant.cols - 1], x1),
    )
    print("Joint feature-factor reconstruction: PASS")


def theorem_scale_free_spectral_heat_time() -> None:
    """A Fiedler-normalized heat time is invariant to the path metric scale."""
    print("== Scale-free spectral heat time ==")
    c0, c1 = sp.symbols("c0 c1", positive=True)
    m0, m1, m2 = sp.symbols("m0 m1 m2", positive=True)
    scale = sp.symbols("scale", positive=True)
    incidence = sp.Matrix([[-1, 1, 0], [0, -1, 1]])

    def laplacian(conductances, masses) -> sp.MatrixBase:
        conductance = sp.diag(*conductances)
        mass_inverse_half = sp.diag(*[1 / sp.sqrt(m) for m in masses])
        return (
            mass_inverse_half
            * incidence.T
            * conductance
            * incidence
            * mass_inverse_half
        )

    base = laplacian([c0, c1], [m0, m1, m2])
    # A uniform metric rescaling by ~scale~ divides every edge conductance by
    # ~scale~ and multiplies every lumped mass by ~scale~.
    scaled = laplacian(
        [c0 / scale, c1 / scale], [scale * m0, scale * m1, scale * m2]
    )
    require_zero_matrix(
        "uniform_scale_divides_laplacian_by_scale_squared",
        scaled - base / scale**2,
    )

    # The eigenvalues therefore rescale by 1/scale**2, so the heat weight of any
    # mode measured in Fiedler units exp(-lambda_k / lambda_1) is unchanged.
    lambda1, lambda_k = sp.symbols("lambda1 lambda_k", positive=True)
    weight = sp.exp(-lambda_k / lambda1)
    weight_scaled = sp.exp(
        -(lambda_k / scale**2) / (lambda1 / scale**2)
    )
    require_zero(
        "fiedler_normalized_heat_weight_is_scale_invariant",
        weight - weight_scaled,
    )
    print("Scale-free spectral heat time: PASS")


def theorem_linear_geometry_descriptor_is_regular() -> None:
    """Log pair distances and their Jacobian stay finite at a linear molecule."""
    print("== Linear-geometry regularity ==")
    a, b = sp.symbols("a b", positive=True)
    x0, y0, x1, y1, x2, y2 = sp.symbols(
        "x0 y0 x1 y1 x2 y2", real=True
    )
    positions = [sp.Matrix([x0, y0]), sp.Matrix([x1, y1]), sp.Matrix([x2, y2])]
    descriptor = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        delta = positions[i] - positions[j]
        descriptor.append(sp.log(delta.dot(delta)) / 2)
    descriptor_vector = sp.Matrix(descriptor)
    coordinates = sp.Matrix([x0, y0, x1, y1, x2, y2])
    jacobian = descriptor_vector.jacobian(coordinates)
    collinear = {x0: -a, y0: 0, x1: 0, y1: 0, x2: b, y2: 0}
    value_at_linear = sp.simplify(descriptor_vector.subs(collinear))
    jacobian_at_linear = sp.simplify(jacobian.subs(collinear))

    require(
        "linear_descriptor_has_no_singularity",
        not value_at_linear.has(sp.zoo, sp.oo, -sp.oo, sp.nan),
    )
    require(
        "linear_descriptor_jacobian_has_no_singularity",
        not jacobian_at_linear.has(sp.zoo, sp.oo, -sp.oo, sp.nan),
    )
    print("Linear-geometry regularity: PASS")


def theorem_fixed_base_evidence_weight() -> None:
    """Woodbury reduction gives the exact one-dimensional mixing objective."""
    print("== Evidence-selected soft weight ==")
    gamma, a = sp.symbols("gamma a", positive=True)
    c = sp.symbols("c", real=True)
    delta_nlml = sp.Rational(1, 2) * (
        sp.log(1 + gamma * a)
        - gamma * a * c**2 / (1 + gamma * a)
    )
    score = sp.Rational(1, 2) * (
        a / (1 + gamma * a)
        - a * c**2 / (1 + gamma * a) ** 2
    )

    require_zero(
        "evidence_weight_score_is_exact",
        sp.diff(delta_nlml, gamma) - score,
    )
    require_zero(
        "zero_weight_is_exact_base_model", delta_nlml.subs(gamma, 0)
    )
    require_zero(
        "boundary_score_uses_feature_signal",
        score.subs(gamma, 0) - a * (1 - c**2) / 2,
    )
    require_zero(
        "individual_mode_stationary_weight",
        score.subs(gamma, (c**2 - 1) / a),
    )
    print("Evidence-selected soft weight: PASS")


def theorem_feature_factor_whitening() -> None:
    """Whitening the feature factor preserves PSD and the exact likelihood."""
    print("== Stable feature-factor whitening ==")
    gamma = sp.symbols("gamma", nonnegative=True)
    l0, l1 = sp.symbols("l0 l1", positive=True)
    h0, h1, z0, z1 = sp.symbols("h0 h1 z0 z1", real=True)
    lower = sp.diag(l0, l1)
    base = lower * lower.T
    features = sp.Matrix([h0, h1])
    whitened_features = lower.inv() * features
    identity = sp.eye(2)

    composite = base + gamma * features * features.T
    whitened_composite = (
        lower
        * (identity + gamma * whitened_features * whitened_features.T)
        * lower.T
    )
    require_zero_matrix(
        "feature_whitening_preserves_composite_covariance",
        composite - whitened_composite,
    )

    q0, q1 = sp.symbols("q0 q1", real=True)
    q = sp.Matrix([q0, q1])
    feature_quadratic = sp.expand(
        (q.T * features * features.T * q)[0]
    )
    require_zero(
        "feature_component_is_psd_gram",
        feature_quadratic - (features.T * q)[0] ** 2,
    )

    mode = (whitened_features.T * whitened_features)[0]
    unit_composite = identity + gamma * whitened_features * whitened_features.T
    require_zero(
        "matrix_determinant_lemma",
        sp.det(unit_composite) - (1 + gamma * mode),
    )
    inverse = (
        identity
        - gamma
        / (1 + gamma * mode)
        * whitened_features
        * whitened_features.T
    )
    require_zero_matrix(
        "woodbury_inverse", unit_composite * inverse - identity
    )
    z = sp.Matrix([z0, z1])
    projection = (whitened_features.T * z)[0]
    require_zero(
        "woodbury_joint_target_quadratic",
        (z.T * inverse * z)[0]
        - z.dot(z)
        + gamma * projection**2 / (1 + gamma * mode),
    )
    print("Stable feature-factor whitening: PASS")


def theorem_circle_geodesic_gaussian_can_be_indefinite() -> None:
    """Four points on a great circle disprove unconditional Gaussian PSD."""
    angles = [0, sp.pi / 2, sp.pi, 3 * sp.pi / 2]
    distance2 = sp.Matrix(4, 4, lambda i, j: min(
        abs(angles[i] - angles[j]), 2 * sp.pi - abs(angles[i] - angles[j])) ** 2)
    weights = sp.Matrix([1, -1, 1, -1])
    require_zero("circle_witness_has_zero_sum", sum(weights))
    require_zero("squared_geodesic_distance_violates_negative_type",
                 (weights.T * distance2 * weights)[0] - 2 * sp.pi ** 2)
    length2 = sp.pi ** 2 / (8 * sp.log(sp.Rational(4, 3)))
    kernel = distance2.applyfunc(lambda d: sp.simplify(sp.exp(-d / (2 * length2))))
    require_zero("circle_gaussian_has_negative_quadratic_form",
                 (weights.T * kernel * weights)[0] + sp.Rational(47, 64))
    print("Circle geodesic Gaussian counterexample: PASS")


def main() -> None:
    theorem_circle_geodesic_gaussian_can_be_indefinite()
    theorem_mass_normalized_path_laplacian_is_psd()
    theorem_heat_features_are_positive_semidefinite()
    theorem_normalized_affinity_jacobian()
    theorem_constant_heat_mode_is_redundant()
    theorem_soft_joint_energy_force_blocks()
    theorem_joint_feature_factor_reconstruction()
    theorem_scale_free_spectral_heat_time()
    theorem_linear_geometry_descriptor_is_regular()
    theorem_feature_factor_whitening()
    theorem_fixed_base_evidence_weight()
    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
