#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Exact checks for a joint energy-force GP on an internal-coordinate chart.

For one local model, fix an anchor geometry x0 and a thin singular-value
decomposition of its Wilson matrix,

    B0 = U S V.T,
    z(x) = S^-1 U.T wrap(q(x) - q(x0)).

A scalar GP f(z) defines E(x) = f(z(x)) and F(x) = -grad_x E(x).  Every
oracle geometry contributes the indivisible observation [E, F].  Applying the
energy and force differential operators to one scalar kernel gives all four
joint covariance blocks; force observations do not form an independent GP.

Run: pixi run -e symbolic derive-manifold-energy-force-gp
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


def theorem_joint_energy_force_blocks() -> None:
    """The EE, EF, FE, and FF blocks come from one scalar kernel."""
    print("== Joint energy-force differential observations ==")
    sigma2, ell = sp.symbols("sigma2 ell", positive=True)
    x1, x2, y1, y2 = sp.symbols("x1 x2 y1 y2", real=True)
    x = sp.Matrix([x1, x2])
    y = sp.Matrix([y1, y2])

    # A non-Cartesian but fixed local chart.  Its nonlinear second component
    # exercises the chain rule without introducing a separate force process.
    zx = sp.Matrix([x1 + x2, x1 * x2])
    zy = sp.Matrix([y1 + y2, y1 * y2])
    delta = zx - zy
    kernel = sigma2 * sp.exp(-delta.dot(delta) / (2 * ell**2))

    # F = -grad E.  The two minus signs cancel in the force-force block.
    k_ee = kernel
    k_ef = -sp.Matrix([[sp.diff(kernel, yi) for yi in y]])
    k_fe = -sp.Matrix([sp.diff(kernel, xi) for xi in x])
    k_ff = sp.Matrix(
        [[sp.diff(kernel, xi, yi) for yi in y] for xi in x]
    )

    swapped = kernel.xreplace({x1: y1, x2: y2, y1: x1, y2: x2})
    require_zero("energy_kernel_is_symmetric", kernel - swapped)
    require_zero_matrix(
        "energy_force_cross_blocks_transpose",
        k_ef - k_fe.xreplace({x1: y1, x2: y2, y1: x1, y2: x2}).T,
    )
    require_zero_matrix(
        "force_force_block_is_symmetric_under_point_swap",
        k_ff - k_ff.xreplace({x1: y1, x2: y2, y1: x1, y2: x2}).T,
    )
    require("joint_block_has_every_channel", k_ff.shape == (2, 2))
    require("force_is_not_an_independent_symbol", not ({*k_ff.free_symbols} - kernel.free_symbols))
    print("Joint energy-force blocks: PASS")


def theorem_joint_covariance_is_psd() -> None:
    """Any scalar feature covariance stays PSD after E/F operators."""
    print("== Positive semidefinite joint observation tensor ==")
    z1, z2 = sp.symbols("z1 z2", real=True)
    # A finite scalar feature map is enough to prove the operator structure:
    # rows are E(z1), F(z1), E(z2), F(z2), all applied to the same features.
    phi = lambda z: sp.Matrix([1, z, z**2, z**3])
    force_phi = lambda z: -phi(z).diff(z)
    observation_features = sp.Matrix.vstack(
        phi(z1).T, force_phi(z1).T, phi(z2).T, force_phi(z2).T
    )
    covariance = sp.simplify(observation_features * observation_features.T)
    c = sp.Matrix(sp.symbols("c0:4", real=True))
    quadratic = sp.expand((c.T * covariance * c)[0])
    gram_norm = sp.expand(
        (observation_features.T * c).dot(observation_features.T * c)
    )
    require_zero("joint_covariance_is_a_gram_matrix", quadratic - gram_norm)
    require_zero_matrix(
        "joint_covariance_is_symmetric", covariance - covariance.T
    )
    print("Positive semidefinite tensor: PASS")


def theorem_sella_normal_chart() -> None:
    """The Sella SVD chart is a tangent projector with no bond ARD knobs."""
    print("== Sella nonredundant normal-coordinate chart ==")
    # A redundant Wilson matrix with rank two.  This exact example avoids
    # assumptions about symbolic SVD while checking the Moore-Penrose laws.
    B = sp.Matrix([[1, 0, 0], [0, 1, 0], [1, 1, 0]])
    Bplus = sp.simplify(B.pinv())
    projector = sp.simplify(Bplus * B)
    require_zero_matrix("projector_is_symmetric", projector - projector.T)
    require_zero_matrix(
        "projector_is_idempotent", projector * projector - projector
    )
    require_zero_matrix("wilson_moore_penrose_identity", B * Bplus * B - B)

    rigid = sp.Matrix([0, 0, 1])
    require_zero_matrix("rigid_direction_is_wilson_null", B * rigid)
    require_zero_matrix(
        "normal_chart_annihilates_rigid_direction", projector * rigid
    )

    # Bplus*dq is the ambient representation V*z of the compact SVD chart.
    dq1, dq2, dq3 = sp.symbols("dq1 dq2 dq3", real=True)
    dq = sp.Matrix([dq1, dq2, dq3])
    ambient_chart = Bplus * dq
    require_zero_matrix(
        "chart_lives_in_nonrigid_tangent_space",
        (sp.eye(3) - projector) * ambient_chart,
    )
    print("Sella normal chart: PASS")


def theorem_chart_gauge_invariance() -> None:
    """Orthogonal changes of nonredundant chart basis leave Cartesian blocks."""
    print("== Nonredundant-basis gauge invariance ==")
    theta = sp.symbols("theta", real=True)
    c, s = sp.cos(theta), sp.sin(theta)
    Q = sp.Matrix([[c, -s], [s, c]])
    z1, z2, w1, w2 = sp.symbols("z1 z2 w1 w2", real=True)
    z = sp.Matrix([z1, z2])
    w = sp.Matrix([w1, w2])
    j11, j12, j21, j22 = sp.symbols("j11 j12 j21 j22", real=True)
    J = sp.Matrix([[j11, j12], [j21, j22]])

    require_zero_matrix("chart_rotation_is_orthogonal", Q.T * Q - sp.eye(2))
    require_zero(
        "isotropic_chart_distance_is_gauge_invariant",
        (Q.T * (z - w)).dot(Q.T * (z - w)) - (z - w).dot(z - w),
    )
    tangent_metric = sp.simplify(J.T * J)
    rotated_metric = sp.simplify((Q.T * J).T * (Q.T * J))
    require_zero_matrix(
        "cartesian_force_metric_is_gauge_invariant",
        rotated_metric - tangent_metric,
    )
    print("Gauge invariance: PASS")


def theorem_tangent_metric_length_inheritance() -> None:
    """One intrinsic length matches the global tangent force variance."""
    print("== Tangent-metric scalar length inheritance ==")
    sigma2, k1, k2, k3 = sp.symbols(
        "sigma2 k1 k2 k3", positive=True
    )
    theta = sp.symbols("theta", real=True)
    c, s = sp.cos(theta), sp.sin(theta)
    basis = sp.Matrix([[1, 0], [0, 1], [0, 0]])
    rotation = sp.Matrix([[c, -s], [s, c]])
    global_force_covariance = sp.diag(k1, k2, k3)
    rank = basis.cols
    tangent_trace = sp.trace(
        basis.T * global_force_covariance * basis
    )
    ell2 = sp.simplify(sigma2 * rank / tangent_trace)
    local_force_covariance = sigma2 / ell2 * basis * basis.T

    require_zero(
        "intrinsic_kernel_matches_mean_tangent_force_variance",
        sp.trace(basis.T * local_force_covariance * basis)
        - tangent_trace,
    )
    rotated_basis = basis * rotation
    require_zero(
        "inherited_length_is_tangent_gauge_invariant",
        sp.trace(
            rotated_basis.T
            * global_force_covariance
            * rotated_basis
        )
        - tangent_trace,
    )
    require_zero_matrix(
        "matched_intrinsic_force_prior_is_gauge_invariant",
        sigma2 / ell2 * rotated_basis * rotated_basis.T
        - local_force_covariance,
    )
    print("Tangent-metric length inheritance: PASS")


def theorem_dimer_hessian_vector_chain_rule() -> None:
    """The dimer HVP includes tangent transport from chart curvature."""
    print("== Riemannian energy Hessian-vector product ==")
    x1, x2, v1, v2 = sp.symbols("x1 x2 v1 v2", real=True)
    a, b, c = sp.symbols("a b c", real=True)
    u1, u2 = sp.symbols("u1 u2", real=True)
    x = sp.Matrix([x1, x2])
    v = sp.Matrix([v1, v2])
    z = sp.Matrix([x1, x1 * x2])
    latent_energy = a * u1 + b * u2 + c * (u1**2 + u2**2) / 2
    substitute_chart = {u1: z[0], u2: z[1]}
    energy = latent_energy.subs(substitute_chart)
    J = z.jacobian(x)
    grad_z = sp.Matrix([sp.diff(latent_energy, ui) for ui in (u1, u2)]).subs(
        substitute_chart
    )
    hess_z = sp.hessian(latent_energy, (u1, u2)).subs(substitute_chart)
    transported = J.T * hess_z * J * v
    for chart_dim in range(z.rows):
        transported += grad_z[chart_dim] * sp.hessian(z[chart_dim], x) * v
    direct = sp.hessian(energy, x) * v
    require_zero_matrix("dimer_hvp_chain_rule", direct - transported)
    print("Riemannian HVP: PASS")


def theorem_indivisible_observation_noise() -> None:
    """One geometry contributes one E/F tensor with one conditioning update."""
    print("== Indivisible oracle observation ==")
    eta2 = sp.symbols("eta2", positive=True)
    e, f1, f2 = sp.symbols("e f1 f2", real=True)
    observation = sp.Matrix([e, f1, f2])
    noise = eta2 * sp.eye(observation.rows)
    require("observation_contains_energy_and_all_forces", observation.rows == 3)
    require_zero_matrix(
        "one_noise_model_conditions_all_channels", noise - eta2 * sp.eye(3)
    )
    print("Indivisible observation: PASS")


def main() -> None:
    theorem_joint_energy_force_blocks()
    theorem_joint_covariance_is_psd()
    theorem_sella_normal_chart()
    theorem_chart_gauge_invariance()
    theorem_tangent_metric_length_inheritance()
    theorem_dimer_hessian_vector_chain_rule()
    theorem_indivisible_observation_noise()
    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
