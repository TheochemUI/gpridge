#!/usr/bin/env python3
"""Exact checks for a symmetry-adapted joint energy-force Gaussian process.

Let a finite molecular symmetry group G act on Cartesian configurations through
orthogonal atom-permutation matrices R_g. For a scalar base kernel k_0 that is
invariant under simultaneous actions,

    k_0(R_g x, R_g y) = k_0(x, y),

the Reynolds-projected kernel is

    k_G(x, y)
      = |G|^-2 sum_{g,h in G} k_0(R_g x, R_h y)
      = |G|^-1 sum_{g in G} k_0(x, R_g y).

It is a Gram kernel of the group-averaged feature map, is invariant in each
argument, and therefore gives an invariant energy and an equivariant force.
Every energy-force covariance block is obtained by differentiating this one
scalar kernel:

    K_EE = k_G
    K_EF = -d_y k_G
    K_FE = -d_x k_G
    K_FF =  d_x d_y k_G.

The same projection applies to the finite geodesic heat feature map. Projecting
only that additive feature while retaining an indexed atomistic base kernel is
insufficient: the composite GP still violates molecular permutation symmetry.

Run: pixi run -e symbolic derive-symmetry-adapted-joint-gp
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


def require_nonzero(name: str, expression) -> None:
    require(name, sp.simplify(expression) != 0)


def require_zero_matrix(name: str, matrix: sp.MatrixBase) -> None:
    require(name, all(sp.simplify(value) == 0 for value in matrix))


def require_nonzero_matrix(name: str, matrix: sp.MatrixBase) -> None:
    require(name, any(sp.simplify(value) != 0 for value in matrix))


def scalar_feature(a, b) -> sp.Matrix:
    """A feature map closed under exchange of two identical atoms."""
    sqrt2 = sp.sqrt(2)
    return sp.Matrix([1, sqrt2 * a, sqrt2 * b, 2 * a * b, a**2, b**2])


def swap(expression, first, second):
    """Apply a two-atom permutation as a simultaneous substitution."""
    return expression.xreplace({first: second, second: first})


def joint_energy_force_blocks(
    kernel, x: sp.Matrix, y: sp.Matrix
) -> tuple[sp.Expr, sp.Matrix, sp.Matrix, sp.Matrix]:
    k_ee = kernel
    k_ef = -sp.Matrix([[sp.diff(kernel, coordinate) for coordinate in y]])
    k_fe = -sp.Matrix([sp.diff(kernel, coordinate) for coordinate in x])
    k_ff = sp.Matrix(
        [
            [
                sp.diff(kernel, x_coordinate, y_coordinate)
                for y_coordinate in y
            ]
            for x_coordinate in x
        ]
    )
    return k_ee, k_ef, k_fe, k_ff


def theorem_reynolds_projection_is_invariant_psd() -> None:
    """The group average is a Gram kernel invariant in each argument."""
    print("== Reynolds projection of a scalar kernel ==")
    x1, x2, y1, y2 = sp.symbols("x1 x2 y1 y2", real=True)
    x_feature = scalar_feature(x1, x2)
    y_feature = scalar_feature(y1, y2)
    px_feature = scalar_feature(x2, x1)
    py_feature = scalar_feature(y2, y1)
    base = sp.expand(x_feature.dot(y_feature))

    require_zero(
        "base_kernel_is_simultaneously_invariant",
        swap(swap(base, x1, x2), y1, y2) - base,
    )
    require_nonzero(
        "indexed_base_kernel_is_not_individually_invariant",
        swap(base, x1, x2) - base,
    )

    projected_x = sp.simplify((x_feature + px_feature) / 2)
    projected_y = sp.simplify((y_feature + py_feature) / 2)
    projected = sp.expand(projected_x.dot(projected_y))
    one_sided = sp.expand((base + swap(base, y1, y2)) / 2)
    double_sided = sp.expand(
        (
            base
            + swap(base, x1, x2)
            + swap(base, y1, y2)
            + swap(swap(base, x1, x2), y1, y2)
        )
        / 4
    )

    require_zero(
        "double_group_average_reduces_to_one_sided_average",
        double_sided - one_sided,
    )
    require_zero(
        "projected_feature_gram_equals_reynolds_average",
        projected - one_sided,
    )
    require_zero(
        "projected_kernel_is_invariant_in_left_argument",
        swap(projected, x1, x2) - projected,
    )
    require_zero(
        "projected_kernel_is_invariant_in_right_argument",
        swap(projected, y1, y2) - projected,
    )

    z1, z2 = sp.symbols("z1 z2", real=True)
    projected_z = (
        scalar_feature(z1, z2) + scalar_feature(z2, z1)
    ) / 2
    coefficients = sp.Matrix(sp.symbols("c0:2", real=True))
    observation_features = sp.Matrix.hstack(
        projected_x, projected_z
    ).T
    gram = observation_features * observation_features.T
    quadratic = sp.expand((coefficients.T * gram * coefficients)[0])
    feature_norm = sp.expand(
        (observation_features.T * coefficients).dot(
            observation_features.T * coefficients
        )
    )
    require_zero("projected_kernel_is_psd_gram", quadratic - feature_norm)
    print("Reynolds projection of a scalar kernel: PASS")


def theorem_joint_blocks_are_invariant_and_equivariant() -> None:
    """Differential observations inherit the scalar kernel symmetry."""
    print("== Symmetry of joint energy-force blocks ==")
    x1, x2, y1, y2 = sp.symbols("x1 x2 y1 y2", real=True)
    x = sp.Matrix([x1, x2])
    y = sp.Matrix([y1, y2])
    permutation = sp.Matrix([[0, 1], [1, 0]])
    projected_x = (
        scalar_feature(x1, x2) + scalar_feature(x2, x1)
    ) / 2
    projected_y = (
        scalar_feature(y1, y2) + scalar_feature(y2, y1)
    ) / 2
    kernel = sp.expand(projected_x.dot(projected_y))
    k_ee, k_ef, k_fe, k_ff = joint_energy_force_blocks(kernel, x, y)

    require_zero(
        "energy_energy_is_left_invariant",
        swap(k_ee, x1, x2) - k_ee,
    )
    require_zero(
        "energy_energy_is_right_invariant",
        swap(k_ee, y1, y2) - k_ee,
    )
    require_zero_matrix(
        "force_energy_is_left_equivariant",
        swap(k_fe, x1, x2) - permutation * k_fe,
    )
    require_zero_matrix(
        "energy_force_is_right_equivariant",
        swap(k_ef, y1, y2) - k_ef * permutation.T,
    )
    require_zero_matrix(
        "force_force_is_left_equivariant",
        swap(k_ff, x1, x2) - permutation * k_ff,
    )
    require_zero_matrix(
        "force_force_is_right_equivariant",
        swap(k_ff, y1, y2) - k_ff * permutation.T,
    )
    require_zero_matrix(
        "force_force_is_biequivariant",
        swap(swap(k_ff, x1, x2), y1, y2)
        - permutation * k_ff * permutation.T,
    )

    swapped_fe = k_fe.xreplace({x1: y1, x2: y2, y1: x1, y2: x2})
    swapped_ff = k_ff.xreplace({x1: y1, x2: y2, y1: x1, y2: x2})
    require_zero_matrix(
        "energy_force_and_force_energy_are_transposes",
        k_ef - swapped_fe.T,
    )
    require_zero_matrix(
        "force_force_is_symmetric_under_geometry_exchange",
        k_ff - swapped_ff.T,
    )
    print("Symmetry of joint energy-force blocks: PASS")


def theorem_joint_tensor_is_one_feature_gram() -> None:
    """Energy and forces remain observations of one projected scalar GP."""
    print("== Joint projected feature Gram ==")
    x1, x2, y1, y2 = sp.symbols("x1 x2 y1 y2", real=True)
    x = sp.Matrix([x1, x2])
    y = sp.Matrix([y1, y2])
    projected_x = (
        scalar_feature(x1, x2) + scalar_feature(x2, x1)
    ) / 2
    projected_y = (
        scalar_feature(y1, y2) + scalar_feature(y2, y1)
    ) / 2
    kernel = sp.expand(projected_x.dot(projected_y))
    k_ee, k_ef, k_fe, k_ff = joint_energy_force_blocks(kernel, x, y)

    observed_x = sp.Matrix.vstack(
        projected_x.T, -projected_x.jacobian(x).T
    )
    observed_y = sp.Matrix.vstack(
        projected_y.T, -projected_y.jacobian(y).T
    )
    joint_from_features = sp.simplify(observed_x * observed_y.T)
    joint_from_derivatives = sp.Matrix([[k_ee]]).row_join(k_ef).col_join(
        k_fe.row_join(k_ff)
    )
    require_zero_matrix(
        "joint_differential_tensor_equals_feature_gram",
        joint_from_derivatives - joint_from_features,
    )

    coefficients = sp.Matrix(sp.symbols("a0:3", real=True))
    self_covariance = sp.simplify(observed_x * observed_x.T)
    quadratic = sp.expand(
        (coefficients.T * self_covariance * coefficients)[0]
    )
    feature_norm = sp.expand(
        (observed_x.T * coefficients).dot(
            observed_x.T * coefficients
        )
    )
    require_zero(
        "joint_energy_force_covariance_is_psd",
        quadratic - feature_norm,
    )
    print("Joint projected feature Gram: PASS")


def normalized_path_features(first, second) -> sp.Matrix:
    """Two-node heat extension with smooth normalized Cartesian affinities."""
    affinity0 = sp.exp(-(first**2 + (second - 2) ** 2) / 2)
    affinity1 = sp.exp(-((first - 1) ** 2 + (second - 3) ** 2) / 2)
    normalizer = affinity0 + affinity1
    return sp.Matrix([affinity0 / normalizer, affinity1 / normalizer])


def theorem_geodesic_features_require_group_projection() -> None:
    """A path feature becomes invariant only after averaging its group orbit."""
    print("== Symmetry projection of geodesic heat features ==")
    x1, x2 = sp.symbols("x1 x2", real=True)
    x = sp.Matrix([x1, x2])
    permutation = sp.Matrix([[0, 1], [1, 0]])
    raw = normalized_path_features(x1, x2)
    raw_permuted = normalized_path_features(x2, x1)
    require_nonzero_matrix(
        "raw_path_affinity_breaks_atom_exchange_symmetry",
        raw_permuted - raw,
    )

    projected = sp.simplify((raw + raw_permuted) / 2)
    require_zero_matrix(
        "projected_path_feature_is_invariant",
        swap(projected, x1, x2) - projected,
    )
    jacobian = projected.jacobian(x)
    require_zero_matrix(
        "projected_path_jacobian_is_equivariant",
        swap(jacobian, x1, x2) - jacobian * permutation.T,
    )
    require_zero(
        "projected_normalized_affinities_retain_partition_of_unity",
        sum(projected) - 1,
    )
    print("Symmetry projection of geodesic heat features: PASS")


def theorem_partial_projection_leaves_composite_wrong() -> None:
    """A symmetric additive prior cannot repair an asymmetric base kernel."""
    print("== Full composite projection requirement ==")
    gamma = sp.symbols("gamma", nonnegative=True)
    x1, x2, y1, y2 = sp.symbols("x1 x2 y1 y2", real=True)
    base = sp.expand(
        scalar_feature(x1, x2).dot(scalar_feature(y1, y2))
    )
    geodesic_x = sp.Matrix([x1 + x2, x1 * x2])
    geodesic_y = sp.Matrix([y1 + y2, y1 * y2])
    symmetric_geodesic = geodesic_x.dot(geodesic_y)
    partially_projected = base + gamma * symmetric_geodesic
    partial_defect = sp.expand(
        swap(partially_projected, x1, x2) - partially_projected
    )
    base_defect = sp.expand(swap(base, x1, x2) - base)

    require_zero(
        "symmetric_addon_leaves_base_symmetry_defect",
        partial_defect - base_defect,
    )
    require_nonzero(
        "partially_projected_composite_is_not_invariant",
        partial_defect,
    )

    projected_composite = sp.expand(
        (
            partially_projected
            + swap(partially_projected, x1, x2)
            + swap(partially_projected, y1, y2)
            + swap(
                swap(partially_projected, x1, x2),
                y1,
                y2,
            )
        )
        / 4
    )
    require_zero(
        "fully_projected_composite_is_left_invariant",
        swap(projected_composite, x1, x2) - projected_composite,
    )
    require_zero(
        "fully_projected_composite_is_right_invariant",
        swap(projected_composite, y1, y2) - projected_composite,
    )
    print("Full composite projection requirement: PASS")


def theorem_posterior_mean_inherits_symmetry() -> None:
    """Any E/F conditioning coefficients preserve query-side symmetry."""
    print("== Symmetry of the conditioned posterior mean ==")
    x1, x2, y1, y2 = sp.symbols("x1 x2 y1 y2", real=True)
    beta_e, beta_f1, beta_f2 = sp.symbols(
        "beta_e beta_f1 beta_f2", real=True
    )
    x = sp.Matrix([x1, x2])
    y = sp.Matrix([y1, y2])
    permutation = sp.Matrix([[0, 1], [1, 0]])
    projected_x = (
        scalar_feature(x1, x2) + scalar_feature(x2, x1)
    ) / 2
    projected_y = (
        scalar_feature(y1, y2) + scalar_feature(y2, y1)
    ) / 2
    kernel = sp.expand(projected_x.dot(projected_y))
    k_ee, k_ef, k_fe, k_ff = joint_energy_force_blocks(kernel, x, y)
    beta_force = sp.Matrix([beta_f1, beta_f2])
    mean_energy = sp.expand(k_ee * beta_e + (k_ef * beta_force)[0])
    mean_force = sp.simplify(k_fe * beta_e + k_ff * beta_force)

    require_zero(
        "conditioned_energy_mean_is_invariant",
        swap(mean_energy, x1, x2) - mean_energy,
    )
    require_zero_matrix(
        "conditioned_force_mean_is_equivariant",
        swap(mean_force, x1, x2) - permutation * mean_force,
    )
    print("Symmetry of the conditioned posterior mean: PASS")


def main() -> None:
    theorem_reynolds_projection_is_invariant_psd()
    theorem_joint_blocks_are_invariant_and_equivariant()
    theorem_joint_tensor_is_one_feature_gram()
    theorem_geodesic_features_require_group_projection()
    theorem_partial_projection_leaves_composite_wrong()
    theorem_posterior_mean_inherits_symmetry()
    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
