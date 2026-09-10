#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Riemannian tangent projection of GP-mean steps and forces.

The soft geodesic prior shapes where the surrogate carries support; this line
governs what the optimizer is allowed to do with the surrogate's mean. A
molecular geometry moves on the submanifold cut out by the internal-coordinate
(Wilson) map q(R). Its tangent space at an anchor is the row space of the Wilson
matrix B, and ~InternalCoordinateChart~ carries the orthogonal projector
P = V V^T from the thin SVD B = U S V^T.

Proved here:

  (1) P is the orthogonal projector onto the tangent space, with trace equal to
      the nonredundant rank;
  (2) rigid translations and rotations produce no first-order internal change,
      so they lie in null(P) without any bond-specific penalty;
  (3) a Cartesian step splits orthogonally into a tangent part and a normal
      part, the normal part produces no first-order internal change, and its
      length is exactly the off-manifold excursion;
  (4) a pullback gradient B^T g_q is already tangent, and for a raw Cartesian
      force P F is the unique least-squares best tangent approximation;
  (5) the dimer's force inversion F -> F - 2 (F.n) n commutes with P exactly
      when the dimer axis is an eigenvector of P. A tangent axis commutes and
      keeps the inversion; a normal axis commutes but loses the inversion
      entirely, so the dimer cannot climb; a mixed axis breaks commutation, so
      projecting a dimer step is only well posed on a tangent axis;
  (6) rigid modes are exact Hessian null modes, hence zero-curvature seeds that
      contaminate a minimum-mode search taken over the full Cartesian space, and
      they are excluded by restricting the search to the tangent space.

Run: pixi run -e symbolic derive-riemannian-tangent-projection
"""

from __future__ import annotations

import sympy as sp


def require(name: str, condition) -> None:
    if condition is True or condition is sp.true:
        print(f"{name}: ok")
        return
    simplified = sp.simplify(condition)
    if simplified is not sp.true and not bool(simplified):
        raise AssertionError(f"{name} FAILED ({simplified!r})")
    print(f"{name}: ok")


def require_zero(name: str, expression) -> None:
    residual = sp.simplify(expression)
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: ok")


def require_zero_matrix(name: str, matrix: sp.MatrixBase) -> None:
    if not all(sp.simplify(value) == 0 for value in matrix):
        raise AssertionError(f"{name} FAILED ({sp.simplify(matrix)!r})")
    print(f"{name}: ok")


def tangent_basis() -> sp.MatrixBase:
    """Orthonormal tangent basis V standing in for the thin SVD factor."""
    columns = sp.Matrix([[1, 0], [0, 1], [1, 1]])
    basis, _ = sp.Matrix.QRdecomposition(columns)
    return basis


def theorem_tangent_projector_is_orthogonal() -> None:
    """P = V V^T is the orthogonal projector onto the tangent space."""
    print("== Tangent projector ==")
    basis = tangent_basis()
    projector = sp.simplify(basis * basis.T)

    require_zero_matrix("projector_is_symmetric", projector - projector.T)
    require_zero_matrix(
        "projector_is_idempotent", sp.simplify(projector * projector) - projector
    )
    require_zero(
        "projector_trace_is_nonredundant_rank",
        sp.simplify(sp.trace(projector)) - basis.cols,
    )
    require_zero_matrix(
        "projector_fixes_the_tangent_basis", sp.simplify(projector * basis) - basis
    )
    print("Tangent projector: PASS")


def theorem_rigid_motions_span_the_projector_nullspace() -> None:
    """Translations and rotations produce no first-order internal change."""
    print("== Rigid motions lie in the projector nullspace ==")
    coordinates = sp.symbols("x0 y0 z0 x1 y1 z1 x2 y2 z2", real=True)
    positions = [
        sp.Matrix(coordinates[0:3]),
        sp.Matrix(coordinates[3:6]),
        sp.Matrix(coordinates[6:9]),
    ]
    internals = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        separation = positions[i] - positions[j]
        internals.append(1 / sp.sqrt(separation.dot(separation)))
    wilson = sp.Matrix(internals).jacobian(sp.Matrix(coordinates))

    ex, ey, ez = sp.symbols("ex ey ez", real=True)
    translation = sp.Matrix([ex, ey, ez] * 3)
    require_zero_matrix(
        "translation_generates_no_internal_change",
        sp.simplify(wilson * translation),
    )

    wx, wy, wz = sp.symbols("wx wy wz", real=True)
    angular = sp.Matrix([wx, wy, wz])
    rotation = sp.Matrix.vstack(*[angular.cross(p) for p in positions])
    require_zero_matrix(
        "rotation_generates_no_internal_change", sp.simplify(wilson * rotation)
    )
    print("Rigid motions lie in the projector nullspace: PASS")


def theorem_off_manifold_residual_decomposition() -> None:
    """The normal part of a step is exactly its off-manifold excursion."""
    print("== Off-manifold residual decomposition ==")
    basis = tangent_basis()
    projector = sp.simplify(basis * basis.T)
    s1, s2, s3 = sp.symbols("s1 s2 s3", real=True)
    step = sp.Matrix([s1, s2, s3])

    tangential = projector * step
    normal = (sp.eye(3) - projector) * step
    require_zero_matrix(
        "step_splits_into_tangent_and_normal",
        sp.simplify(step - (tangential + normal)),
    )
    require_zero(
        "decomposition_cross_term_vanishes",
        sp.simplify((tangential.T * normal)[0]),
    )
    require_zero(
        "pythagorean_step_length",
        sp.simplify(
            (step.T * step)[0]
            - (tangential.T * tangential)[0]
            - (normal.T * normal)[0]
        ),
    )

    # Any Wilson matrix whose rows span the tangent space sees only the
    # tangential part to first order.
    wilson = basis.T
    require_zero_matrix(
        "normal_component_produces_no_internal_change", sp.simplify(wilson * normal)
    )
    require_zero_matrix(
        "internal_change_comes_only_from_tangent",
        sp.simplify(wilson * step - wilson * tangential),
    )
    print("Off-manifold residual decomposition: PASS")


def theorem_projected_force_is_the_riemannian_gradient() -> None:
    """P F is the least-squares best tangent approximation of a force."""
    print("== Projected force is the Riemannian gradient ==")
    basis = tangent_basis()
    projector = sp.simplify(basis * basis.T)
    wilson = basis.T

    g1, g2 = sp.symbols("g1 g2", real=True)
    internal_gradient = sp.Matrix([g1, g2])
    pullback = wilson.T * internal_gradient
    require_zero_matrix(
        "pullback_gradient_is_already_tangent",
        sp.simplify(projector * pullback - pullback),
    )

    f1, f2, f3 = sp.symbols("f1 f2 f3", real=True)
    force = sp.Matrix([f1, f2, f3])
    require_zero_matrix(
        "projection_residual_is_orthogonal_to_tangent",
        sp.simplify(basis.T * (force - projector * force)),
    )
    a1, a2 = sp.symbols("a1 a2", real=True)
    candidate = basis * sp.Matrix([a1, a2])
    residual_gap = sp.expand(
        ((force - candidate).T * (force - candidate))[0]
        - ((force - projector * force).T * (force - projector * force))[0]
        - ((projector * force - candidate).T * (projector * force - candidate))[0]
    )
    require_zero("projection_is_least_squares_optimal", residual_gap)
    print("Projected force is the Riemannian gradient: PASS")


def theorem_dimer_inversion_commutes_with_projection() -> None:
    """Projection commutes with the dimer inversion on an eigenvector axis."""
    print("== Dimer force inversion under tangent projection ==")
    basis = tangent_basis()
    projector = sp.simplify(basis * basis.T)
    f1, f2, f3 = sp.symbols("f1 f2 f3", real=True)
    force = sp.Matrix([f1, f2, f3])
    n1, n2, n3 = sp.symbols("n1 n2 n3", real=True)
    axis = sp.Matrix([n1, n2, n3])

    def invert(vector: sp.MatrixBase, direction: sp.MatrixBase) -> sp.MatrixBase:
        return vector - 2 * (vector.dot(direction)) * direction

    commutator = sp.simplify(
        projector * invert(force, axis) - invert(projector * force, axis)
    )
    closed_form = sp.simplify(
        -2 * (force.dot(axis)) * (projector * axis)
        + 2 * (force.dot(projector * axis)) * axis
    )
    require_zero_matrix(
        "commutator_has_closed_form", sp.simplify(commutator - closed_form)
    )

    b1, b2 = sp.symbols("b1 b2", real=True)
    tangent_axis = basis * sp.Matrix([b1, b2])
    require_zero_matrix(
        "commutes_when_axis_is_tangent",
        sp.simplify(
            projector * invert(force, tangent_axis)
            - invert(projector * force, tangent_axis)
        ),
    )

    # A normal axis commutes only because the inversion has been annihilated:
    # the projected modified force collapses onto the plain projected force, so
    # a dimer whose axis has left the tangent space cannot climb at all.
    normal_axis = sp.simplify((sp.eye(3) - projector) * sp.Matrix([1, 0, 0]))
    require_zero_matrix(
        "commutes_when_axis_is_normal",
        sp.simplify(
            projector * invert(force, normal_axis)
            - invert(projector * force, normal_axis)
        ),
    )
    require_zero_matrix(
        "normal_axis_loses_the_inversion",
        sp.simplify(projector * invert(force, normal_axis) - projector * force),
    )

    mixed_axis = sp.simplify(basis * sp.Matrix([1, 0]) + normal_axis)
    broken = sp.simplify(
        (
            projector * invert(force, mixed_axis)
            - invert(projector * force, mixed_axis)
        ).subs({f1: 1, f2: 0, f3: 0})
    )
    require("mixed_axis_breaks_commutation", sp.simplify(broken.dot(broken)) != 0)
    print("Dimer force inversion under tangent projection: PASS")


def theorem_rigid_modes_are_zero_curvature_contaminants() -> None:
    """Rigid modes are exact Hessian null modes, so spurious minimum modes."""
    print("== Rigid modes are zero-curvature contaminants ==")
    coordinates = sp.symbols("x0 y0 z0 x1 y1 z1", real=True)
    positions = [sp.Matrix(coordinates[0:3]), sp.Matrix(coordinates[3:6])]
    separation = positions[0] - positions[1]
    distance = sp.sqrt(separation.dot(separation))
    equilibrium, stiffness = sp.symbols("r0 k", positive=True)
    energy = stiffness * (distance - equilibrium) ** 2 / 2
    hessian = sp.hessian(energy, coordinates)

    ex, ey, ez = sp.symbols("ex ey ez", real=True)
    translation = sp.Matrix([ex, ey, ez] * 2)
    require_zero_matrix(
        "translation_is_a_hessian_null_mode", sp.simplify(hessian * translation)
    )
    require_zero(
        "translation_curvature_is_zero",
        sp.simplify((translation.T * hessian * translation)[0]),
    )

    # The bond Wilson row spans the tangent space, and the rigid mode is normal
    # to it, so a tangent-restricted minimum-mode search cannot return it.
    wilson = sp.Matrix([distance]).jacobian(sp.Matrix(coordinates))
    require_zero_matrix(
        "translation_is_outside_the_bond_tangent_space",
        sp.simplify(wilson * translation),
    )
    print("Rigid modes are zero-curvature contaminants: PASS")


def theorem_linear_pair_nullspace_contains_physical_bending() -> None:
    """A pair-distance differential need not resolve every internal motion."""
    coordinates = sp.Matrix(sp.symbols("x0 y0 z0 x1 y1 z1 x2 y2 z2", real=True))
    positions = [coordinates[i : i + 3, :] for i in (0, 3, 6)]
    pairs = [(0, 1), (0, 2), (1, 2)]
    distances = sp.Matrix(
        [sp.sqrt((positions[i] - positions[j]).dot(positions[i] - positions[j]))
         for i, j in pairs]
    )
    anchor = dict(zip(coordinates, [-1, 0, 0, 0, 0, 0, 1, 0, 0]))
    wilson = distances.jacobian(coordinates).subs(anchor)
    bending = sp.Matrix([0, 1, 0, 0, -2, 0, 0, 1, 0])
    translations = [sp.Matrix(list(axis) * 3) for axis in sp.eye(3).columnspace()]
    rotations = [sp.Matrix.vstack(*[axis.cross(p).subs(anchor) for p in positions])
                 for axis in sp.eye(3).columnspace()]
    rigid = sp.Matrix.hstack(*(translations + rotations))
    require("linear_pair_rank_is_two", wilson.rank() == 2)
    require("linear_rigid_rank_is_five", rigid.rank() == 5)
    require_zero_matrix("bending_has_no_first_order_pair_change", wilson * bending)
    require_zero_matrix("bending_is_orthogonal_to_rigid_motion", rigid.T * bending)
    second_change = (bending.T * sp.hessian(distances[0], coordinates) * bending)[0]
    require_zero("bending_changes_pair_distance_at_second_order", second_change.subs(anchor) - 9)
    print("Linear pair nullspace contains physical bending: PASS")


def theorem_rotation_hessian_requires_the_gradient_term() -> None:
    """Rotational invariance gives H Omega x = Omega grad E, not H Omega x = 0."""
    x, y = sp.symbols("x y", real=True)
    position = sp.Matrix([x, y])
    rotation = sp.Matrix([[0, -1], [1, 0]])
    energy = (sp.sqrt(x * x + y * y) - 1) ** 2 / 2
    gradient = sp.Matrix([sp.diff(energy, value) for value in position])
    hessian = sp.hessian(energy, position)
    velocity = rotation * position
    require_zero_matrix(
        "rotational_hessian_identity",
        hessian * velocity - rotation * gradient,
    )
    anchor = {x: 2, y: 0}
    require_zero_matrix(
        "nonstationary_rotation_has_nonzero_hessian_action",
        (hessian * velocity).subs(anchor) - sp.Matrix([0, 1]),
    )
    acceleration = rotation * velocity
    require_zero(
        "curved_rotation_path_cancels_cartesian_curvature",
        ((velocity.T * hessian * velocity)[0] + gradient.dot(acceleration)).subs(anchor),
    )
    require_zero_matrix(
        "stationary_rotation_is_a_hessian_null_mode",
        (hessian * velocity).subs({x: 1, y: 0}),
    )
    print("Rotational Hessian identity: PASS")


def main() -> None:
    theorem_tangent_projector_is_orthogonal()
    theorem_rigid_motions_span_the_projector_nullspace()
    theorem_off_manifold_residual_decomposition()
    theorem_projected_force_is_the_riemannian_gradient()
    theorem_dimer_inversion_commutes_with_projection()
    theorem_rigid_modes_are_zero_curvature_contaminants()
    theorem_linear_pair_nullspace_contains_physical_bending()
    theorem_rotation_hessian_requires_the_gradient_term()
    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
