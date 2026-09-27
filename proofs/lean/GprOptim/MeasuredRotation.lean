import Mathlib.Tactic

/-! Exact identities for a quadratic rotation plane and a linear physical
projection. They do not assert convergence for a nonquadratic oracle. -/

namespace GprOptim.MeasuredRotation

def planeForce (a b c cosine sine : ℝ) : ℝ :=
  (a - c) * sine - 2 * b * cosine

theorem offDiagonal_from_force (a b c : ℝ) :
    -planeForce a b c 1 0 / 2 = b := by
  unfold planeForce
  ring

theorem diagonalDifference_from_forces (a b c cosine sine : ℝ)
    (nondegenerate : sine ≠ 0) :
    (planeForce a b c cosine sine - planeForce a b c 1 0 * cosine) / sine =
      a - c := by
  unfold planeForce
  field_simp
  <;> ring

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

def residual (physical : V →ₗ[ℝ] V) (axis action : V) (curvature : ℝ) : V :=
  physical (action - curvature • axis)

theorem rigid_error_cancels (physical : V →ₗ[ℝ] V)
    (axis action noise : V) (curvature : ℝ) (rigid : physical noise = 0) :
    residual physical axis (action + noise) curvature =
      residual physical axis action curvature := by
  simp [residual, map_sub, map_add, rigid]

theorem physical_axis_preserves_curvature (physical : V →ₗ[ℝ] V)
    (axis action : V) (curvature : ℝ) (in_space : physical axis = axis) :
    residual physical axis action curvature = physical action - curvature • axis := by
  simp [residual, map_sub, map_smul, in_space]

end GprOptim.MeasuredRotation
