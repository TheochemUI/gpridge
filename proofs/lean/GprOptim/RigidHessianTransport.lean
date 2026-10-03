import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace GprOptim.RigidHessianTransport

-- A radial polynomial has Hessian k I + 2 r r^T and gradient k r.
-- Each cyclic component gives H (omega cross r) = omega cross gradient.
theorem radial_rotation_action
    (k x y z a b c : ℝ) :
    (k + 2 * x ^ 2) * (b * z - c * y) +
      2 * x * y * (c * x - a * z) +
      2 * x * z * (a * y - b * x) = k * (b * z - c * y) := by
  ring

theorem linear_action_completion
    (h00 h01 h10 h11 p0 p1 q0 q1 a b : ℝ) :
    (h00 * (a * p0 + b * q0) + h01 * (a * p1 + b * q1),
     h10 * (a * p0 + b * q0) + h11 * (a * p1 + b * q1)) =
    (a * (h00 * p0 + h01 * p1) + b * (h00 * q0 + h01 * q1),
     a * (h10 * p0 + h11 * p1) + b * (h10 * q0 + h11 * q1)) := by
  congr 1 <;> ring

end GprOptim.RigidHessianTransport
