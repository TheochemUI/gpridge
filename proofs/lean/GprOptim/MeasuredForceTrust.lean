import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Tactic

set_option autoImplicit false

namespace MeasuredForceTrust

/-- The force-model error is the error in the change from its measured anchor. -/
theorem anchored_error {E : Type*} [AddCommGroup E] (g dg dp : E) :
    (g + dg) - (g + dp) = dg - dp := by
  abel

/-- At a model root the true residual is exactly the force-change error. -/
theorem root_residual_bound {E : Type*} [NormedAddCommGroup E]
    (g dg dp : E) (tau : ℝ) (root : g + dp = 0)
    (resolution : ‖dg - dp‖ ≤ max ‖g‖ tau) :
    ‖g + dg‖ ≤ max ‖g‖ tau := by
  have identity := anchored_error g dg dp
  rw [root, sub_zero] at identity
  rw [identity]
  exact resolution

/-- Above the stopping tolerance the physical bound prevents force growth. -/
theorem nonexpansion {E : Type*} [NormedAddCommGroup E]
    (g dg dp : E) (tau : ℝ) (root : g + dp = 0)
    (outside : tau ≤ ‖g‖)
    (resolution : ‖dg - dp‖ ≤ max ‖g‖ tau) :
    ‖g + dg‖ ≤ ‖g‖ := by
  simpa [max_eq_left outside] using
    root_residual_bound g dg dp tau root resolution

/-- Opposite measured and predicted merit changes contradict a descent model. -/
theorem contradicted_descent (reference predicted measured : ℝ)
    (hp : 0 ≤ predicted) (hdescent : predicted < reference)
    (hascent : reference < measured) :
    0 < reference ^ 2 - predicted ^ 2 ∧
      reference ^ 2 - measured ^ 2 < 0 := by
  constructor
  · nlinarith [mul_pos (sub_pos.mpr hdescent)
      (show 0 < reference + predicted by linarith)]
  · nlinarith [mul_pos (sub_pos.mpr hascent)
      (show 0 < measured + reference by linarith)]

end MeasuredForceTrust
