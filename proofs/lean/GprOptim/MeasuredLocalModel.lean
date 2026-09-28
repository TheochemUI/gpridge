import Mathlib.Tactic

namespace GprOptim.MeasuredLocalModel

noncomputable def anchoredEnergy (a b c r energy gradient x : ℝ) : ℝ :=
  energy + ((a * x ^ 2 / 2 + b * x + c) -
    (a * r ^ 2 / 2 + b * r + c)) + (gradient - (a * r + b)) * (x - r)

theorem conservative_quadratic (a b c r energy gradient x : ℝ) :
    anchoredEnergy a b c r energy gradient x =
      energy + gradient * (x - r) + a * (x - r) ^ 2 / 2 := by
  unfold anchoredEnergy
  ring

theorem measured_reference_energy (a b c r energy gradient : ℝ) :
    anchoredEnergy a b c r energy gradient r = energy := by
  unfold anchoredEnergy
  ring

theorem gradient_change (a b r gradient x : ℝ) :
    gradient + ((a * x + b) - (a * r + b)) = gradient + a * (x - r) := by
  ring

theorem measured_newton_root (a b r gradient : ℝ) (ha : a ≠ 0) :
    gradient + ((a * (r - gradient / a) + b) - (a * r + b)) = 0 := by
  field_simp
  ring

/-- The error in an anchored gradient is the difference of correlated errors. -/
theorem gradient_error_square (reference trial : ℝ) :
    (trial - reference) ^ 2 = trial ^ 2 + reference ^ 2 - 2 * reference * trial := by
  ring

/-- Applying the difference to a covariance factor preserves nonnegativity. -/
theorem gradient_variance_factor (a b c : ℝ) :
    a ^ 2 + (b ^ 2 + c ^ 2) - 2 * a * b = (b - a) ^ 2 + c ^ 2 := by
  ring

theorem gradient_variance_nonnegative (a b c : ℝ) :
    0 ≤ a ^ 2 + (b ^ 2 + c ^ 2) - 2 * a * b := by
  rw [gradient_variance_factor]
  positivity

/-- Reusing the reference random variable makes its difference deterministic. -/
theorem coincident_gradient_variance (variance : ℝ) :
    variance + variance - 2 * variance = 0 := by
  ring

end GprOptim.MeasuredLocalModel
