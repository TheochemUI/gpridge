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

end GprOptim.MeasuredLocalModel
