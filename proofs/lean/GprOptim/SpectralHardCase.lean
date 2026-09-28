import Mathlib.Tactic

namespace GprOptim.SpectralHardCase

/-- Selected curvature is reversed; measured transverse curvature stays negative. -/
noncomputable def model (x y z : ℝ) : ℝ :=
  3 / 5 * x - z + x ^ 2 - y ^ 2 / 2 + 2 * z ^ 2

theorem gap_identity (x y z : ℝ) :
    model x y z + 33 / 50 =
      3 / 2 * (x + 1 / 5) ^ 2 + 5 / 2 * (z - 1 / 5) ^ 2 +
      (1 - x ^ 2 - y ^ 2 - z ^ 2) / 2 := by
  unfold model
  ring

/-- Every feasible point has a model value at least that of the boundary step. -/
theorem global_minimum (x y z : ℝ)
    (feasible : x ^ 2 + y ^ 2 + z ^ 2 ≤ 1) :
    -(33 / 50 : ℝ) ≤ model x y z := by
  have hx := sq_nonneg (x + (1 / 5 : ℝ))
  have hz := sq_nonneg (z - (1 / 5 : ℝ))
  have gap := gap_identity x y z
  nlinarith

theorem boundary_attains_minimum (y : ℝ) (hy : y ^ 2 = 23 / 25) :
    (-1 / 5 : ℝ) ^ 2 + y ^ 2 + (1 / 5 : ℝ) ^ 2 = 1 ∧
      model (-1 / 5) y (1 / 5) = -(33 / 50 : ℝ) := by
  constructor
  · nlinarith
  · unfold model
    nlinarith

theorem interior_is_not_minimal :
    -(33 / 50 : ℝ) < model (-1 / 5) 0 (1 / 5) := by
  norm_num [model]

end GprOptim.SpectralHardCase
