import Mathlib.Tactic

namespace GprOptim.RestrictedPrfo

/-- A scaled augmented eigenpair yields the regular partition equation. -/
theorem augmented_partition (b g c s mu : ℝ)
    (first : (b - mu) * s + g = 0)
    (last : mu = c ^ 2 * g * s) :
    b * s + g - c ^ 2 * g * s ^ 2 = 0 := by
  rw [last] at first
  nlinarith [first]

/-- A common radial contraction cannot retain both partition equations
    unless the unscaled component magnitudes coincide. -/
theorem clipping_loses_shared_scaling (k alpha u v : ℝ)
    (contracted : k ≠ 1) (different : u ^ 2 ≠ v ^ 2) :
    ¬ (((k - alpha * k ^ 2) * u ^ 2 + (1 - k) = 0) ∧
       ((k - alpha * k ^ 2) * v ^ 2 + (1 - k) = 0)) := by
  rintro ⟨hu, hv⟩
  have product : (k - alpha * k ^ 2) * (u ^ 2 - v ^ 2) = 0 := by
    linear_combination hu - hv
  have coefficient : k - alpha * k ^ 2 = 0 :=
    (mul_eq_zero.mp product).resolve_right (sub_ne_zero.mpr different)
  rw [coefficient, zero_mul, zero_add] at hu
  exact contracted (by linarith [hu])

/-- An exact two-mode regular restricted partition lies on its sphere. -/
theorem regular_boundary_witness :
    ((-7 / 15 : ℝ) - 2 * (3 / 5)) * (3 / 5) + 1 = 0 ∧
    ((-7 / 20 : ℝ) - 2 * (-4 / 5)) * (-4 / 5) + 1 = 0 ∧
    (3 / 5 : ℝ) ^ 2 + (-4 / 5) ^ 2 = 1 := by
  norm_num

end GprOptim.RestrictedPrfo
