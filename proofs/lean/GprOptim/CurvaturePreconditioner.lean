import Mathlib.Tactic

namespace GprOptim.CurvaturePreconditioner

variable {ι : Type*} [Fintype ι]

/-- Positive inverse spectral weights give a positive residual pairing.
    Orthogonal projection onto the residual's subspace preserves this pairing. -/
theorem positive_weighted_residual (weights residual : ι → ℝ) (lower : ℝ)
    (h_lower : 0 < lower) (h_weights : ∀ i, lower ≤ weights i)
    (h_residual : 0 < ∑ i, (residual i) ^ 2) :
    0 < ∑ i, weights i * (residual i) ^ 2 := by
  calc
    0 < lower * ∑ i, (residual i) ^ 2 := mul_pos h_lower h_residual
    _ = ∑ i, lower * (residual i) ^ 2 := by rw [Finset.mul_sum]
    _ ≤ ∑ i, weights i * (residual i) ^ 2 :=
      Finset.sum_le_sum fun i _ =>
        mul_le_mul_of_nonneg_right (h_weights i) (sq_nonneg (residual i))

theorem positive_pairing_has_nonzero_direction (residual direction : ι → ℝ)
    (h_pairing : 0 < ∑ i, residual i * direction i) :
    ∃ i, direction i ≠ 0 := by
  by_contra h_zero
  push_neg at h_zero
  simp [h_zero] at h_pairing

/-- A common nonzero prior scale cancels before its inverse is formed. -/
theorem relative_spectrum_units (scale magnitude largest : ℝ)
    (h_scale : scale ≠ 0) (h_largest : largest ≠ 0) :
    (scale * magnitude) / (scale * largest) = magnitude / largest := by
  field_simp <;> ring

end GprOptim.CurvaturePreconditioner
