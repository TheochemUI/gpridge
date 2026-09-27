import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

open Matrix

noncomputable section

namespace ObservationReduction

variable {a q c t : Type*} [Fintype a] [Fintype c] [Fintype t]

/-- Each posterior entry uses one residual entry and one whitened dot product. -/
theorem conditional_entry (B R : Matrix q q ℝ) (W : Matrix a q ℝ) (i j : q) :
    (B + R - W.transpose * W) i j =
      B i j + R i j - ∑ k, W k i * W k j := by
  simp [Matrix.mul_apply]

/-- The target trace needs only self entries of each covariance component. -/
theorem conditional_trace [Fintype q] (B R : Matrix q q ℝ) (W : Matrix a q ℝ) :
    (B + R - W.transpose * W).trace =
      ∑ i, (B i i + R i i - ∑ k, (W k i) ^ 2) := by
  simp [Matrix.trace, Matrix.diag, Matrix.mul_apply, pow_two]

/-- Integrated reduction depends only on the candidate precision and cross
covariance, without any covariance between distinct target channels. -/
theorem reduction_from_cross (X : Matrix t c ℝ) (P : Matrix c c ℝ) :
    (X * P * X.transpose).trace =
      ∑ i, ∑ j, (∑ k, X i k * P k j) * X i j := by
  simp [Matrix.trace, Matrix.diag, Matrix.mul_apply]

end ObservationReduction
