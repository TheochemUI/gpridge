import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic

open Matrix

noncomputable section

namespace ConditionalSubsetMean

variable {q n m a b : Type*} [Fintype n] [Fintype m] [Fintype a]

/-- Embedding the subset projection preserves the conditional mean expansion. -/
theorem expand_selected_projection
    (query : Matrix q n ℝ) (alpha : Matrix n b ℝ)
    (selection : Matrix m n ℝ) (projection : Matrix m a ℝ)
    (added : Matrix q a ℝ) (weights : Matrix a b ℝ) :
    query * (alpha - selection.transpose * (projection * weights)) +
        added * weights =
      query * alpha + (added - query * selection.transpose * projection) * weights := by
  simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
  abel

/-- Changing only the mean projection introduces its difference times the weights. -/
theorem mismatched_projection_error
    (mean : Matrix q b ℝ) (cross selected full : Matrix q a ℝ)
    (weights : Matrix a b ℝ) :
    (mean + (cross - full) * weights) -
        (mean + (cross - selected) * weights) =
      (selected - full) * weights := by
  simp only [Matrix.sub_mul]
  abel

end ConditionalSubsetMean
