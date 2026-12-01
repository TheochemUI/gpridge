import Mathlib.Data.Matrix.Block
import Mathlib.Tactic

open Matrix

noncomputable section

namespace CholeskyBorder

variable {m k : Type*} [Fintype m] [Fintype k]

/-- Extending a lower factor preserves its leading covariance exactly. -/
theorem block_factor (L : Matrix m m ℝ) (V : Matrix k m ℝ)
    (S : Matrix k k ℝ) :
    fromBlocks L 0 V S * (fromBlocks L 0 V S).transpose =
      fromBlocks (L * L.transpose) (L * V.transpose)
        (V * L.transpose) (V * V.transpose + S * S.transpose) := by
  simp [fromBlocks_transpose, fromBlocks_multiply]

/-- The triangular border solve and the Schur factor determine the full
covariance without factorizing the leading block again. -/
theorem schur_extension (A L : Matrix m m ℝ) (B : Matrix m k ℝ)
    (D S : Matrix k k ℝ) (V : Matrix k m ℝ)
    (leading : L * L.transpose = A) (border : L * V.transpose = B)
    (schur : S * S.transpose = D - V * V.transpose) :
    fromBlocks L 0 V S * (fromBlocks L 0 V S).transpose =
      fromBlocks A B B.transpose D := by
  have border_transpose : V * L.transpose = B.transpose := by
    rw [← border, Matrix.transpose_mul, Matrix.transpose_transpose]
  rw [block_factor, leading, border, border_transpose, schur]
  have trailing : V * V.transpose + (D - V * V.transpose) = D := by abel
  rw [trailing]

end CholeskyBorder
