import Mathlib.Data.Matrix.Block
import Mathlib.Tactic

set_option autoImplicit false

open Matrix

namespace AppendedPrecision

variable {m k : Type*} [Fintype m] [Fintype k]

/-- The precision of a block triangular inverse preserves the old term and
adds a positive semidefinite Gram matrix. -/
theorem bordered_precision (W : Matrix m m ℝ) (Z : Matrix k m ℝ)
    (T : Matrix k k ℝ) :
    (fromBlocks W 0 Z T)ᵀ * fromBlocks W 0 Z T =
      fromBlocks (Wᵀ * W + Zᵀ * Z) (Zᵀ * T)
        (Tᵀ * Z) (Tᵀ * T) := by
  simp [fromBlocks_transpose, fromBlocks_multiply]

/-- Each leading inverse diagonal receives the squared column norm of the
new rows of the inverse factor. -/
theorem diagonal_increment (W : Matrix m m ℝ) (Z : Matrix k m ℝ) (i : m) :
    (Wᵀ * W + Zᵀ * Z) i i =
      (Wᵀ * W) i i + ∑ j, (Z j i)^2 := by
  simp [Matrix.mul_apply, pow_two]

/-- The thin precision columns recover the correction through a Schur solve. -/
theorem thin_columns_recover (Z : Matrix k m ℝ) (T S : Matrix k k ℝ)
    [DecidableEq k] (h : T * S = 1) :
    (Zᵀ * T) * S = Zᵀ := by
  rw [Matrix.mul_assoc, h, Matrix.mul_one]

end AppendedPrecision
