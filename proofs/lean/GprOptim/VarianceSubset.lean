import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic

open Matrix

noncomputable section

namespace VarianceSubset

variable {n m : Type*} [DecidableEq n] [DecidableEq m]

/-- Selecting observation channels retains their full-model diagonal noise. -/
theorem principal_regularization (K : Matrix n n ℝ) (noise : n → ℝ)
    (index : m → n) (hinj : Function.Injective index) :
    (K + diagonal noise).submatrix index index =
      K.submatrix index index + diagonal (noise ∘ index) := by
  ext i j
  by_cases h : i = j
  · subst j
    simp [Matrix.submatrix, Matrix.diagonal, Function.comp_def]
  · have hij : index i ≠ index j := fun heq => h (hinj heq)
    simp [Matrix.submatrix, Matrix.diagonal, Function.comp_def, h, hij]

/-- Removing noise before changing the signal nugget preserves noise itself. -/
theorem recover_full_nugget (signal noise localNugget fullNugget jitter : ℝ)
    (h : 1 + localNugget ≠ 0) :
    (1 + localNugget) * signal + noise +
        (fullNugget - localNugget) *
          (((1 + localNugget) * signal + noise - noise) / (1 + localNugget)) +
        jitter =
      (1 + fullNugget) * signal + noise + jitter := by
  field_simp
  <;> ring

/-- A covariance solve factors the quadratic form into a Gram product. -/
theorem factored_quadratic [Fintype n] (W : Matrix n n ℝ) (B : Matrix n m ℝ) :
    (W * B).transpose * (W * B) = B.transpose * (W.transpose * W) * B := by
  simp only [Matrix.transpose_mul, Matrix.mul_assoc]

/-- A scalar observation functional needs one triangular right-hand side.
W denotes the fixed inverse lower factor; this is a real-arithmetic identity. -/
theorem contract_before_solve [Fintype n] [Fintype m]
    (W : Matrix n n ℝ) (B : Matrix n m ℝ) (weights : Matrix m Unit ℝ) :
    (W * B) * weights = W * (B * weights) := by
  exact Matrix.mul_assoc W B weights

/-- The rectangular correction reuses the query's whitening in its action. -/
theorem shared_forward_solve {p : Type*} [Fintype n] (W : Matrix n n ℝ)
    (A : Matrix n m ℝ) (B : Matrix n p ℝ) :
    (W.transpose * (W * A)).transpose * B =
      (W * A).transpose * (W * B) := by
  simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]

/-- Marginal reductions retain precisely the squared norm of each column. -/
theorem gram_diagonal [Fintype n] (B : Matrix n m ℝ) (i : m) :
    (B.transpose * B) i i = ∑ j, (B j i) ^ 2 := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, pow_two]

end VarianceSubset
