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

end VarianceSubset
