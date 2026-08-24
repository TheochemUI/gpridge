/-
  Which entries a block similarity is allowed to leave alone.

  Stage one of the two-stage symmetric eigenreduction repeatedly forms
  A <- Qᵀ A Q, where Q is the identity outside an index set S (the rows
  strictly below the band).  The implementation question is which entries
  such a step may skip.  Skipping too many leaves part of the matrix
  untransformed, and because a similarity is what preserves the spectrum,
  the eigenvalues that come out are then not the eigenvalues that went in.

  Three facts settle it:

    outside_unchanged   an entry with neither index in S is fixed, so the
                        update may be confined to rows or columns meeting S;
    off_column_left_only  a column outside S feels the left factor only;
    skip_sound_of_zero  and it may be skipped exactly when it already
                        vanishes on S.

  The last one is the whole content of the panel loop's lower bound.
  Columns to the left of the current panel were zeroed on S by earlier
  panels, so skip_sound_of_zero applies to them.  Columns between the
  panel and the band start were not, so it does not, and
  column_changes_without_zero exhibits a case where the entry moves.
-/

import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Notation
import Mathlib.Tactic

noncomputable section

namespace GprOptim.TwoStage

open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- `Q` is the identity outside `S`: every row and every column indexed
outside `S` is the corresponding standard basis vector.  A block
reflector `I ⊕ H` placed on `S` satisfies this. -/
structure ActsOn (Q : Matrix n n ℝ) (S : Finset n) : Prop where
  off_row : ∀ i k, i ∉ S → Q i k = if i = k then 1 else 0
  off_col : ∀ i k, k ∉ S → Q i k = if i = k then 1 else 0

/-- Right-multiplying by `Q` fixes the columns outside `S`. -/
theorem mul_right_off {Q : Matrix n n ℝ} {S : Finset n} (h : ActsOn Q S)
    (A : Matrix n n ℝ) {i k : n} (hk : k ∉ S) : (A * Q) i k = A i k := by
  classical
  rw [Matrix.mul_apply]
  rw [Finset.sum_eq_single k]
  · rw [h.off_col k k hk, if_pos rfl, mul_one]
  · intro b _ hb
    rw [h.off_col b k hk, if_neg hb, mul_zero]
  · intro hk'
    exact absurd (Finset.mem_univ k) hk'

/-- Left-multiplying by `Qᵀ` fixes the rows outside `S`. -/
theorem transpose_mul_left_off {Q : Matrix n n ℝ} {S : Finset n}
    (h : ActsOn Q S) (B : Matrix n n ℝ) {i k : n} (hi : i ∉ S) :
    (Qᵀ * B) i k = B i k := by
  classical
  rw [Matrix.mul_apply]
  rw [Finset.sum_eq_single i]
  · rw [Matrix.transpose_apply, h.off_col i i hi, if_pos rfl, one_mul]
  · intro b _ hb
    rw [Matrix.transpose_apply, h.off_col b i hi, if_neg hb, zero_mul]
  · intro hi'
    exact absurd (Finset.mem_univ i) hi'

/-- An entry with neither index in `S` survives the similarity untouched.
This is what licenses confining the update to rows or columns meeting `S`. -/
theorem outside_unchanged {Q : Matrix n n ℝ} {S : Finset n} (h : ActsOn Q S)
    (A : Matrix n n ℝ) {i k : n} (hi : i ∉ S) (hk : k ∉ S) :
    (Qᵀ * A * Q) i k = A i k := by
  rw [mul_right_off h _ hk, transpose_mul_left_off h _ hi]

/-- A column outside `S` sees the left factor and nothing else.  So such a
column still needs the left application: it is not exempt merely because
its index lies outside `S`. -/
theorem off_column_left_only {Q : Matrix n n ℝ} {S : Finset n}
    (h : ActsOn Q S) (A : Matrix n n ℝ) {i k : n} (hk : k ∉ S) :
    (Qᵀ * A * Q) i k = (Qᵀ * A) i k :=
  mul_right_off h _ hk

/-- A column outside `S` may be skipped exactly when it already vanishes on
`S`.  This is the panel loop's justification for starting at the current
panel rather than at column zero: earlier panels zeroed those columns on
the rows the present reflector touches. -/
theorem skip_sound_of_zero {Q : Matrix n n ℝ} {S : Finset n}
    (h : ActsOn Q S) (A : Matrix n n ℝ) {i k : n}
    (hk : k ∉ S) (hzero : ∀ p ∈ S, A p k = 0) :
    (Qᵀ * A * Q) i k = A i k := by
  classical
  by_cases hi : i ∈ S
  · rw [off_column_left_only h A hk, Matrix.mul_apply, hzero i hi]
    refine Finset.sum_eq_zero ?_
    intro p _
    by_cases hp : p ∈ S
    · rw [hzero p hp, mul_zero]
    · have hpi : p ≠ i := fun hpi => hp (hpi ▸ hi)
      rw [Matrix.transpose_apply, h.off_row p i hp, if_neg hpi, zero_mul]
  · exact outside_unchanged h A hi hk

/-- Without that hypothesis the entry does move, so a column between the
panel and the band start cannot be skipped.  Swapping the last two indices
is a similarity acting on `S = {1, 2}`; it carries the entry at `(1, 0)`
to the entry that sat at `(2, 0)`, and column `0` lies outside `S`. -/
theorem column_changes_without_zero :
    letI Q : Matrix (Fin 3) (Fin 3) ℝ := !![1, 0, 0; 0, 0, 1; 0, 1, 0]
    letI A : Matrix (Fin 3) (Fin 3) ℝ := !![0, 1, 0; 1, 0, 0; 0, 0, 0]
    (Qᵀ * A * Q) 1 0 ≠ A 1 0 := by
  norm_num [Matrix.mul_apply, Fin.sum_univ_succ]

end GprOptim.TwoStage
