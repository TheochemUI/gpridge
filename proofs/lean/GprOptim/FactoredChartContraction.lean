import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.Tactic

/-! Exact arithmetic for conditional chart gradients. The matrix identities
retain every observation channel and allow indefinite likelihood weights.
Floating point products require separate error bounds. -/

namespace GprOptim.FactoredChart

open Matrix BigOperators

noncomputable section

variable {a q n m k r : Type*}
variable [Fintype a] [Fintype q] [Fintype n] [Fintype m] [Fintype k] [Fintype r]

def frobenius (A B : Matrix n m ℝ) : ℝ := ∑ i, ∑ j, A i j * B i j

theorem frobenius_transpose (A B : Matrix n m ℝ) :
    frobenius Aᵀ Bᵀ = frobenius A B := by
  unfold frobenius
  exact Finset.sum_comm

theorem frobenius_mul_right (A : Matrix n k ℝ) (B : Matrix k m ℝ)
    (C : Matrix n m ℝ) :
    frobenius (A * B) C = frobenius A (C * Bᵀ) := by
  simp only [frobenius, Matrix.mul_apply, Matrix.transpose_apply,
    Finset.sum_mul, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro t _
  apply Finset.sum_congr rfl
  intro j _
  ring

theorem frobenius_mul_left (A : Matrix n k ℝ) (B : Matrix k m ℝ)
    (C : Matrix n m ℝ) :
    frobenius (A * B) C = frobenius B (Aᵀ * C) := by
  calc
    frobenius (A * B) C = frobenius (A * B)ᵀ Cᵀ :=
      (frobenius_transpose _ _).symm
    _ = frobenius (Bᵀ * Aᵀ) Cᵀ := by rw [Matrix.transpose_mul]
    _ = frobenius Bᵀ (Cᵀ * A) := by
      rw [frobenius_mul_right, Matrix.transpose_transpose]
    _ = frobenius Bᵀ (Aᵀ * C)ᵀ := by
      rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    _ = frobenius B (Aᵀ * C) := frobenius_transpose _ _

/-- The conditional adjoint is contracted through thin factors. Q may be
indefinite; the identity does not take a square root of Q. -/
theorem conditional_adjoint (T : Matrix n q ℝ) (Q : Matrix q q ℝ)
    (D : Matrix n n ℝ) :
    frobenius (T * Q * Tᵀ) D = frobenius Q (Tᵀ * D * T) := by
  rw [frobenius_mul_right, Matrix.transpose_transpose, frobenius_mul_left,
    Matrix.mul_assoc]

theorem frobenius_add (A B C : Matrix n m ℝ) :
    frobenius (A + B) C = frobenius A C + frobenius B C := by
  simp [frobenius, add_mul, Finset.sum_add_distrib]

theorem frobenius_smul (s : ℝ) (A B : Matrix n m ℝ) :
    frobenius (s • A) B = s * frobenius A B := by
  simp [frobenius, Finset.mul_sum, mul_assoc]

/-- Symmetrizing the likelihood weight preserves its contraction with a
symmetric covariance derivative, without assuming positive definiteness. -/
theorem symmetrized_weight (Q D : Matrix q q ℝ) (hD : Dᵀ = D) :
    frobenius ((1 / 2 : ℝ) • (Q + Qᵀ)) D = frobenius Q D := by
  have h : frobenius Qᵀ D = frobenius Q D := by
    nth_rw 1 [← hD]
    exact frobenius_transpose Q D
  rw [frobenius_smul, frobenius_add, h]
  ring

def observationLift [DecidableEq q] (W : Matrix a q ℝ) : Matrix (a ⊕ q) q ℝ :=
  Matrix.fromRows (-W) 1

/-- W is the solved anchor-query covariance. This is the differential of
the Schur covariance when the fixed anchor noise has zero derivative. -/
theorem schur_differential [DecidableEq q] (W dB : Matrix a q ℝ)
    (dA : Matrix a a ℝ) (dD : Matrix q q ℝ) :
    (observationLift W)ᵀ * Matrix.fromBlocks dA dB dBᵀ dD * observationLift W =
      dD - dBᵀ * W - Wᵀ * dB + Wᵀ * dA * W := by
  simp only [observationLift, Matrix.transpose_fromRows,
    Matrix.fromCols_mul_fromBlocks, Matrix.fromCols_mul_fromRows,
    Matrix.transpose_neg, Matrix.transpose_one, Matrix.neg_mul,
    Matrix.mul_neg, Matrix.one_mul, Matrix.mul_one, Matrix.add_mul,
    Matrix.mul_add, neg_neg]
  abel

/-- Projecting factor gradients retains the full affine metric. -/
theorem metric_contraction (J : Matrix r n ℝ) (H : Matrix r m ℝ)
    (L : Matrix n k ℝ) (R : Matrix m k ℝ) :
    frobenius (L * Rᵀ) (Jᵀ * H) = frobenius (J * L) (H * R) := by
  rw [frobenius_mul_right, Matrix.transpose_transpose, Matrix.mul_assoc,
    ← frobenius_mul_left]

/-- The directional block has the same factor contraction as the metric
block, with a one-row chart Jacobian. -/
theorem directional_contraction (v : Matrix (Fin 1) n ℝ)
    (w : Matrix (Fin 1) m ℝ) (L : Matrix n k ℝ) (R : Matrix m k ℝ) :
    frobenius (L * Rᵀ) (vᵀ * w) = frobenius (v * L) (w * R) :=
  metric_contraction v w L R

/-- Energy and gradient channels remain distinct when anchor and query
rows are gathered from channel-major storage. -/
def channelMajor (c a q : Type*) : (c × (a ⊕ q)) ≃ ((c × a) ⊕ (c × q)) where
  toFun := fun x => match x.2 with
    | Sum.inl i => Sum.inl (x.1, i)
    | Sum.inr j => Sum.inr (x.1, j)
  invFun := fun x => match x with
    | Sum.inl i => (i.1, Sum.inl i.2)
    | Sum.inr j => (j.1, Sum.inr j.2)
  left_inv := by intro x; rcases x with ⟨c, a | q⟩ <;> rfl
  right_inv := by intro x; rcases x with ⟨c, a⟩ | ⟨c, q⟩ <;> rfl

theorem channel_major_sum {c : Type*} [Fintype c]
    (f : c × (a ⊕ q) → ℝ) :
    (∑ i, f i) = ∑ j, f ((channelMajor c a q).symm j) := by
  simp [Fintype.sum_prod_type, Fintype.sum_sum_type, Finset.sum_add_distrib,
    channelMajor]

/-- Every geometry contributes once, including partitions with idle ranks. -/
theorem owned_row_sum {p : Type*} [Fintype p] [DecidableEq p]
    (owner : n → p) (value : n → ℝ) :
    (∑ rank, ∑ row, if owner row = rank then value row else 0) = ∑ row, value row := by
  rw [Finset.sum_comm]
  simp

/-- Absolute error budgets survive cancellation; no lower bound on the
exact contraction is required. Product and projection errors enter here. -/
theorem contraction_error_bound (computed exact bound : n → ℝ)
    (h : ∀ i, |computed i - exact i| ≤ bound i) :
    |(∑ i, computed i) - ∑ i, exact i| ≤ ∑ i, bound i := by
  rw [← Finset.sum_sub_distrib]
  exact le_trans (Finset.abs_sum_le_sum_abs _ _)
    (Finset.sum_le_sum fun i _ => h i)

end
end GprOptim.FactoredChart
