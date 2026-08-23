/-
  GP posterior: matrix-form correctness

  The statements the solver relies on, in the matrix form the code
  computes, over mathlib's PosDef/Schur machinery.  The joint-PSD
  hypothesis is exactly "k is a positive-semidefinite kernel"
  instantiated at the training and test sites; nothing is axiomatized.

  - the noisy Gram K + sigma^2 I is positive definite (so the solve is
    well posed for any PSD kernel and any positive nugget);
  - the posterior covariance is the Schur complement of the noisy
    block, hence positive semidefinite: predicted variances are
    nonnegative;
  - posterior variance never exceeds prior variance (conditioning
    cannot inflate uncertainty);
  - the posterior mean is linear in the observations;
  - the noiseless posterior mean interpolates the training data.
-/

import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Real.StarOrdered
import Mathlib.Tactic

open Matrix

noncomputable section

variable {t s : Type*} [Fintype t] [Fintype s] [DecidableEq t] [DecidableEq s]

/-- Training Gram with the likelihood nugget: `K + sigma^2 I`. -/
def noisyGram (Ktt : Matrix t t ℝ) (σ2 : ℝ) : Matrix t t ℝ :=
  Ktt + σ2 • (1 : Matrix t t ℝ)

/-- Posterior mean at the test sites: `Kts^T (K + sigma^2 I)^{-1} y`. -/
def posteriorMean (Ktt : Matrix t t ℝ) (Kts : Matrix t s ℝ) (σ2 : ℝ)
    (y : t → ℝ) : s → ℝ :=
  Ktsᴴ *ᵥ ((noisyGram Ktt σ2)⁻¹ *ᵥ y)

/-- Posterior covariance at the test sites:
`Kss - Kts^T (K + sigma^2 I)^{-1} Kts`. -/
def posteriorCov (Ktt : Matrix t t ℝ) (Kts : Matrix t s ℝ)
    (Kss : Matrix s s ℝ) (σ2 : ℝ) : Matrix s s ℝ :=
  Kss - Ktsᴴ * (noisyGram Ktt σ2)⁻¹ * Kts

/-- A nonnegative multiple of the identity is positive semidefinite. -/
lemma posSemidef_smul_one {σ2 : ℝ} (hσ : 0 ≤ σ2) :
    ((σ2 • (1 : Matrix t t ℝ))).PosSemidef := by
  rw [Matrix.smul_one_eq_diagonal]
  exact Matrix.PosSemidef.diagonal (fun _ => hσ)

/-- The noisy Gram is positive definite for any PSD kernel block and
any strictly positive nugget. -/
theorem noisyGram_posDef {Ktt : Matrix t t ℝ} (hK : Ktt.PosSemidef)
    {σ2 : ℝ} (hσ : 0 < σ2) : (noisyGram Ktt σ2).PosDef := by
  unfold noisyGram
  rw [add_comm]
  have h1 : ((σ2 • (1 : Matrix t t ℝ))).PosDef := by
    rw [Matrix.smul_one_eq_diagonal]
    exact Matrix.PosDef.diagonal (fun _ => hσ)
  exact h1.add_posSemidef hK

/-- Diagonal entries of a PSD matrix are nonnegative. -/
theorem Matrix.PosSemidef.diag_nonneg {M : Matrix s s ℝ}
    (hM : M.PosSemidef) (i : s) : 0 ≤ M i i := by
  have h := hM.2 (Pi.single i 1)
  have hexp :
      star (Pi.single i (1 : ℝ)) ⬝ᵥ (M *ᵥ Pi.single i 1) = M i i := by
    simp [dotProduct, Matrix.mulVec, Pi.single_apply, Finset.sum_ite_eq',
      mul_ite, ite_mul]
  rwa [hexp] at h

/-- The top-left corner embedding of a PSD matrix into a block matrix
is PSD: the quadratic form only sees the first block. -/
lemma posSemidef_fromBlocks_corner {M : Matrix t t ℝ} (hM : M.PosSemidef) :
    (Matrix.fromBlocks M 0 0 (0 : Matrix s s ℝ)).PosSemidef := by
  constructor
  · rw [Matrix.isHermitian_fromBlocks_iff]
    refine ⟨hM.1, ?_, ?_, Matrix.isHermitian_zero⟩ <;> simp
  · intro x
    rw [Matrix.fromBlocks_mulVec]
    have hsx : star x =
        Sum.elim (star (x ∘ Sum.inl)) (star (x ∘ Sum.inr)) := by
      funext i; cases i <;> rfl
    rw [hsx]
    simp only [Matrix.zero_mulVec, add_zero, Matrix.mulVec_zero, zero_add,
      sum_elim_dotProduct_sum_elim, dotProduct_zero]
    simpa using hM.2 (x ∘ Sum.inl)

/-- The posterior covariance is positive semidefinite whenever the
joint prior covariance over (train, test) is PSD and the nugget is
positive.  It is exactly the Schur complement of the noisy training
block. -/
theorem posteriorCov_posSemidef {Ktt : Matrix t t ℝ} {Kts : Matrix t s ℝ}
    {Kss : Matrix s s ℝ}
    (hJoint : (Matrix.fromBlocks Ktt Kts Ktsᴴ Kss).PosSemidef)
    {σ2 : ℝ} (hσ : 0 < σ2) :
    (posteriorCov Ktt Kts Kss σ2).PosSemidef := by
  have hKtt : Ktt.PosSemidef := by
    have hsub := hJoint.submatrix (Sum.inl : t → t ⊕ s)
    have heq :
        (Matrix.fromBlocks Ktt Kts Ktsᴴ Kss).submatrix Sum.inl Sum.inl =
          Ktt := by
      ext i j; simp [Matrix.submatrix_apply]
    rwa [heq] at hsub
  have hnoisy : (noisyGram Ktt σ2).PosDef := noisyGram_posDef hKtt hσ
  have hblock :
      (Matrix.fromBlocks (noisyGram Ktt σ2) Kts Ktsᴴ Kss).PosSemidef := by
    have hsum :
        Matrix.fromBlocks Ktt Kts Ktsᴴ Kss +
            Matrix.fromBlocks (σ2 • (1 : Matrix t t ℝ)) 0 0 0 =
          Matrix.fromBlocks (noisyGram Ktt σ2) Kts Ktsᴴ Kss := by
      rw [Matrix.fromBlocks_add]
      simp [noisyGram]
    rw [← hsum]
    exact hJoint.add (posSemidef_fromBlocks_corner (posSemidef_smul_one hσ.le))
  haveI : Invertible (noisyGram Ktt σ2) :=
    (noisyGram Ktt σ2).invertibleOfIsUnitDet
      (isUnit_iff_ne_zero.mpr hnoisy.det_pos.ne')
  have hschur :=
    (Matrix.PosSemidef.fromBlocks₁₁ (A := noisyGram Ktt σ2) Kts Kss
      hnoisy).mp hblock
  simpa [posteriorCov] using hschur

/-- Predicted variances are nonnegative. -/
theorem posterior_variance_nonneg {Ktt : Matrix t t ℝ} {Kts : Matrix t s ℝ}
    {Kss : Matrix s s ℝ}
    (hJoint : (Matrix.fromBlocks Ktt Kts Ktsᴴ Kss).PosSemidef)
    {σ2 : ℝ} (hσ : 0 < σ2) (i : s) :
    0 ≤ posteriorCov Ktt Kts Kss σ2 i i :=
  (posteriorCov_posSemidef hJoint hσ).diag_nonneg i

/-- Conditioning never inflates uncertainty: the posterior variance at
any test site is at most the prior variance there. -/
theorem posterior_variance_le_prior {Ktt : Matrix t t ℝ}
    {Kts : Matrix t s ℝ} {Kss : Matrix s s ℝ} (hKtt : Ktt.PosSemidef)
    {σ2 : ℝ} (hσ : 0 < σ2) (i : s) :
    posteriorCov Ktt Kts Kss σ2 i i ≤ Kss i i := by
  have hinv : ((noisyGram Ktt σ2)⁻¹).PosSemidef :=
    ((noisyGram_posDef hKtt hσ).inv).posSemidef
  have hquad : (Ktsᴴ * (noisyGram Ktt σ2)⁻¹ * Kts).PosSemidef :=
    hinv.conjTranspose_mul_mul_same Kts
  have hd := hquad.diag_nonneg i
  simp only [posteriorCov, Matrix.sub_apply]
  linarith

/-- The posterior mean is linear in the observation vector. -/
theorem posteriorMean_linear (Ktt : Matrix t t ℝ) (Kts : Matrix t s ℝ)
    (σ2 : ℝ) (a b : ℝ) (y z : t → ℝ) :
    posteriorMean Ktt Kts σ2 (a • y + b • z) =
      a • posteriorMean Ktt Kts σ2 y + b • posteriorMean Ktt Kts σ2 z := by
  unfold posteriorMean
  simp [Matrix.mulVec_add, Matrix.mulVec_smul]

/-- Noiseless interpolation: with an invertible (PosDef) training Gram
the posterior mean at the training sites reproduces the data exactly. -/
theorem posterior_interpolates {Ktt : Matrix t t ℝ} (hK : Ktt.PosDef)
    (y : t → ℝ) : Ktt *ᵥ (Ktt⁻¹ *ᵥ y) = y := by
  have hdet : IsUnit Ktt.det := isUnit_iff_ne_zero.mpr (ne_of_gt hK.det_pos)
  rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hdet, Matrix.one_mulVec]

end
