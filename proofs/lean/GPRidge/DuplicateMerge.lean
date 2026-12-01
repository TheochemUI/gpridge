/-
  Weighted duplicate merge is the exact GP

  Session.h's appendObservation merges coincident training rows as a
  count-weighted running mean and tracks training_multiplicity.  This
  file proves the model fact behind that code: m repeated noisy
  observations of one site, each with likelihood variance sigma^2,
  yield exactly the posterior of a single merged observation -- the
  sample mean -- carrying likelihood variance sigma^2 / m.  Merging is
  not an approximation; the sample mean is a sufficient statistic for
  coincident rows.

  Setting: one training site x0 with prior variance k0 = k(x0, x0),
  one test site with cross covariance k1 = k(x*, x0) and prior
  variance kss.  The full system's Gram over Fin m is the rank-one
  all-k0 matrix plus the sigma^2 nugget.
-/

import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Real.StarOrdered
import Mathlib.Tactic

open Matrix BigOperators

noncomputable section

variable {m : ℕ}

/-- Constant vector over the duplicate rows. -/
def constVec (m : ℕ) (c : ℝ) : Fin m → ℝ := fun _ => c

/-- All-`k0` matrix over the duplicate rows. -/
def constMat (m : ℕ) (k0 : ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  Matrix.of fun _ _ => k0

/-- Gram matrix of m coincident rows with nugget:
`k0` everywhere plus `sigma^2` on the diagonal. -/
def dupGram (m : ℕ) (k0 σ2 : ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  constMat m k0 + σ2 • (1 : Matrix (Fin m) (Fin m) ℝ)

lemma dupGram_symm (k0 σ2 : ℝ) : (dupGram m k0 σ2)ᵀ = dupGram m k0 σ2 := by
  ext i j
  simp [dupGram, constMat, Matrix.one_apply, eq_comm]

/-- The constant vector `c` is mapped to the constant
`(m * k0 + sigma^2) * c` by the duplicate Gram. -/
lemma dupGram_mulVec_const (k0 σ2 c : ℝ) :
    dupGram m k0 σ2 *ᵥ constVec m c =
      constVec m (((m : ℝ) * k0 + σ2) * c) := by
  funext i
  simp [dupGram, constMat, constVec, Matrix.add_mulVec, Matrix.mulVec,
    dotProduct, Finset.sum_const, Matrix.smul_mulVec_assoc,
    Matrix.one_mulVec]
  simp only [add_mul]
  rw [Finset.sum_add_distrib]
  simp [Matrix.one_apply, mul_ite, ite_mul, Finset.sum_ite_eq,
    Finset.sum_ite_eq', Finset.sum_const, nsmul_eq_mul]
  ring

/-- The all-`k0` matrix is PSD for `k0 >= 0` (rank-one quadratic form
`k0 * (sum x)^2`). -/
lemma posSemidef_constMat {k0 : ℝ} (hk0 : 0 ≤ k0) :
    (constMat m k0).PosSemidef := by
  constructor
  · ext i j; simp [constMat, Matrix.conjTranspose_apply]
  · intro x
    have hmv : (constMat m k0 *ᵥ x) = constVec m (k0 * ∑ j, x j) := by
      funext i
      simp [constMat, constVec, Matrix.mulVec, dotProduct, Finset.mul_sum]
    have hexp :
        star x ⬝ᵥ (constMat m k0 *ᵥ x) = k0 * (∑ i, x i) ^ 2 := by
      rw [hmv]
      simp only [constVec, dotProduct, star_trivial, sq]
      rw [← Finset.sum_mul]
      ring
    rw [hexp]
    exact mul_nonneg hk0 (sq_nonneg _)

/-- The duplicate Gram is positive definite for `k0 >= 0`,
`sigma^2 > 0`. -/
theorem dupGram_posDef {k0 σ2 : ℝ} (hk0 : 0 ≤ k0) (hσ : 0 < σ2) :
    (dupGram m k0 σ2).PosDef := by
  unfold dupGram
  rw [add_comm]
  have h1 : ((σ2 • (1 : Matrix (Fin m) (Fin m) ℝ))).PosDef := by
    rw [Matrix.smul_one_eq_diagonal]
    exact Matrix.PosDef.diagonal (fun _ => hσ)
  exact h1.add_posSemidef (posSemidef_constMat hk0)

/-- The inverse Gram applied to the constant cross-covariance vector is
constant: `k1 / (m k0 + sigma^2)` in every slot. -/
lemma dupGram_inv_mulVec_const {k0 σ2 : ℝ} (hk0 : 0 ≤ k0) (hσ : 0 < σ2)
    (k1 : ℝ) :
    (dupGram m k0 σ2)⁻¹ *ᵥ constVec m k1 =
      constVec m (k1 / ((m : ℝ) * k0 + σ2)) := by
  have hden : (0 : ℝ) < (m : ℝ) * k0 + σ2 := by positivity
  have hdet : IsUnit (dupGram m k0 σ2).det :=
    isUnit_iff_ne_zero.mpr (ne_of_gt (dupGram_posDef hk0 hσ).det_pos)
  have hsolve :
      dupGram m k0 σ2 *ᵥ constVec m (k1 / ((m : ℝ) * k0 + σ2)) =
        constVec m k1 := by
    rw [dupGram_mulVec_const]
    unfold constVec
    funext i
    field_simp
  calc (dupGram m k0 σ2)⁻¹ *ᵥ constVec m k1
      = (dupGram m k0 σ2)⁻¹ *ᵥ
          (dupGram m k0 σ2 *ᵥ constVec m (k1 / ((m : ℝ) * k0 + σ2))) := by
        rw [hsolve]
    _ = constVec m (k1 / ((m : ℝ) * k0 + σ2)) := by
        rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hdet,
          Matrix.one_mulVec]

lemma const_dotProduct (c : ℝ) (y : Fin m → ℝ) :
    constVec m c ⬝ᵥ y = c * ∑ i, y i := by
  simp [constVec, dotProduct, Finset.mul_sum]

lemma const_dotProduct_const (a b : ℝ) :
    constVec m a ⬝ᵥ constVec m b = (m : ℝ) * (a * b) := by
  simp [constVec, dotProduct, Finset.sum_const, nsmul_eq_mul]

/-- Posterior mean of the full (unmerged) system:
`k1 1^T (dupGram)^{-1} y`. -/
def fullMean (k0 σ2 k1 : ℝ) (y : Fin m → ℝ) : ℝ :=
  constVec m k1 ⬝ᵥ ((dupGram m k0 σ2)⁻¹ *ᵥ y)

/-- Posterior mean of the merged system: one row at the sample mean
with noise `sigma^2 / m`. -/
def mergedMean (m : ℕ) (k0 σ2 k1 : ℝ) (y : Fin m → ℝ) : ℝ :=
  k1 / (k0 + σ2 / (m : ℝ)) * ((∑ i, y i) / (m : ℝ))

/-- Posterior variance of the full system at the test site. -/
def fullVar (m : ℕ) (k0 σ2 k1 kss : ℝ) : ℝ :=
  kss - constVec m k1 ⬝ᵥ ((dupGram m k0 σ2)⁻¹ *ᵥ constVec m k1)

/-- Posterior variance of the merged system at the test site. -/
def mergedVar (m : ℕ) (k0 σ2 k1 kss : ℝ) : ℝ :=
  kss - k1 ^ 2 / (k0 + σ2 / (m : ℝ))

/-- THE MERGE THEOREM (mean): the count-weighted merged row reproduces
the full posterior mean exactly. -/
theorem mergedMean_eq_fullMean {k0 σ2 : ℝ} (hk0 : 0 ≤ k0) (hσ : 0 < σ2)
    (hm : 0 < m) (k1 : ℝ) (y : Fin m → ℝ) :
    mergedMean m k0 σ2 k1 y = fullMean k0 σ2 k1 y := by
  have hmR : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hden : (0 : ℝ) < (m : ℝ) * k0 + σ2 := by positivity
  have hden2 : (0 : ℝ) < k0 + σ2 / (m : ℝ) := by positivity
  -- Move the inverse onto the constant vector through symmetry.
  have hsymm_inv : ((dupGram m k0 σ2)⁻¹)ᵀ = (dupGram m k0 σ2)⁻¹ := by
    rw [Matrix.transpose_nonsing_inv, dupGram_symm]
  have hswap :
      fullMean k0 σ2 k1 y =
        ((dupGram m k0 σ2)⁻¹ *ᵥ constVec m k1) ⬝ᵥ y := by
    unfold fullMean
    rw [Matrix.dotProduct_mulVec]
    congr 1
    rw [← Matrix.mulVec_transpose, hsymm_inv]
  rw [hswap, dupGram_inv_mulVec_const hk0 hσ k1, const_dotProduct]
  unfold mergedMean
  field_simp
  ring

/-- THE MERGE THEOREM (variance): the merged row also reproduces the
full posterior variance exactly. -/
theorem mergedVar_eq_fullVar {k0 σ2 : ℝ} (hk0 : 0 ≤ k0) (hσ : 0 < σ2)
    (hm : 0 < m) (k1 kss : ℝ) :
    mergedVar m k0 σ2 k1 kss = fullVar m k0 σ2 k1 kss := by
  have hmR : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hden : (0 : ℝ) < (m : ℝ) * k0 + σ2 := by positivity
  have hden2 : (0 : ℝ) < k0 + σ2 / (m : ℝ) := by positivity
  unfold mergedVar fullVar
  rw [dupGram_inv_mulVec_const hk0 hσ k1, const_dotProduct_const]
  congr 1
  field_simp
  ring

end
