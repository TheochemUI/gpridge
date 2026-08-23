/-
  SE kernel on R^d

  The squared-exponential kernel over EuclideanSpace, in the dimension
  the code uses, replacing the earlier scalar toy.  Symmetry,
  self-value, positivity, boundedness, translation invariance, radial
  monotone decay, Gram symmetry, and positive semidefiniteness of the
  2x2 Gram (any two sites, any lengthscale) with the correlation bound
  it rests on.  General-n Gram PSD enters the posterior file as the
  joint-PSD hypothesis; nothing here is axiomatized.
-/

import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.InnerProductSpace.EuclideanDist
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic

open Real

noncomputable section

variable {d : ℕ}

/-- Squared-exponential kernel with signal variance `sigma2` and
lengthscale `l` on `R^d`. -/
def seKernel (σ2 l : ℝ) (x y : EuclideanSpace ℝ (Fin d)) : ℝ :=
  σ2 * rexp (-(dist x y) ^ 2 / (2 * l ^ 2))

theorem seKernel_symm (σ2 l : ℝ) (x y : EuclideanSpace ℝ (Fin d)) :
    seKernel σ2 l x y = seKernel σ2 l y x := by
  unfold seKernel
  rw [dist_comm]

theorem seKernel_self (σ2 l : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    seKernel σ2 l x x = σ2 := by
  unfold seKernel
  simp

theorem seKernel_pos {σ2 : ℝ} (hσ : 0 < σ2) (l : ℝ)
    (x y : EuclideanSpace ℝ (Fin d)) : 0 < seKernel σ2 l x y :=
  mul_pos hσ (exp_pos _)

theorem seKernel_nonneg {σ2 : ℝ} (hσ : 0 ≤ σ2) (l : ℝ)
    (x y : EuclideanSpace ℝ (Fin d)) : 0 ≤ seKernel σ2 l x y :=
  mul_nonneg hσ (le_of_lt (exp_pos _))

/-- The kernel never exceeds the signal variance. -/
theorem seKernel_le_variance {σ2 l : ℝ} (hσ : 0 ≤ σ2) (hl : l ≠ 0)
    (x y : EuclideanSpace ℝ (Fin d)) : seKernel σ2 l x y ≤ σ2 := by
  unfold seKernel
  have harg : -(dist x y) ^ 2 / (2 * l ^ 2) ≤ 0 := by
    apply div_nonpos_of_nonpos_of_nonneg
    · simp [sq_nonneg]
    · positivity
  have hexp : rexp (-(dist x y) ^ 2 / (2 * l ^ 2)) ≤ 1 := by
    rw [← exp_zero]
    exact exp_le_exp.mpr harg
  calc σ2 * rexp (-(dist x y) ^ 2 / (2 * l ^ 2)) ≤ σ2 * 1 :=
        mul_le_mul_of_nonneg_left hexp hσ
    _ = σ2 := mul_one σ2

/-- Stationarity: a common translation of both sites leaves the kernel
unchanged. -/
theorem seKernel_stationary (σ2 l : ℝ)
    (x y a : EuclideanSpace ℝ (Fin d)) :
    seKernel σ2 l (x + a) (y + a) = seKernel σ2 l x y := by
  unfold seKernel
  rw [dist_add_right]

/-- Radial monotone decay: correlation falls with distance. -/
theorem seKernel_anti {σ2 l : ℝ} (hσ : 0 ≤ σ2) (hl : l ≠ 0)
    {x y z w : EuclideanSpace ℝ (Fin d)}
    (h : dist x y ≤ dist z w) :
    seKernel σ2 l z w ≤ seKernel σ2 l x y := by
  unfold seKernel
  apply mul_le_mul_of_nonneg_left _ hσ
  apply exp_le_exp.mpr
  apply div_le_div_of_nonneg_right _ (by positivity)
  · have hsq : (dist x y) ^ 2 ≤ (dist z w) ^ 2 :=
      pow_le_pow_left dist_nonneg h 2
    linarith

/-- Gram matrix of the kernel at a finite site list. -/
def seGram (σ2 l : ℝ) {n : ℕ} (pts : Fin n → EuclideanSpace ℝ (Fin d)) :
    Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => seKernel σ2 l (pts i) (pts j)

theorem seGram_isHermitian (σ2 l : ℝ) {n : ℕ}
    (pts : Fin n → EuclideanSpace ℝ (Fin d)) :
    (seGram σ2 l pts).IsHermitian := by
  ext i j
  simp [seGram, Matrix.conjTranspose_apply, seKernel_symm]

/-- A symmetric 2x2 matrix `[[a, b], [b, a]]` with `|b| <= a` is PSD:
the quadratic form dominates `a (|x| - |y|)^2`. -/
lemma posSemidef_two_by_two {a b : ℝ} (ha : 0 ≤ a) (hb : |b| ≤ a) :
    (Matrix.of fun i j : Fin 2 => if i = j then a else b).PosSemidef := by
  constructor
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.conjTranspose_apply]
  · intro x
    have habs := abs_le.mp hb
    have hexp :
        Matrix.dotProduct (star x)
            ((Matrix.of fun i j : Fin 2 => if i = j then a else b) *ᵥ x) =
          a * x 0 ^ 2 + a * x 1 ^ 2 + 2 * b * (x 0 * x 1) := by
      simp [Matrix.dotProduct, Matrix.mulVec, Fin.sum_univ_two]
      ring
    rw [hexp]
    nlinarith [sq_nonneg (x 0 + x 1), sq_nonneg (x 0 - x 1)]

/-- The 2x2 SE Gram is PSD at any pair of sites: the off-diagonal
correlation is bounded by the diagonal. -/
theorem seGram_two_posSemidef {σ2 l : ℝ} (hσ : 0 ≤ σ2) (hl : l ≠ 0)
    (pts : Fin 2 → EuclideanSpace ℝ (Fin d)) :
    (seGram σ2 l pts).PosSemidef := by
  -- The Gram equals the symmetric template with a = sigma2,
  -- b = k(p0, p1).
  have hcorr : |seKernel σ2 l (pts 0) (pts 1)| ≤ σ2 := by
    rw [abs_of_nonneg (seKernel_nonneg hσ l _ _)]
    exact seKernel_le_variance hσ hl _ _
  have htempl := posSemidef_two_by_two hσ hcorr
  have heq :
      seGram σ2 l pts =
        Matrix.of fun i j : Fin 2 =>
          if i = j then σ2 else seKernel σ2 l (pts 0) (pts 1) := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [seGram, seKernel_self, seKernel_symm]
  rw [heq]
  exact htempl

end
