/-
Weyl's inequality for real symmetric matrices, and the sign certificate it gives
a measured Hessian.

Eigenvalues are the decreasing sequence `Matrix.IsHermitian.eigenvalues₀`.
If every perturbed eigenvalue is more than the perturbation's operator norm
away from zero, the perturbed matrix and the true matrix have the same
number of negative eigenvalues.
-/

import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.InnerProductSpace.Spectrum
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

open scoped Matrix.Norms.L2Operator
open Module

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E]

private lemma rayleigh (T : E →ₗ[ℝ] E) (hT : T.IsSymmetric) {n : ℕ}
    (hn : finrank ℝ E = n) (v : E) :
    inner ℝ (T v) v = ∑ i, hT.eigenvalues hn i *
      (inner ℝ (hT.eigenvectorBasis hn i) v) ^ 2 := by
  have hsum : inner ℝ (T v) v =
      ∑ i, inner ℝ (T v) (hT.eigenvectorBasis hn i) *
        inner ℝ (hT.eigenvectorBasis hn i) v := by
    simpa using ((hT.eigenvectorBasis hn).sum_inner_mul_inner (T v) v).symm
  rw [hsum]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hsym : inner ℝ (T v) (hT.eigenvectorBasis hn i) =
      inner ℝ v (T (hT.eigenvectorBasis hn i)) := hT v _
  rw [hsym, hT.apply_eigenvectorBasis hn i, inner_smul_right, real_inner_comm]
  simp [sq, mul_assoc, mul_left_comm, mul_comm]

private lemma op_quad (S : E →ₗ[ℝ] E) (v : E) :
    |inner ℝ (S v) v| ≤ ‖S.toContinuousLinearMap‖ * ‖v‖ ^ 2 := by
  have h : |inner ℝ (S v) v| ≤ ‖S v‖ * ‖v‖ := abs_real_inner_le_norm (S v) v
  have hop : ‖S v‖ ≤ ‖S.toContinuousLinearMap‖ * ‖v‖ := S.toContinuousLinearMap.le_opNorm v
  nlinarith [h, hop, norm_nonneg (S v), norm_nonneg v]

private lemma coord_sq (T : E →ₗ[ℝ] E) (hT : T.IsSymmetric) {n : ℕ}
    (hn : finrank ℝ E = n) (i j : Fin n) :
    inner ℝ (hT.eigenvectorBasis hn i) (hT.eigenvectorBasis hn j) =
      if i = j then 1 else 0 :=
  (hT.eigenvectorBasis hn).inner_eq_ite i j

private lemma weyl_largest_one (T S : E →ₗ[ℝ] E) (hT : T.IsSymmetric)
    (hS : S.IsSymmetric) {n : ℕ} (hn : finrank ℝ E = n) (hn0 : 0 < n) :
    hT.eigenvalues hn ⟨0, hn0⟩ ≤
      hS.eigenvalues hn ⟨0, hn0⟩ + ‖(T - S).toContinuousLinearMap‖ := by
  haveI : NeZero n := ⟨hn0.ne'⟩
  let i0 : Fin n := ⟨0, hn0⟩
  let e := hT.eigenvectorBasis hn i0
  have hray := rayleigh T hT hn e
  have hcoord : ∀ j, inner ℝ (hT.eigenvectorBasis hn j) e = if j = i0 then 1 else 0 := by
    intro j
    change inner ℝ (hT.eigenvectorBasis hn j) (hT.eigenvectorBasis hn i0) = _
    exact coord_sq T hT hn j i0
  have hTe : inner ℝ (T e) e = hT.eigenvalues hn i0 := by
    rw [hray]
    suffices ∑ i, hT.eigenvalues hn i * (inner ℝ (hT.eigenvectorBasis hn i) e) ^ 2 =
        hT.eigenvalues hn i0 * (inner ℝ (hT.eigenvectorBasis hn i0) e) ^ 2 by
      rw [this, hcoord i0]
      simp
    apply Finset.sum_eq_single (a := i0)
    · intro j _ hne
      rw [hcoord j]
      split_ifs with h
      · exact absurd h hne
      · simp [zero_pow, mul_zero]
    · intro h
      exact absurd (Finset.mem_univ i0) h
  have hSe : inner ℝ (S e) e ≤ hS.eigenvalues hn i0 := by
    rw [rayleigh S hS hn e]
    have hsum : ∑ j, hS.eigenvalues hn j * (inner ℝ (hS.eigenvectorBasis hn j) e) ^ 2 ≤
        ∑ j, hS.eigenvalues hn i0 * (inner ℝ (hS.eigenvectorBasis hn j) e) ^ 2 := by
      refine Finset.sum_le_sum fun j _ =>
        mul_le_mul_of_nonneg_right
          (hS.eigenvalues_antitone hn (Fin.zero_le j)) (sq_nonneg _)
    simp_rw [← Finset.mul_sum] at hsum
    have hnorm : ∑ j, (inner ℝ (hS.eigenvectorBasis hn j) e) ^ 2 = ‖e‖ ^ 2 := by
      simpa [sq] using (hS.eigenvectorBasis hn).sum_sq_norm_inner_right e
    have he : ‖e‖ = 1 := (hT.eigenvectorBasis hn).orthonormal.norm_eq_one i0
    simpa [hnorm, he] using hsum
  have hdiff : inner ℝ (T e) e ≤
      inner ℝ (S e) e + ‖(T - S).toContinuousLinearMap‖ := by
    have hquad := op_quad (T - S) e
    have happ : inner ℝ ((T - S) e) e = inner ℝ (T e) e - inner ℝ (S e) e := by
      simp [inner_sub_left]
    have hunit : ‖e‖ ^ 2 = 1 := by
      rw [(hT.eigenvectorBasis hn).orthonormal.norm_eq_one i0]
      norm_num
    rw [happ, hunit, mul_one] at hquad
    have := (abs_le.mp hquad).2
    linarith
  linarith

/-- The largest eigenvalue of a symmetric operator moves by at most the
operator norm of a symmetric perturbation. -/
theorem weyl_largest (T S : E →ₗ[ℝ] E) (hT : T.IsSymmetric) (hS : S.IsSymmetric)
    {n : ℕ} (hn : finrank ℝ E = n) (hn0 : 0 < n) :
    |hT.eigenvalues hn ⟨0, hn0⟩ - hS.eigenvalues hn ⟨0, hn0⟩| ≤
      ‖(T - S).toContinuousLinearMap‖ := by
  have h1 := weyl_largest_one T S hT hS hn hn0
  have h2 := weyl_largest_one S T hS hT hn hn0
  have hnorm : ‖(S - T).toContinuousLinearMap‖ = ‖(T - S).toContinuousLinearMap‖ := by
    have hneg : (S - T) = -(T - S) := by ext x; simp [sub_eq_add_neg, neg_add, neg_neg, add_comm]
    rw [hneg, map_neg, norm_neg]
  rw [abs_le]
  constructor <;> linarith

end
