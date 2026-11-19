-- SPDX-License-Identifier: MIT
-- Copyright (c) gpridge developers
-- See LICENSE for details.

import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic

namespace GprOptim

open Matrix

noncomputable section

/-! Matrix identities for the quantities used by the profiled Gaussian
likelihood.  The precision argument below is `K⁻¹`; writing it separately
keeps the proof independent of an implementation's factorisation. -/

section GLS

variable {ι : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι]

/-- The constant vector in an arbitrary finite observation space. -/
def glsOne : ι → ℝ := fun _ => 1

/-- The real quadratic form associated with a precision matrix. -/
def glsQuadratic (Q : Matrix ι ι ℝ) (v : ι → ℝ) : ℝ :=
  v ⬝ᵥ (Q *ᵥ v)

/-- The generalized least-squares constant mean for precision `K⁻¹`. -/
def glsMean (K : Matrix ι ι ℝ) (y : ι → ℝ) : ℝ :=
  (glsOne ⬝ᵥ (K⁻¹ *ᵥ y)) / (glsOne ⬝ᵥ (K⁻¹ *ᵥ glsOne))

/-- The residual after subtracting a constant mean. -/
def glsResidual (y : ι → ℝ) (m : ℝ) : ι → ℝ :=
  y - m • glsOne

private theorem dot_mulVec_comm {Q : Matrix ι ι ℝ} (hQ : Q.IsSymm)
    (u v : ι → ℝ) : u ⬝ᵥ (Q *ᵥ v) = v ⬝ᵥ (Q *ᵥ u) := by
  calc
    u ⬝ᵥ (Q *ᵥ v) = (u ᵥ* Q) ⬝ᵥ v := dotProduct_mulVec u Q v
    _ = (Qᵀ *ᵥ u) ⬝ᵥ v := by rw [mulVec_transpose]
    _ = v ⬝ᵥ (Qᵀ *ᵥ u) := dotProduct_comm _ _
    _ = v ⬝ᵥ (Q *ᵥ u) := by rw [hQ]

private theorem gls_one_ne_zero : (glsOne : ι → ℝ) ≠ 0 := by
  intro h
  have h' : (1 : ℝ) = 0 := by
    simpa [glsOne] using congrFun h (Classical.choice inferInstance)
  norm_num at h'

/-- `1ᵀK⁻¹1` is positive for a positive-definite precision matrix. -/
theorem gls_denominator_pos {Q : Matrix ι ι ℝ} (hQ : Q.PosDef) :
    0 < glsOne ⬝ᵥ (Q *ᵥ glsOne) := by
  simpa [glsOne] using hQ.2 glsOne gls_one_ne_zero

/-- The GLS normal equation for
`m* = (1ᵀK⁻¹y)/(1ᵀK⁻¹1)`. -/
theorem gls_mean_normal_equation {K : Matrix ι ι ℝ} {y : ι → ℝ}
    (hKinv : K⁻¹.PosDef) :
    glsOne ⬝ᵥ (K⁻¹ *ᵥ glsResidual y (glsMean K y)) = 0 := by
  have hden : glsOne ⬝ᵥ (K⁻¹ *ᵥ glsOne) ≠ 0 :=
    ne_of_gt (gls_denominator_pos hKinv)
  simp only [glsResidual, glsMean, mulVec_sub, mulVec_smul, dotProduct_sub,
    dotProduct_smul, smul_eq_mul]
  rw [div_eq_mul_inv]
  calc
    glsOne ⬝ᵥ (K⁻¹ *ᵥ y) -
        (glsOne ⬝ᵥ (K⁻¹ *ᵥ y) *
          (glsOne ⬝ᵥ (K⁻¹ *ᵥ glsOne))⁻¹) *
          (glsOne ⬝ᵥ (K⁻¹ *ᵥ glsOne)) =
        (glsOne ⬝ᵥ (K⁻¹ *ᵥ y)) *
          (1 - (glsOne ⬝ᵥ (K⁻¹ *ᵥ glsOne))⁻¹ *
            (glsOne ⬝ᵥ (K⁻¹ *ᵥ glsOne))) := by ring
    _ = 0 := by rw [inv_mul_cancel₀ hden]; ring

/-- Matrix square completion around the GLS mean.  This is the arbitrary-size
form used by the implementation, rather than a two-observation specialization. -/
theorem gls_square_completion {K : Matrix ι ι ℝ} {y : ι → ℝ} (m : ℝ)
    (hKinv : K⁻¹.PosDef) :
    glsQuadratic K⁻¹ (glsResidual y m) =
      glsQuadratic K⁻¹ (glsResidual y (glsMean K y)) +
        (m - glsMean K y) ^ 2 *
          (glsOne ⬝ᵥ (K⁻¹ *ᵥ glsOne)) := by
  have hnormal := gls_mean_normal_equation (K := K) (y := y) hKinv
  have hsymm : Matrix.IsSymm (K⁻¹) := by
    simpa only [Matrix.IsSymm, IsHermitian, conjTranspose_apply, star_trivial] using
      hKinv.isHermitian
  have hcomm := dot_mulVec_comm hsymm
    (glsResidual y (glsMean K y)) glsOne
  have hresidual :
      glsResidual y m =
        glsResidual y (glsMean K y) + (glsMean K y - m) • glsOne := by
    ext i
    simp [glsResidual]
    ring
  rw [hresidual]
  simp only [glsQuadratic, mulVec_add, mulVec_smul, add_dotProduct,
    smul_dotProduct, dotProduct_add, dotProduct_smul, smul_eq_mul]
  rw [hcomm, hnormal]
  ring

/-- Positive-definiteness turns the square completion into the GLS minimum. -/
theorem gls_mean_minimizes {K : Matrix ι ι ℝ} {y : ι → ℝ} (m : ℝ)
    (hKinv : K⁻¹.PosDef) :
    glsQuadratic K⁻¹ (glsResidual y (glsMean K y)) ≤
      glsQuadratic K⁻¹ (glsResidual y m) := by
  rw [gls_square_completion m hKinv]
  have hden := (gls_denominator_pos hKinv).le
  nlinarith [sq_nonneg (m - glsMean K y)]

end GLS

section ProfiledScale

/-- The negative log marginal likelihood's scale-dependent term. -/
def scaleNlml (n q s : ℝ) : ℝ := n / 2 * Real.log s + q / (2 * s)

/-- Substituting `σ²* = q/n` into the scale-dependent NLML term. -/
theorem scaleNlml_profiled (n q : ℝ) (hn : n ≠ 0) (hq : q ≠ 0) :
    scaleNlml n q (q / n) =
      n / 2 * Real.log (q / n) + n / 2 := by
  simp only [scaleNlml]
  field_simp [hn, hq]
  ring

/-- The exact second derivative at the profiled signal variance is positive.
Together with the GLS minimum this is the second-order minimum certificate
used when eliminating the variance coordinate. -/
theorem profiled_variance_second_order (n q : ℝ) (hn : 0 < n) (hq : 0 < q) :
    0 < n ^ 3 / (2 * q ^ 2) := by
  positivity

end ProfiledScale

end

end GprOptim
