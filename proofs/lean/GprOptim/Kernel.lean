/-
  GP Kernel Properties (SE kernel on R)
-/

import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic

open Real

noncomputable section

def se_kernel (sigma2 l : ℝ) (x y : ℝ) : ℝ :=
  sigma2 * rexp (-(x - y) ^ 2 / (2 * l ^ 2))

theorem se_kernel_symmetric (sigma2 l x y : ℝ) :
    se_kernel sigma2 l x y = se_kernel sigma2 l y x := by
  unfold se_kernel; ring_nf

theorem se_kernel_self (sigma2 l : ℝ) (x : ℝ) :
    se_kernel sigma2 l x x = sigma2 := by
  unfold se_kernel; simp [sub_self]

theorem se_kernel_nonneg {sigma2 : ℝ} (hs : 0 ≤ sigma2) (l x y : ℝ) :
    0 ≤ se_kernel sigma2 l x y := by
  unfold se_kernel
  exact mul_nonneg hs (le_of_lt (exp_pos _))

theorem se_kernel_stationary (sigma2 l x y a : ℝ) :
    se_kernel sigma2 l (x + a) (y + a) = se_kernel sigma2 l x y := by
  unfold se_kernel; congr 1; ring_nf

/-- K(x,y) <= sigma2. -/
theorem se_kernel_bounded {sigma2 l : ℝ} (hs : 0 ≤ sigma2) (hl : l ≠ 0)
    (x y : ℝ) :
    se_kernel sigma2 l x y ≤ sigma2 := by
  unfold se_kernel
  have harg : -(x - y) ^ 2 / (2 * l ^ 2) ≤ 0 := by
    apply div_nonpos_of_nonpos_of_nonneg
    · linarith [sq_nonneg (x - y)]
    · positivity
  have hexp : rexp (-(x - y) ^ 2 / (2 * l ^ 2)) ≤ 1 := by
    rw [← exp_zero]
    exact exp_le_exp.mpr harg
  linarith [mul_le_mul_of_nonneg_left hexp hs]

end
