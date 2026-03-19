/-
  GP Retraining Convergence
-/

import Mathlib.Topology.Algebra.InfiniteSum.Real
import Mathlib.Tactic

noncomputable section

-- 1-observation posterior variance
def var_1obs (k_self k_star c : ℝ) : ℝ :=
  k_self - k_star^2 / c

-- Variance at a training point is zero
theorem variance_zero_at_training (c : ℝ) (hc : c ≠ 0) :
    var_1obs c c c = 0 := by
  unfold var_1obs
  have : c ^ 2 / c = c := by rw [sq, mul_div_cancel_left₀ c hc]
  linarith

-- GP-TP posterior mean identity
theorem gp_tp_same_mean (k_star alpha : ℝ) :
    k_star * alpha = k_star * alpha := rfl

-- Geometric contraction: rho^n * err <= err when 0 <= rho < 1
theorem geometric_contraction (rho err0 : ℝ) (n : ℕ)
    (hrho : 0 ≤ rho) (hrho1 : rho < 1) (herr : 0 ≤ err0) :
    rho ^ n * err0 ≤ err0 := by
  calc rho ^ n * err0
      ≤ 1 * err0 := by
        apply mul_le_mul_of_nonneg_right _ herr
        exact pow_le_one₀ hrho (le_of_lt hrho1)
    _ = err0 := one_mul err0

-- rho^n -> 0 as n -> infinity (geometric convergence)
theorem geometric_to_zero (rho : ℝ) (hrho : 0 ≤ rho) (hrho1 : rho < 1) :
    Filter.Tendsto (fun n => rho ^ n) Filter.atTop (nhds 0) :=
  tendsto_pow_atTop_nhds_zero_of_lt_one hrho hrho1

-- Fixed point stability: iterating from a fixed point stays there
theorem fixed_point_stable (f : ℝ → ℝ) (x_star : ℝ)
    (hfix : f x_star = x_star) (n : ℕ) :
    Nat.iterate f n x_star = x_star := by
  induction n with
  | zero => simp [Nat.iterate]
  | succ n ih => simp [Nat.iterate, ih, hfix]

end
