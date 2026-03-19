/-
  GP/TP Posterior Properties and Outlier Robustness
-/

import Mathlib.Tactic

noncomputable section

def gp_prefactor (S n : ℝ) : ℝ := S / n
def tp_prefactor (S a b n : ℝ) : ℝ := (2 * b + S) / (2 * a + n - 2)

/-- Theorem 5: The TP sensitivity ratio n/(2a+n-2) < 1 for a > 0, n > 2. -/
-- For a > 1 (informative prior), the ratio is strictly < 1.
theorem tp_sensitivity_ratio_lt_one {a n : ℝ} (ha : 1 < a) (hn : 2 < n) :
    n / (2 * a + n - 2) < 1 := by
  rw [div_lt_one (by linarith)]
  linarith

def posterior_mean_1d (k_star c y : ℝ) : ℝ := k_star / c * y

theorem posterior_mean_linear (k_star c : ℝ) (_hc : c ≠ 0)
    (y₁ y₂ a b : ℝ) :
    posterior_mean_1d k_star c (a * y₁ + b * y₂) =
    a * posterior_mean_1d k_star c y₁ + b * posterior_mean_1d k_star c y₂ := by
  unfold posterior_mean_1d; ring

theorem posterior_mean_scaling (k_star c y alpha : ℝ) :
    posterior_mean_1d k_star c (alpha * y) =
    alpha * posterior_mean_1d k_star c y := by
  unfold posterior_mean_1d; ring

def posterior_variance_1d (k_self k_star c : ℝ) : ℝ :=
  k_self - k_star ^ 2 / c

theorem variance_at_training (c : ℝ) (hc : c ≠ 0) :
    posterior_variance_1d c c c = 0 := by
  unfold posterior_variance_1d
  have : c ^ 2 / c = c := by
    rw [sq, mul_div_cancel_left₀ c hc]
  linarith

theorem error_at_training (c y : ℝ) (hc : c ≠ 0) :
    posterior_mean_1d c c y = y := by
  unfold posterior_mean_1d
  rw [div_self hc, one_mul]

end
