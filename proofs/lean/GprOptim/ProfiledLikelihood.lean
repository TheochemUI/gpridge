import Mathlib.Tactic

namespace GprOptim

/-- The weighted constant-mean residual at its GLS minimizer. -/
theorem profiled_constant_mean_two_points (a b x y : ℝ) (h : a + b ≠ 0) :
    a * (x - (a * x + b * y) / (a + b)) ^ 2 +
        b * (y - (a * x + b * y) / (a + b)) ^ 2 =
      (a * b / (a + b)) * (x - y) ^ 2 := by
  field_simp [h]
  ring

/-- Completing the weighted square proves that the profiled mean minimizes
the residual term when the combined precision is positive. -/
theorem weighted_mean_square_completion (a b x y c : ℝ) (h : a + b ≠ 0) :
    a * (x - c) ^ 2 + b * (y - c) ^ 2 =
      (a * (x - (a * x + b * y) / (a + b)) ^ 2 +
          b * (y - (a * x + b * y) / (a + b)) ^ 2) +
        (a + b) * (c - (a * x + b * y) / (a + b)) ^ 2 := by
  field_simp [h]
  ring

/-- For `n` residual degrees of freedom and whitened residual sum `q`, the
derivative of `n/2 * log s + q/(2s)` vanishes at `s = q/n`. -/
theorem profiled_variance_stationary (n q : ℝ) (_hn : n ≠ 0) (hq : q ≠ 0) :
    n / (2 * (q / n)) - q / (2 * (q / n) ^ 2) = 0 := by
  field_simp [hq]
  ring

end GprOptim
