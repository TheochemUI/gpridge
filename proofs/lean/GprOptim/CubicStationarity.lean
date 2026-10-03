import Mathlib.Tactic

namespace GprOptim.CubicStationarity

def column (overlap modeQuadratic axisQuadratic : ℝ) : ℝ :=
  overlap ^ 2 * (3 * modeQuadratic - 2 * overlap * axisQuadratic)

theorem axis_sign (u m a : ℝ) : column (-u) m (-a) = column u m a := by
  unfold column
  ring

theorem mode_sign (u m a : ℝ) : column (-u) (-m) a = -column u m a := by
  unfold column
  ring

theorem bivariate_cubic (a b c d x y : ℝ) :
    column x (a * x + b * y) a + column y (c * x + d * y) d =
      a * x ^ 3 + 3 * b * x ^ 2 * y + 3 * c * x * y ^ 2 + d * y ^ 3 := by
  unfold column
  ring

theorem stationary_discriminant (c b f : ℝ) :
    c ^ 2 - 2 * (-b) * (-f) = c ^ 2 - 2 * b * f := by
  ring

theorem stationary_energy (f c b q : ℝ) :
    (-f) * (-q) + c * (-q) ^ 2 / 2 + (-b) * (-q) ^ 3 / 6 =
      f * q + c * q ^ 2 / 2 + b * q ^ 3 / 6 := by
  ring

theorem squared_overlap_changes_the_decision :
    (-1 / 10 : ℝ) ^ 2 - 2 * 2 * (1 / 20) < 0 ∧
      0 < (-1 / 10 : ℝ) ^ 2 - 2 * 2 * (-1 / 20) := by
  norm_num

theorem refined_even_stencil (b fifth h : ℝ) :
    (4 * (b + fifth * h ^ 2 / 4) - (b + fifth * h ^ 2)) / 3 = b := by
  ring

theorem negative_point_curvature_can_lack_a_stationary_root :
    (-1 / 100 : ℝ) < 0 ∧
      (-1 / 100 : ℝ) ^ 2 - 2 * 4 * (7 / 1000) < 0 := by
  norm_num

theorem force_target_polynomial (a z b s r : ℝ) :
    (a * (a * b + r) - b * (a ^ 2 - z ^ 2)) ^ 2 -
        z ^ 2 * (a * b + r) ^ 2 - s ^ 2 * (a ^ 2 - z ^ 2) ^ 2 =
      (a ^ 2 - z ^ 2) * (r ^ 2 - b ^ 2 * z ^ 2 - s ^ 2 * (a ^ 2 - z ^ 2)) := by
  ring

theorem force_target_equation (a z b s r : ℝ)
    (hden : a * b + r ≠ 0)
    (hrad : r ^ 2 = b ^ 2 * z ^ 2 + s ^ 2 * (a ^ 2 - z ^ 2)) :
    (a - b * ((a ^ 2 - z ^ 2) / (a * b + r))) ^ 2 =
      z ^ 2 + (s * ((a ^ 2 - z ^ 2) / (a * b + r))) ^ 2 := by
  field_simp [hden]
  linear_combination (a ^ 2 - z ^ 2) * hrad

theorem force_target_discriminant_numerator (a z b r : ℝ) :
    a * (a * b + r) - b * (a ^ 2 - z ^ 2) = a * r + b * z ^ 2 := by
  ring

end GprOptim.CubicStationarity
