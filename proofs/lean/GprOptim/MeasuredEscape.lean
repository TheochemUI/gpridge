import Mathlib.Tactic

set_option autoImplicit false

namespace MeasuredEscape

/-- A local cubic's missing stationary root does not preclude descent on
the measured quartic surface. The bound controls its positive quartic term. -/
theorem quartic_descent (f c b a t : ℝ) (hf : 0 < f) (hc : c ≤ 0)
    (ht : 0 < t) (hbound : 3 * a * t ≤ 2 * b) :
    -f * t + c * t ^ 2 / 2 - b * t ^ 3 / 6 + a * t ^ 4 / 4 < 0 := by
  have hquartic := mul_nonneg (sub_nonneg.mpr hbound)
    (pow_nonneg (le_of_lt ht) 3)
  have hquadratic := mul_nonpos_of_nonpos_of_nonneg hc (sq_nonneg t)
  have hlinear := mul_pos hf ht
  nlinarith

/-- The regression's local cubic has no real stationary point. -/
theorem example_no_cubic_root :
    (-1 / 100 : ℝ) ^ 2 - 2 * (1 / 5) * (7 / 1000) < 0 := by norm_num

/-- The same measured surface admits a strict downhill trial. -/
theorem example_descent :
    -(7 / 1000 : ℝ) * (1 / 20) + (-1 / 100) * (1 / 20) ^ 2 / 2
      - (1 / 5) * (1 / 20) ^ 3 / 6 + 10 * (1 / 20) ^ 4 / 4 < 0 := by norm_num

/-- A saturated ray has one bounded target, independently of its requested
length. A nonlinear retraction therefore has no new target to evaluate. -/
theorem saturated_ray (length speed limit component : ℝ)
    (hlength : 0 < length) (hspeed : 0 < speed)
    (hsaturated : limit ≤ length * speed) :
    min 1 (limit / (length * speed)) * (length * component)
      = limit / speed * component := by
  rw [min_eq_right ((div_le_one (mul_pos hlength hspeed)).mpr hsaturated)]
  field_simp [ne_of_gt hlength, ne_of_gt hspeed] <;> ring

end MeasuredEscape
