import Mathlib.Tactic

namespace GprOptim

/-- Block congruence in scalar quadratic-form coordinates. Here b is the
cross term bᵀy and d is yᵀDy, so the identity applies to any complement size. -/
theorem negative_schur_completion (a b d x : ℝ) (ha : a ≠ 0) :
    a * x ^ 2 + 2 * x * b + d =
      a * (x + b / a) ^ 2 + (d - b ^ 2 / a) := by
  field_simp
  <;> ring

/-- The congruence lift cancels coupling to the known negative direction. -/
theorem negative_schur_lift (a b d : ℝ) (ha : a ≠ 0) :
    a * (-b / a) ^ 2 + 2 * (-b / a) * b + d = d - b ^ 2 / a := by
  field_simp
  <;> ring

/-- Two negative diagonal blocks give a negative quadratic form throughout
their nonzero two-dimensional span. -/
theorem negative_schur_plane (a s x y : ℝ) (ha : a < 0) (hs : s < 0)
    (hxy : x ≠ 0 ∨ y ≠ 0) : a * x ^ 2 + s * y ^ 2 < 0 := by
  rcases hxy with hx | hy
  · have h1 := mul_neg_of_neg_of_pos ha (sq_pos_of_ne_zero hx)
    have h2 := mul_nonpos_of_nonpos_of_nonneg (le_of_lt hs) (sq_nonneg y)
    linarith
  · have h1 := mul_nonpos_of_nonpos_of_nonneg (le_of_lt ha) (sq_nonneg x)
    have h2 := mul_neg_of_neg_of_pos hs (sq_pos_of_ne_zero hy)
    linarith

end GprOptim
