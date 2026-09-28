import Mathlib.Tactic

set_option autoImplicit false

namespace LooCalibrationBound

/-- The diagonal entry of a triangular inverse contributes to its column norm. -/
theorem precision_lower_bound (l q tail : ℝ) (hl : 0 < l)
    (htail : 0 ≤ tail) (hq : q = 1 / l ^ 2 + tail) : 1 ≤ q * l ^ 2 := by
  have hl2 : 0 < l ^ 2 := sq_pos_of_pos hl
  have hbase : 1 = (1 / l ^ 2) * l ^ 2 := by field_simp
  rw [hq]
  nlinarith [mul_nonneg htail (le_of_lt hl2)]

/-- The precision lower bound bounds every squared LOO score from above. -/
theorem score_upper_bound (a l q : ℝ) (hq : 0 < q)
    (hbound : 1 ≤ q * l ^ 2) : a ^ 2 / q ≤ (a * l) ^ 2 := by
  apply (div_le_iff₀ hq).2
  have h := mul_nonneg (sq_nonneg a) (sub_nonneg.mpr hbound)
  nlinarith

/-- A strict majority of bounded scores bounds the upper middle order statistic. -/
theorem upper_middle_bound (z : ℕ → ℝ) (n m : ℕ) (t : ℝ)
    (hsorted : Monotone z)
    (hcount : m < ((Finset.range n).filter (fun i => z i ≤ t)).card) :
    z m ≤ t := by
  by_contra h
  have hsub : (Finset.range n).filter (fun i => z i ≤ t) ⊆ Finset.range m := by
    intro i hi
    obtain ⟨_, hi_t⟩ := Finset.mem_filter.mp hi
    apply Finset.mem_range.mpr
    by_contra him
    have hmi : m ≤ i := Nat.le_of_not_gt him
    exact h (le_trans (hsorted hmi) hi_t)
  have hcard := Finset.card_le_card hsub
  simp only [Finset.card_range] at hcard
  omega

/-- The even-sample median is bounded by the upper middle score. -/
theorem even_median_bound (lower upper t : ℝ) (horder : lower ≤ upper)
    (hupper : upper ≤ t) : (lower + upper) / 2 ≤ t := by
  linarith

end LooCalibrationBound
