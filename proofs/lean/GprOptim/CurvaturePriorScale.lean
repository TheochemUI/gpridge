import Mathlib.Tactic

namespace GprOptim.CurvaturePriorScale

/-- A is the squared action norm, B its measured inner product, C the data norm. -/
def loss (A B C a : ℝ) : ℝ := C - 2 * a * B + a ^ 2 * A

theorem loss_gap (A B C a : ℝ) (hA : A ≠ 0) :
    loss A B C a - loss A B C (B / A) = A * (a - B / A) ^ 2 := by
  unfold loss
  field_simp
  ring

theorem leave_one_direction_out (A B Aj Bj : ℝ)
    (hA : A ≠ 0) (hAj : A - Aj ≠ 0) :
    (B - Bj) / (A - Aj) - B / A = (B / A * Aj - Bj) / (A - Aj) := by
  field_simp
  <;> ring

theorem positive_fit_minimizes (A B C a : ℝ) (hA : 0 < A) :
    loss A B C (B / A) ≤ loss A B C a := by
  have h := loss_gap A B C a (ne_of_gt hA)
  have hn := mul_nonneg (le_of_lt hA) (sq_nonneg (a - B / A))
  linarith

theorem fit_retains_sign (A B : ℝ) (hA : 0 < A) (hB : 0 < B) :
    0 < B / A := div_pos hB hA

/-- In compatible symmetric columns the completion cancels the prior scale. -/
theorem measured_entry_unchanged (p y a : ℝ) :
    a * p + (y - a * p) = y := by
  ring

end GprOptim.CurvaturePriorScale
