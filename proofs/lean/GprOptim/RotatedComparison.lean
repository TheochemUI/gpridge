import Mathlib.Tactic

namespace GprOptim.RotatedComparison

open scoped BigOperators

/-- The entrywise envelope of a congruence uses absolute rotation entries.
This is the (i,j) entry of |Uᵀ D U| ≤ |U|ᵀ E |U|, without requiring
orthogonality. The hypothesis is the supplied error envelope. -/
theorem congruence_envelope {n m : Type*} [Fintype n]
    (U : n → m → ℝ) (D E : n → n → ℝ)
    (error : ∀ k l, |D k l| ≤ E k l) (i j : m) :
    |∑ k, ∑ l, U k i * D k l * U l j| ≤
      ∑ k, ∑ l, |U k i| * E k l * |U l j| := by
  calc
    _ ≤ ∑ k, |∑ l, U k i * D k l * U l j| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k, ∑ l, |U k i * D k l * U l j| := by
      apply Finset.sum_le_sum
      intro k _
      exact Finset.abs_sum_le_sum_abs _ _
    _ ≤ _ := by
      apply Finset.sum_le_sum
      intro k _
      apply Finset.sum_le_sum
      intro l _
      simp only [abs_mul]
      exact mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left (error k l) (abs_nonneg _)) (abs_nonneg _)

/-- Every coupling to the unresolved block is transported, including the
coupling to a complete resolved tail whose entries obey C. -/
theorem coupling_envelope {n : Type*} [Fintype n]
    (b c u : n → ℝ) (error : ∀ k, |b k| ≤ c k) :
    |∑ k, b k * u k| ≤ ∑ k, c k * |u k| := by
  calc
    _ ≤ ∑ k, |b k * u k| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ _ := by
      apply Finset.sum_le_sum
      intro k _
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right (error k) (abs_nonneg _)

/-- For a nonnegative congruence bound, an upper Gram bound converts it to
the original coordinates. The norm arguments denote squared norms. -/
theorem positive_gram_bound (q bound original transformed defect : ℝ)
    (hb : 0 ≤ bound) (hd : 0 ≤ defect)
    (metric : original ≤ (1 + defect) * transformed)
    (lower : bound * transformed ≤ q) :
    bound / (1 + defect) * original ≤ q := by
  have denom : 0 < 1 + defect := by linarith
  have factor : 0 ≤ bound / (1 + defect) := div_nonneg hb (le_of_lt denom)
  have scaled := mul_le_mul_of_nonneg_left metric factor
  have cancel : bound / (1 + defect) * (1 + defect) = bound :=
    div_mul_cancel₀ _ (ne_of_gt denom)
  calc
    _ ≤ bound / (1 + defect) * ((1 + defect) * transformed) := scaled
    _ = bound * transformed := by rw [← mul_assoc, cancel]
    _ ≤ q := lower

/-- A negative bound uses the lower Gram bound; using the upper bound
would overstate the lower curvature. A defect below one is essential. -/
theorem negative_gram_bound (q bound original transformed defect : ℝ)
    (hb : bound ≤ 0) (hd : defect < 1)
    (metric : (1 - defect) * transformed ≤ original)
    (lower : bound * transformed ≤ q) :
    bound / (1 - defect) * original ≤ q := by
  have denom : 0 < 1 - defect := by linarith
  have factor : bound / (1 - defect) ≤ 0 := div_nonpos_of_nonpos_of_nonneg hb (le_of_lt denom)
  have scaled := mul_le_mul_of_nonpos_left metric factor
  have cancel : bound / (1 - defect) * (1 - defect) = bound :=
    div_mul_cancel₀ _ (ne_of_gt denom)
  calc
    _ ≤ bound / (1 - defect) * ((1 - defect) * transformed) := scaled
    _ = bound * transformed := by rw [← mul_assoc, cancel]
    _ ≤ q := lower

end GprOptim.RotatedComparison
