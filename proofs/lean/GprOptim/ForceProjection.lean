import Mathlib.Tactic

/-! A directional force target must be divided by the dual of the chosen
physical force norm. The atom-block proof uses Cauchy--Schwarz bounds for
each block and then the triangle inequality across blocks. -/

namespace GprOptim.ForceProjection

open scoped BigOperators

theorem block_projection_bound {n : ℕ} (dots lengths : Fin n → ℝ) (t : ℝ)
    (bounded : ∀ i, |dots i| ≤ lengths i * t) :
    |∑ i, dots i| ≤ (∑ i, lengths i) * t := by
  calc
    |∑ i, dots i| ≤ ∑ i, |dots i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, lengths i * t := Finset.sum_le_sum (fun i _ => bounded i)
    _ = (∑ i, lengths i) * t := (Finset.sum_mul _ _ _).symm

theorem dual_target_suffices (projection dual force target : ℝ)
    (hdual : 0 < dual) (hbound : |projection| ≤ dual * force)
    (hforce : force ≤ target / dual) : |projection| ≤ target := by
  calc
    |projection| ≤ dual * force := hbound
    _ ≤ dual * (target / dual) := mul_le_mul_of_nonneg_left hforce hdual.le
    _ = target := mul_div_cancel₀ target (ne_of_gt hdual)

theorem normalized_collective_mode_changes_the_target (t : ℝ) (ht : 0 < t) :
    (3 / 5 : ℝ) ^ 2 + (4 / 5 : ℝ) ^ 2 = 1 ∧
      (3 / 5 : ℝ) * t + (4 / 5 : ℝ) * t > t ∧
      (3 / 5 : ℝ) * (5 * t / 7) + (4 / 5 : ℝ) * (5 * t / 7) = t := by
  constructor
  · norm_num
  constructor
  · linarith
  · ring

end GprOptim.ForceProjection
