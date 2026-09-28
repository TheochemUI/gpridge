import Mathlib.Tactic

namespace GprOptim.RitzRefinement

/-- A centered action of a cubic force has a quadratic step error. -/
def action (curvature quartic step : ℝ) : ℝ := curvature + quartic * step ^ 2

theorem richardson_recovers_curvature (curvature quartic step : ℝ) :
    (4 * action curvature quartic (step / 2) -
      action curvature quartic step) / 3 = curvature := by
  unfold action
  ring

/-- A rejected refined upper bound sets a stricter coarse retry threshold. -/
theorem unchanged_pair_not_retried (coarse upper resolution : ℝ)
    (h_upper : 0 ≤ upper) (h_resolution : 0 ≤ resolution) :
    ¬ coarse + resolution < min 0 (coarse - upper - resolution) := by
  have h := min_le_right (0 : ℝ) (coarse - upper - resolution)
  linarith

/-- This condition schedules a measurement; it does not certify its result. -/
theorem resolved_discrepancy_retries (candidate coarse upper resolution : ℝ)
    (h_coarse : coarse - upper - resolution ≤ 0)
    (h_improvement : candidate + resolution < coarse - upper - resolution) :
    candidate + resolution < min 0 (coarse - upper - resolution) := by
  simpa only [min_eq_right h_coarse] using h_improvement

end GprOptim.RitzRefinement
