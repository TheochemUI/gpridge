import Mathlib.Tactic

set_option autoImplicit false

namespace ConditionedForceResolution

/-- Assimilating one noisy force measurement cannot increase its variance. -/
theorem variance_contracts (v r : ℝ) (hv : 0 ≤ v) (hr : 0 < r) :
    v * r / (v + r) ≤ v := by
  apply (div_le_iff₀ (by linarith : 0 < v + r)).2
  nlinarith [sq_nonneg v]

/-- The conditioned latent variance lies below the measurement variance. -/
theorem variance_below_noise (v r : ℝ) (hv : 0 ≤ v) (hr : 0 < r) :
    v * r / (v + r) ≤ r := by
  apply (div_le_iff₀ (by linarith : 0 < v + r)).2
  nlinarith [sq_nonneg r]

/-- Conditioning contracts the scalar innovation without refitting a kernel. -/
theorem residual_contracts (v r e : ℝ) (hv : 0 ≤ v) (hr : 0 < r)
    (he : 0 ≤ e) : r / (v + r) * e ≤ e := by
  have factor : r / (v + r) ≤ 1 :=
    (div_le_one (by linarith : 0 < v + r)).2 (by linarith)
  simpa using mul_le_mul_of_nonneg_right factor he

end ConditionedForceResolution
