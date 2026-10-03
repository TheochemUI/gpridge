import Mathlib.Tactic

/-!
# Robust row weights

The Student-t scale-mixture E-step weight of a configuration whose
leave-one-geometry-out residual has squared Mahalanobis norm `z2` under a
`d`-dimensional observation model with `ν` degrees of freedom is

  w(z2) = (ν + d) / (ν + z2).

The Gaussian machinery applies it as extra noise `σ² (z2 − d) / (ν + d)`
on the row's channels (floored at zero). These lemmas pin the facts the
implementation relies on: the weight is positive, equals one exactly at the
model's own expectation `z2 = d`, decreases in the residual, and the extra
noise is nonnegative exactly when the residual exceeds its expectation.
-/

namespace GprOptim.RobustRowWeight

noncomputable def weight (ν d z2 : ℝ) : ℝ := (ν + d) / (ν + z2)

noncomputable def extraNoise (σ2 ν d z2 : ℝ) : ℝ := σ2 * (z2 - d) / (ν + d)

theorem weight_pos {ν d z2 : ℝ} (hν : 0 < ν) (hd : 0 ≤ d) (hz : 0 ≤ z2) :
    0 < weight ν d z2 := by
  unfold weight
  exact div_pos (by linarith) (by linarith)

theorem weight_at_expectation {ν d : ℝ} (hν : 0 < ν) (hd : 0 ≤ d) :
    weight ν d d = 1 := by
  unfold weight
  exact div_self (by linarith)

theorem weight_antitone {ν d a b : ℝ} (hν : 0 < ν) (hd : 0 ≤ d) (ha : 0 ≤ a)
    (hab : a ≤ b) : weight ν d b ≤ weight ν d a := by
  unfold weight
  apply div_le_div_of_nonneg_left (by linarith) (by linarith) (by linarith)

theorem weight_le_one_iff {ν d z2 : ℝ} (hν : 0 < ν) (hd : 0 ≤ d) (hz : 0 ≤ z2) :
    weight ν d z2 ≤ 1 ↔ d ≤ z2 := by
  unfold weight
  rw [div_le_one (by linarith)]
  constructor <;> intro h <;> linarith

/-- The extra noise reproduces the weight: base noise over the weight equals
the base noise plus the extra noise. -/
theorem extraNoise_reproduces_weight {σ2 ν d z2 : ℝ} (hν : 0 < ν) (hd : 0 ≤ d)
    (hz : 0 ≤ z2) :
    σ2 / weight ν d z2 = σ2 + extraNoise σ2 ν d z2 := by
  unfold weight extraNoise
  have h1 : ν + d ≠ 0 := by linarith
  have h2 : ν + z2 ≠ 0 := by linarith
  field_simp
  ring

theorem extraNoise_nonneg_iff {σ2 ν d z2 : ℝ} (hσ : 0 < σ2) (hν : 0 < ν)
    (hd : 0 ≤ d) : 0 ≤ extraNoise σ2 ν d z2 ↔ d ≤ z2 := by
  unfold extraNoise
  have h1 : 0 < ν + d := by linarith
  rw [div_nonneg_iff]
  constructor
  · rintro (⟨h, _⟩ | ⟨_, h⟩)
    · nlinarith
    · linarith
  · intro h
    left
    exact ⟨by nlinarith, h1.le⟩

end GprOptim.RobustRowWeight
