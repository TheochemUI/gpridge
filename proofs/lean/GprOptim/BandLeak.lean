/-
  The chord-tangent leak of the band certificate: its leading term, what
  halving the ridge segments does to it, the derived floor of the
  equidistribution monitor, and why the leak bound is a separate condition.
  Companion of scripts/derive_leak_discretisation_error.py.
-/

import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

open Real

noncomputable section

namespace GprOptim

/-- Leading term of the chord leak next to a saddle of curvature `lam`
along a path of curvature `kappa` at spacing `h`: `(1/2) lam kappa h^2`. -/
def leakLeading (lam kappa h : ℝ) : ℝ := (1 / 2) * lam * kappa * h ^ 2

/-- Halving the spacing at the ridge quarters the leading leak. -/
theorem leakLeading_half (lam kappa h : ℝ) :
    leakLeading lam kappa (h / 2) = leakLeading lam kappa h / 4 := by
  unfold leakLeading; ring

/-- The equidistribution floor `2 tol / L` is the monitor at which one
segment of the whole length `L` carries exactly the tolerance. -/
theorem monitor_floor_exact (tol L : ℝ) (hL : L ≠ 0) :
    (2 * tol / L) * L / 2 = tol := by
  field_simp

/-- The old rule `residual ≤ leak + tol` is satisfied by an on-path image
(residual = leak) for every leak, however large. -/
theorem old_rule_admits_any_leak (leak tol : ℝ) (htol : 0 ≤ tol) :
    leak ≤ leak + tol := by linarith

/-- The leak condition refuses a band whose leak exceeds the tolerance. -/
theorem leak_condition_refuses (leak tol : ℝ) (h : tol < leak) : ¬ leak ≤ tol := by
  linarith

/-- On a circular arc a force `F` parallel to the true tangent projects to
`F cos(φ/2)` along the chord and `F sin(φ/2)` across it, and the across
component equals the along component times `tan(φ/2)`: the leak is
recovered from the measured along-chord force alone. -/
theorem leak_from_along_component (F phi : ℝ) (hc : cos (phi / 2) ≠ 0) :
    F * sin (phi / 2) = (F * cos (phi / 2)) * tan (phi / 2) := by
  rw [tan_eq_sin_div_cos]
  field_simp
  ring

end GprOptim
