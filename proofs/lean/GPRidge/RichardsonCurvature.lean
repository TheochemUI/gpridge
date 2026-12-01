/-
  Richardson-resolved transverse curvature.

  Along a unit direction through the dimer midpoint the force component is
  a polynomial in the displacement.  The central difference at separation
  h drops every even power, and the Richardson combination of the
  separations h and 2h recovers the linear coefficient exactly through the
  quartic force term.  The error estimate (c(2h) - c(h))/3 is exactly the
  h^2 truncation term of the single-separation estimate.
-/

import Mathlib.Tactic

noncomputable section

/-- Force component along the direction, as a polynomial in the displacement. -/
def forceModel (F0 c b d e : ℝ) (s : ℝ) : ℝ :=
  F0 + c * s + b * s ^ 2 + d * s ^ 3 + e * s ^ 4

/-- Central-difference curvature at separation h. -/
def centralCurvature (F : ℝ → ℝ) (h : ℝ) : ℝ := (F h - F (-h)) / (2 * h)

/-- The central difference carries the linear coefficient plus the cubic
    truncation term; even powers cancel. -/
theorem centralCurvature_forceModel (F0 c b d e h : ℝ) (hh : h ≠ 0) :
    centralCurvature (forceModel F0 c b d e) h = c + d * h ^ 2 := by
  unfold centralCurvature forceModel
  field_simp
  ring

/-- Richardson extrapolation of the separations h and 2h is exact for the
    quartic force model. -/
theorem richardson_exact (F0 c b d e h : ℝ) (hh : h ≠ 0) :
    (4 * centralCurvature (forceModel F0 c b d e) h
      - centralCurvature (forceModel F0 c b d e) (2 * h)) / 3 = c := by
  have h2 : (2 * h) ≠ 0 := mul_ne_zero two_ne_zero hh
  rw [centralCurvature_forceModel F0 c b d e h hh,
    centralCurvature_forceModel F0 c b d e (2 * h) h2]
  ring

/-- The estimate (c(2h) - c(h))/3 is the truncation term of c(h). -/
theorem richardson_estimate (F0 c b d e h : ℝ) (hh : h ≠ 0) :
    (centralCurvature (forceModel F0 c b d e) (2 * h)
      - centralCurvature (forceModel F0 c b d e) h) / 3 = d * h ^ 2 := by
  have h2 : (2 * h) ≠ 0 := mul_ne_zero two_ne_zero hh
  rw [centralCurvature_forceModel F0 c b d e h hh,
    centralCurvature_forceModel F0 c b d e (2 * h) h2]
  ring

/-- Forward-difference curvature at separation h (one measured side). -/
def forwardCurvature (F : ℝ → ℝ) (h : ℝ) : ℝ := (F h - F 0) / h

/-- The forward difference of the quadratic force model carries the linear
    coefficient plus the first-order truncation term b h. -/
theorem forwardCurvature_quadratic (F0 c b h : ℝ) (hh : h ≠ 0) :
    forwardCurvature (forceModel F0 c b 0 0) h = c + b * h := by
  unfold forwardCurvature forceModel
  field_simp
  ring

/-- The forward Richardson combination 2 c_f(h) - c_f(2h) is exact for the
    quadratic force model, and c_f(2h) - c_f(h) is the truncation term. -/
theorem forward_richardson_exact (F0 c b h : ℝ) (hh : h ≠ 0) :
    2 * forwardCurvature (forceModel F0 c b 0 0) h
      - forwardCurvature (forceModel F0 c b 0 0) (2 * h) = c := by
  have h2 : (2 * h) ≠ 0 := mul_ne_zero two_ne_zero hh
  rw [forwardCurvature_quadratic F0 c b h hh,
    forwardCurvature_quadratic F0 c b (2 * h) h2]
  ring

theorem forward_richardson_estimate (F0 c b h : ℝ) (hh : h ≠ 0) :
    forwardCurvature (forceModel F0 c b 0 0) (2 * h)
      - forwardCurvature (forceModel F0 c b 0 0) h = b * h := by
  have h2 : (2 * h) ≠ 0 := mul_ne_zero two_ne_zero hh
  rw [forwardCurvature_quadratic F0 c b h hh,
    forwardCurvature_quadratic F0 c b (2 * h) h2]
  ring

/-- A sign certified against the estimate is the sign of the coefficient:
    if the extrapolated value exceeds the estimate in magnitude and the
    true value differs from it by at most that estimate, they share a sign. -/
theorem sign_certified {cR delta c : ℝ}
    (herr : |cR - c| ≤ delta) (hpos : delta < cR) : 0 < c := by
  have := abs_le.mp herr
  linarith [this.1, this.2]

theorem sign_certified_neg {cR delta c : ℝ}
    (herr : |cR - c| ≤ delta) (hneg : cR < -delta) : c < 0 := by
  have := abs_le.mp herr
  linarith [this.1, this.2]

end
