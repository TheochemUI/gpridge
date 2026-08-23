/-
  Band-wide MEP recovery target selection: the recovery search set
  must equal the accept certificate's set. `selectBand` models
  `selectLargestFailingBandPerpendicularForce` (GPNEB.cpp): over the
  interior images' perpendicular residuals, pick the largest one at or
  above tolerance. The theorems pin the three contract points: no
  target iff no violator, a returned target is a maximal violator, and
  widening the search set from the CI-adjacent pair to the whole band
  never returns a smaller residual -- so the certificate can never be
  blocked by an image the recovery cannot see.
-/
import Mathlib.Data.List.MinMax
import Mathlib.Data.Real.Basic

namespace GprOptim.BandRecovery

/-- Interior image rows: (image index, perpendicular residual). -/
abbrev Row := Nat × ℝ

/-- Rows at or above the force tolerance. -/
noncomputable def violators (tol : ℝ) (rows : List Row) : List Row :=
  rows.filter (fun r => decide (tol ≤ r.2))

/-- The band-wide recovery target: the maximal violator. -/
noncomputable def selectBand (tol : ℝ) (rows : List Row) : Option Row :=
  (violators tol rows).argmax (·.2)

/-- No target exactly when nothing violates the tolerance. -/
theorem selectBand_eq_none_iff (tol : ℝ) (rows : List Row) :
    selectBand tol rows = none ↔ violators tol rows = [] := by
  simp [selectBand, List.argmax_eq_none]

/-- A returned target is a genuine violator drawn from the band. -/
theorem selectBand_mem {tol : ℝ} {rows : List Row} {r : Row}
    (h : r ∈ selectBand tol rows) : r ∈ rows ∧ tol ≤ r.2 := by
  have hv : r ∈ violators tol rows := List.argmax_mem h
  have := List.of_mem_filter hv
  exact ⟨List.mem_of_mem_filter hv, by simpa using this⟩

/-- A returned target is maximal among violators: no failing image is
    hidden above it. -/
theorem selectBand_maximal {tol : ℝ} {rows : List Row} {r : Row}
    (h : r ∈ selectBand tol rows) :
    ∀ q ∈ rows, tol ≤ q.2 → q.2 ≤ r.2 := by
  intro q hq hqtol
  have hqv : q ∈ violators tol rows := by
    simp [violators, List.mem_filter, hq, hqtol]
  have := List.not_lt_of_mem_argmax hqv h
  exact le_of_not_lt this

/-- Widening the search set never loses a target: any violator the
    adjacent-only search can return, the band-wide search matches or
    beats. This is the fix's contract -- the certificate's blocking
    image is always inside the recovery's reach. -/
theorem selectBand_dominates_subset {tol : ℝ} {rows sub : List Row}
    (hsub : ∀ q ∈ sub, q ∈ rows) {q : Row}
    (hq : q ∈ selectBand tol sub) :
    ∃ r, r ∈ selectBand tol rows ∧ q.2 ≤ r.2 := by
  obtain ⟨hq_mem, hq_tol⟩ := selectBand_mem hq
  have hq_rows : q ∈ rows := hsub q hq_mem
  have hq_viol : q ∈ violators tol rows := by
    simp [violators, List.mem_filter, hq_rows, hq_tol]
  cases hsel : selectBand tol rows with
  | none =>
      exfalso
      have hempty := (selectBand_eq_none_iff tol rows).mp hsel
      simp [hempty] at hq_viol
  | some r =>
      refine ⟨r, by simp [hsel], ?_⟩
      have hr : r ∈ selectBand tol rows := by simp [hsel]
      exact selectBand_maximal hr q hq_rows hq_tol

end GprOptim.BandRecovery
