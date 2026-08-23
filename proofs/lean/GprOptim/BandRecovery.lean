/-
  MODEL, not a whole-algorithm proof: `selectBand` is a list model of
  `selectLargestFailingBandPerpendicularForce` (GPNEB.cpp); the
  faithfulness of the model to the C++ is established by the gtest
  `OieMepRecoveryServicesNonAdjacentBandViolator`, not here. What this
  file proves, over the model, is the before/after content of commit
  4fe80ce1: the OLD adjacent-only selector admits a starvation state
  (quiet adjacents, failing certificate, no recovery target -- a
  concrete witness below), and the band-wide selector makes that state
  impossible: whenever the certificate has a blocking image, the
  recovery has a target at least as large.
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

/-- The OLD selector: violators drawn only from the CI-adjacent pair. -/
noncomputable def selectAdjacent (tol : ℝ) (ci : Nat) (rows : List Row) :
    Option Row :=
  selectBand tol (rows.filter (fun r =>
    decide (r.1 = ci - 1) || decide (r.1 = ci + 1)))

/-- The whole-band certificate of `bandPerpendicularForceConverged`:
    every interior residual strictly below tolerance. -/
def certificateHolds (tol : ℝ) (rows : List Row) : Prop :=
  ∀ r ∈ rows, r.2 < tol

/-- THE DEFECT, as a satisfiable state: with the adjacent-only
    selector there is a band whose certificate fails while the
    recovery returns no target -- the livelock 02_hcch ran (quiet
    adjacents at 0.01, far violator at 0.4, tolerance 0.05). -/
theorem adjacent_selector_starves :
    ∃ (tol : ℝ) (ci : Nat) (rows : List Row),
      ¬ certificateHolds tol rows ∧
        selectAdjacent tol ci rows = none := by
  refine ⟨(5 : ℝ) / 100, 3, [(2, 1 / 100), (4, 1 / 100), (5, 4 / 10)],
    ?_, ?_⟩
  · intro h
    have := h (5, 4 / 10) (by simp)
    norm_num at this
  · have h24 : ¬ ((5 : ℝ) / 100 ≤ 1 / 100) := by norm_num
    simp [selectAdjacent, selectBand, violators, List.filter, h24]

/-- THE FIX, over every state: whenever the certificate fails, the
    band-wide selector returns a target, and that target is at least
    as violating as the blocker. Starvation is impossible. -/
theorem band_selector_never_starves {tol : ℝ} {rows : List Row}
    (h : ¬ certificateHolds tol rows) :
    ∃ r, r ∈ selectBand tol rows ∧ tol ≤ r.2 := by
  simp only [certificateHolds, not_forall] at h
  obtain ⟨q, hq_mem, hq⟩ := h
  have hq_tol : tol ≤ q.2 := le_of_not_lt hq
  have hq_viol : q ∈ violators tol rows := by
    simp [violators, List.mem_filter, hq_mem, hq_tol]
  cases hsel : selectBand tol rows with
  | none =>
      exact absurd ((selectBand_eq_none_iff tol rows).mp hsel)
        (List.ne_nil_of_mem hq_viol)
  | some r =>
      have hr : r ∈ selectBand tol rows := by simp [hsel]
      exact ⟨r, hr, (selectBand_mem hr).2⟩

end GprOptim.BandRecovery
