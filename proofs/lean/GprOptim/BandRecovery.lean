/-
  MODEL, not a whole-algorithm proof: `selectBand` is a list model of
  `selectLargestFailingBandPerpendicularForce` (GPNEB.cpp); the
  faithfulness of the model to the C++ is established by the gtest
  `OieMepRecoveryServicesNonAdjacentBandViolator`, not here. What this
  file proves, over the model, is the before/after content of commit
  4fe80ce1: the OLD adjacent-only selector admits a starvation state
  (quiet adjacents, failing certificate, no recovery target -- a
  concrete computable witness below), and the band-wide selector makes
  that state impossible: whenever the certificate has a blocking
  image, the recovery has a target at least as violating.

  The model is generic over the residual order: `ℝ` instantiates the
  code model; the starvation witness runs on `ℕ` (milli-unit
  residuals) where the kernel can decide it outright.
-/
import Mathlib.Data.List.MinMax
import Mathlib.Data.Real.Basic

namespace GprOptim.BandRecovery

variable {β : Type*} [LinearOrder β]

/-- Interior image rows: (image index, perpendicular residual). -/
abbrev Row (β : Type*) := Nat × β

/-- Rows at or above the force tolerance. -/
def violators [DecidableRel ((· ≤ ·) : β → β → Prop)] (tol : β)
    (rows : List (Row β)) : List (Row β) :=
  rows.filter (fun r => decide (tol ≤ r.2))

/-- The band-wide recovery target: the maximal violator. -/
def selectBand [DecidableRel ((· ≤ ·) : β → β → Prop)] (tol : β)
    (rows : List (Row β)) : Option (Row β) :=
  (violators tol rows).argmax (·.2)

/-- The OLD selector: violators drawn only from the CI-adjacent pair. -/
def selectAdjacent [DecidableRel ((· ≤ ·) : β → β → Prop)] (tol : β)
    (ci : Nat) (rows : List (Row β)) : Option (Row β) :=
  selectBand tol (rows.filter (fun r =>
    decide (r.1 = ci - 1) || decide (r.1 = ci + 1)))

/-- The whole-band certificate of `bandPerpendicularForceConverged`:
    every interior residual strictly below tolerance. -/
def certificateHolds (tol : β) (rows : List (Row β)) : Prop :=
  ∀ r ∈ rows, r.2 < tol

variable [DecidableRel ((· ≤ ·) : β → β → Prop)]

/-- No target exactly when nothing violates the tolerance. -/
theorem selectBand_eq_none_iff (tol : β) (rows : List (Row β)) :
    selectBand tol rows = none ↔ violators tol rows = [] := by
  simp [selectBand, List.argmax_eq_none]

/-- A returned target is a genuine violator drawn from the band. -/
theorem selectBand_mem {tol : β} {rows : List (Row β)} {r : Row β}
    (h : r ∈ selectBand tol rows) : r ∈ rows ∧ tol ≤ r.2 := by
  have hv : r ∈ violators tol rows := List.argmax_mem h
  have := List.of_mem_filter hv
  exact ⟨List.mem_of_mem_filter hv, by simpa using this⟩

/-- A returned target is maximal among violators: no failing image is
    hidden above it. -/
theorem selectBand_maximal {tol : β} {rows : List (Row β)} {r : Row β}
    (h : r ∈ selectBand tol rows) :
    ∀ q ∈ rows, tol ≤ q.2 → q.2 ≤ r.2 := by
  intro q hq hqtol
  have hqv : q ∈ violators tol rows := by
    simp [violators, List.mem_filter, hq, hqtol]
  exact le_of_not_lt (List.not_lt_of_mem_argmax hqv h)

/-- Widening the search set never loses a target: any violator the
    adjacent-only search can return, the band-wide search matches or
    beats. -/
theorem selectBand_dominates_subset {tol : β} {rows sub : List (Row β)}
    (hsub : ∀ q ∈ sub, q ∈ rows) {q : Row β}
    (hq : q ∈ selectBand tol sub) :
    ∃ r, r ∈ selectBand tol rows ∧ q.2 ≤ r.2 := by
  obtain ⟨hq_mem, hq_tol⟩ := selectBand_mem hq
  have hq_viol : q ∈ violators tol rows := by
    simp [violators, List.mem_filter, hsub q hq_mem, hq_tol]
  cases hsel : selectBand tol rows with
  | none =>
      exact absurd ((selectBand_eq_none_iff tol rows).mp hsel)
        (List.ne_nil_of_mem hq_viol)
  | some r =>
      have hr : r ∈ selectBand tol rows := by
        simp [Option.mem_def, hsel]
      exact ⟨r, rfl, selectBand_maximal hr q (hsub q hq_mem) hq_tol⟩

/-- THE FIX, over every state: whenever the certificate fails, the
    band-wide selector returns a target that is at least as violating
    as the tolerance. Starvation is impossible. -/
theorem band_selector_never_starves {tol : β} {rows : List (Row β)}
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
      have hr : r ∈ selectBand tol rows := by
        simp [Option.mem_def, hsel]
      exact ⟨r, rfl, (selectBand_mem hr).2⟩

/-- THE DEFECT, as a computable witness (residuals in milli-eV/A so
    the order is `ℕ` and the kernel can decide it): with the
    adjacent-only selector there is a band whose certificate fails
    while the recovery returns no target -- the shape of the 02_hcch
    livelock (quiet adjacents at 10, far violator at 400, tolerance
    50, climbing image 3). -/
theorem adjacent_selector_starves :
    ∃ (tol : ℕ) (ci : Nat) (rows : List (Row ℕ)),
      ¬ certificateHolds tol rows ∧
        selectAdjacent tol ci rows = none := by
  refine ⟨50, 3, [(2, 10), (4, 10), (5, 400)], ?_, by decide⟩
  intro h
  exact absurd (h (5, 400) (by simp)) (by decide)

end GprOptim.BandRecovery
