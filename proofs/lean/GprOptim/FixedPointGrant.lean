/-
  MODEL, not a whole-algorithm proof: this file formalizes only the
  grant BOOKKEEPING of GPNEB.cpp's fixed_point_mmf_grants (spent-set
  monotonicity within an information state, strict growth per grant,
  and the resulting bound: at most one grant per distinct signature
  per information state before the honest exit is the only move). The
  claims it does NOT establish -- that the C++ outer loop's grant
  sites implement these transitions, and that a granted burst's
  committed row actually resets the signature epoch -- are code
  properties owed to a loop-level gtest against the real fixed-point
  paths, tracked in the vissue trail, not to this model.
-/
import Mathlib.Data.Finset.Card

namespace GprOptim.FixedPointGrant

/-- Grant bookkeeping: the signatures whose one-shot grant is spent in
    the current information state. -/
structure State where
  spent : Finset Nat

/-- One grant attempt: fires only for an unspent signature. -/
def grant (s : State) (sig : Nat) : Option State :=
  if sig ∈ s.spent then none else some ⟨insert sig s.spent⟩

/-- New training information resets the spent set (the signature set
    is only meaningful within one information state). -/
def learn (_ : State) : State := ⟨∅⟩

/-- A successful grant strictly grows the spent set. -/
theorem grant_card_lt {s s' : State} {sig : Nat}
    (h : grant s sig = some s') : s.spent.card < s'.spent.card := by
  unfold grant at h
  by_cases hmem : sig ∈ s.spent
  · simp [hmem] at h
  · simp only [hmem, if_false, Option.some.injEq] at h
    subst h
    simpa using Finset.card_lt_card (Finset.ssubset_insert hmem)

/-- A successful grant never fires twice for one signature within an
    information state: the granted signature is spent afterwards. -/
theorem grant_spends {s s' : State} {sig : Nat}
    (h : grant s sig = some s') : sig ∈ s'.spent := by
  unfold grant at h
  by_cases hmem : sig ∈ s.spent
  · simp [hmem] at h
  · simp only [hmem, if_false, Option.some.injEq] at h
    subst h
    exact Finset.mem_insert_self _ _

/-- Run a list of grant attempts, all of which must fire. -/
def runGrants : State → List Nat → Option State
  | s, [] => some s
  | s, sig :: rest =>
      match grant s sig with
      | none => none
      | some s' => runGrants s' rest

/-- Each successful run grows the spent set by at least the number of
    grants fired. -/
theorem runGrants_card {sigs : List Nat} :
    ∀ {s s' : State}, runGrants s sigs = some s' →
      s.spent.card + sigs.length ≤ s'.spent.card := by
  induction sigs with
  | nil =>
      intro s s' h
      simp only [runGrants, Option.some.injEq] at h
      subst h
      simp
  | cons sig rest ih =>
      intro s s' h
      simp only [runGrants] at h
      cases hg : grant s sig with
      | none => simp [hg] at h
      | some s1 =>
          simp only [hg] at h
          have h1 : s.spent.card + 1 ≤ s1.spent.card := grant_card_lt hg
          have h2 : s1.spent.card + rest.length ≤ s'.spent.card := ih h
          have : s.spent.card + (rest.length + 1) ≤
              s1.spent.card + rest.length := by omega
          simpa [List.length_cons] using this.trans h2

/-- The bound the mechanism promises: an information state whose
    signatures all come from a universe `U` fires at most `U.card`
    grants before every signature is spent and the honest exit is the
    only move left. -/
theorem grants_bounded {sigs : List Nat} {U : Finset Nat} {s' : State}
    (h : runGrants ⟨∅⟩ sigs = some s')
    (hsub : s'.spent ⊆ U) :
    sigs.length ≤ U.card := by
  have hcard := runGrants_card h
  simp only [Finset.card_empty, Nat.zero_add] at hcard
  exact hcard.trans (Finset.card_le_card hsub)

end GprOptim.FixedPointGrant
