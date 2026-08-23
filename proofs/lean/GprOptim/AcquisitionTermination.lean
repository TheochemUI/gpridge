/-
  MODEL, not a whole-algorithm proof: this file formalizes the packing
  argument that bounds the number of accurate-oracle acquisitions
  (Conn-Scheinberg-Vicente, "Introduction to Derivative-Free
  Optimization", SIAM 2009, Ch. 4: a poised sample set on a bounded
  domain admits finitely many delta-separated points). The GP-OIE loop
  acquires an accurate observation only when it is at least a
  resolution delta away from every stored row (the duplicate guard on
  appendObservation / findRestorableObservationRow); the band lives in
  a bounded trust region. Under exactly those two premises the
  theorems here derive: any acquisition set is finite, its cardinality
  is bounded by the size of any delta/2-net of the domain, and an
  infinite acquisition sequence is impossible -- the outer loop
  terminates after finitely many accurate calls.

  What this file does NOT establish: that the C++ duplicate guard
  actually enforces a uniform positive separation (a code property
  owed to a gtest on the admission path), and any claim about HOW MANY
  calls short of the net bound the run takes. The unconditional
  claim "no more calls than direct optimization on the true potential
  in all cases" is FALSE -- the 02_hcch census (2842 GP-path calls vs
  1316 direct) is a recorded refutation -- so no such theorem appears.
-/
import Mathlib.Topology.MetricSpace.Pseudo.Basic
import Mathlib.Data.Set.Card
import Mathlib.Data.Set.Finite.Basic
import Mathlib.Tactic

namespace GprOptim.AcquisitionTermination

open Metric Set

variable {X : Type*} [MetricSpace X]

/-- A delta-separated set: distinct members are at least delta apart.
    This is the invariant the acquisition duplicate guard maintains on
    the stored observation rows. -/
def Separated (δ : ℝ) (s : Set X) : Prop :=
  s.Pairwise fun x y => δ ≤ dist x y

/-- Two points of a delta-separated set inside one ball of radius
    delta/2 coincide: the ball is too small to hold two of them. -/
theorem eq_of_separated_of_mem_ball {δ : ℝ} {s : Set X} {x y c : X}
    (hsep : Separated δ s) (hx : x ∈ s) (hy : y ∈ s)
    (hxc : x ∈ ball c (δ / 2)) (hyc : y ∈ ball c (δ / 2)) : x = y := by
  by_contra hne
  have hd : δ ≤ dist x y := hsep hx hy hne
  have : dist x y < δ := by
    have h1 : dist x c < δ / 2 := mem_ball.mp hxc
    have h2 : dist c y < δ / 2 := by
      have := mem_ball.mp hyc
      simpa [dist_comm] using this
    calc dist x y ≤ dist x c + dist c y := dist_triangle x c y
      _ < δ / 2 + δ / 2 := by linarith
      _ = δ := by ring
  linarith

/-- Any delta-separated set covered by a delta/2-net injects into the
    net's centers. -/
theorem exists_injOn_center {δ : ℝ} {s t : Set X}
    (hcov : s ⊆ ⋃ y ∈ t, ball y (δ / 2)) (hsep : Separated δ s) :
    ∃ c : X → X, (∀ x ∈ s, c x ∈ t) ∧ InjOn c s := by
  classical
  have hex : ∀ x ∈ s, ∃ y, y ∈ t ∧ x ∈ ball y (δ / 2) := by
    intro x hx
    have := hcov hx
    simpa [mem_iUnion] using this
  refine ⟨fun x => if h : x ∈ s then (hex x h).choose else x, ?_, ?_⟩
  · intro x hx
    simp only [dif_pos hx]
    exact (hex x hx).choose_spec.1
  · intro x hx y hy hxy
    simp only [dif_pos hx, dif_pos hy] at hxy
    have hxc : x ∈ ball (hex x hx).choose (δ / 2) :=
      (hex x hx).choose_spec.2
    have hyc : y ∈ ball (hex x hx).choose (δ / 2) := by
      rw [hxy]
      exact (hex y hy).choose_spec.2
    exact eq_of_separated_of_mem_ball hsep hx hy hxc hyc

/-- PACKING BOUND: the acquisition set is finite and no larger than
    any finite delta/2-net of the domain. -/
theorem separated_ncard_le_net {δ : ℝ} {s t : Set X}
    (ht : t.Finite) (hcov : s ⊆ ⋃ y ∈ t, ball y (δ / 2))
    (hsep : Separated δ s) : s.Finite ∧ s.ncard ≤ t.ncard := by
  obtain ⟨c, hmaps, hinj⟩ := exists_injOn_center hcov hsep
  have himg : (c '' s).Finite := ht.subset (image_subset_iff.mpr hmaps)
  have hfin : s.Finite := Finite.of_finite_image himg hinj
  exact ⟨hfin, ncard_le_ncard_of_injOn c hmaps hinj ht⟩

/-- On a totally bounded trust region every delta-separated
    acquisition set is finite. -/
theorem separated_finite_of_totallyBounded {δ : ℝ} (hδ : 0 < δ)
    {K s : Set X} (hsub : s ⊆ K) (hK : TotallyBounded K)
    (hsep : Separated δ s) : s.Finite := by
  obtain ⟨t, ht, hcov⟩ :=
    (totallyBounded_iff.mp hK) (δ / 2) (by linarith)
  exact (separated_ncard_le_net ht (hsub.trans hcov) hsep).1

/-- TERMINATION: an infinite acquisition sequence whose points stay in
    a totally bounded trust region and respect the duplicate guard's
    separation is impossible. The accurate-call loop stops after
    finitely many acquisitions. -/
theorem acquisition_terminates {δ : ℝ} (hδ : 0 < δ) {K : Set X}
    (hK : TotallyBounded K) (a : ℕ → X) (ha : ∀ n, a n ∈ K)
    (hsep : ∀ m n, m ≠ n → δ ≤ dist (a m) (a n)) : False := by
  have hinj : Function.Injective a := by
    intro m n hmn
    by_contra hne
    have hd : δ ≤ dist (a m) (a n) := hsep m n hne
    rw [hmn] at hd
    simp only [dist_self] at hd
    linarith
  have hinf : (Set.range a).Infinite :=
    Set.infinite_of_injective_forall_mem hinj (fun n => Set.mem_range_self n)
  have hsub : Set.range a ⊆ K := by
    rintro x ⟨n, rfl⟩; exact ha n
  have hsep' : Separated δ (Set.range a) := by
    rintro x ⟨m, rfl⟩ y ⟨n, rfl⟩ hne
    exact hsep m n (fun h => hne (by rw [h]))
  exact hinf (separated_finite_of_totallyBounded hδ hsub hK hsep')

end GprOptim.AcquisitionTermination
