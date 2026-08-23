/-
  GP-OCINEB exhausted-recovery lease: a rejected seed is not new
  information; a min-mode true-PES probe is.
-/

namespace GprOptim.OcinebLease

/-- Discrete lease state after an MMF reject. Positions and actions are
    identifiers; `localRev` counts true-PES observations in the climbing-image
    chart. -/
structure LeaseState where
  pos : Nat
  localRev : Nat
  action : Nat
  deriving DecidableEq, Repr

/-- Same climbing-image geometry and same dimer probe. -/
def replay (s0 s : LeaseState) : Prop :=
  s.pos = s0.pos ∧ s.action = s0.action

/-- A far-band oracle leaves the CI chart unchanged. -/
def farBand (s0 s : LeaseState) : Prop :=
  s.pos = s0.pos ∧ s.localRev = s0.localRev ∧ s.action = s0.action

/-- Min-mode probe: a new true-PES point along the rejected mode. -/
def minModeProbe (s0 s : LeaseState) : Prop :=
  s.pos ≠ s0.pos ∧ s.localRev = s0.localRev + 1

/-- Current (deadlocking) certificate: growth is ready, but the seed must move. -/
def certifyCurrent (growthReady : Bool) (s0 s : LeaseState) : Prop :=
  growthReady = true ∧ ¬ replay s0 s

/-- Repaired certificate: a completed min-mode probe is information. -/
def certifyRepaired (growthReady probe : Bool) (s0 s : LeaseState) : Prop :=
  growthReady = true ∧ (probe = true ∨ ¬ replay s0 s)

/-- Far-band steps remain replays of the rejected seed. -/
theorem farBand_replay {s0 s : LeaseState} (h : farBand s0 s) :
    replay s0 s :=
  And.intro h.1 h.2.2

/-- The current certificate never fires on a far-band-only trajectory. -/
theorem current_deadlock {s0 s : LeaseState} {g : Bool}
    (h : farBand s0 s) :
    ¬ certifyCurrent g s0 s := fun hc =>
  hc.2 (farBand_replay h)

/-- A min-mode probe is not a seed replay. -/
theorem minModeProbe_not_replay {s0 s : LeaseState}
    (h : minModeProbe s0 s) : ¬ replay s0 s := fun hr =>
  h.1 hr.1

/-- One min-mode probe certifies the repaired lease. -/
theorem repaired_live {s0 s : LeaseState}
    (_h : minModeProbe s0 s) :
    certifyRepaired true true s0 s :=
  And.intro rfl (Or.inl rfl)

/-- Growth-ready far-band samples still fail the current certificate. -/
theorem current_ignores_far_band_growth {s0 s : LeaseState}
    (h : farBand s0 s) :
    ¬ certifyCurrent true s0 s :=
  current_deadlock (g := true) h

/-- The repaired certificate remains closed until a probe or a real move. -/
theorem repaired_closed_without_probe {s0 s : LeaseState}
    (h : farBand s0 s) :
    ¬ certifyRepaired true false s0 s := fun hc =>
  match hc.2 with
  | Or.inl hp => nomatch hp
  | Or.inr hnr => hnr (farBand_replay h)

end GprOptim.OcinebLease
