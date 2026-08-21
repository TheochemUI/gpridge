# Hand proof

## Approach registry

- A. Order-theoretic liveness on a discrete lease state (used).
- B. Metric posterior contraction (blocked: not needed for the
  deadlock; the Uma HCN freeze is a missing observation, not a
  curvature-sign error).
- C. Full dimer ODE (blocked: the burst never left the seed).

## Proof

Write a lease state as `(p, ℓ, a)` with position `p`, CI-local
observation count `ℓ`, and probe action `a`. Replay of `s0` at `s` is
`p = p0 ∧ a = a0`. Far-band steps leave `(p, ℓ, a)` unchanged. The
seed is already observed, so a seed re-acquisition also leaves the
state unchanged.

The current certificate is `growthReady ∧ ¬replay`. After an exhausted
seed-only burst, `growthReady` may become true from a global revision
counter, but `replay` stays true because `(p, a)` is fixed. Hence the
certificate stays false, and MMF never re-leases. That is the deadlock
observed on Uma HCN: one burst at outer 56, `min curv = -15.2`,
`force_improving=0`, then `awaiting_action_change` forever while
image 18 drifts.

A min-mode probe evaluates `p0 + α n` with `α > 0` on the true PES.
Its position is not `p0`, so the resulting state is not a replay, and
`ℓ` increases. The repaired certificate `growthReady ∧ (probe ∨ ¬replay)`
is then true. One such sample reopens the lease.

HS-SVD is the curvature estimator that produced the negative mode.
It is not the defect: the mode was real. The defect is that the
controller treated that mode as a finished portfolio instead of
taking the true-PES sample along it.
