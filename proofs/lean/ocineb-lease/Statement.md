# Statement

After a GP-OCINEB MMF burst reports `RecoveryPortfolioExhausted` on a
negative-curvature mode whose only scored phase is the climbing-image
seed, the controller must acquire one new true-PES sample along that
min-mode. A replay of the identical seed geometry with an unchanged
CI-local posterior is not new information and must not re-fire MMF.
A new true-PES observation that is not the seed is new information
and must reopen the lease.

## Objects

- A lease state carries a seed position id, a CI-local observation
  count, and a dimer-probe action id.
- A replay is the conjunction of equal seed position and equal probe
  action.
- Far-band acquisition increments a global counter but not the
  CI-local count.
- A min-mode probe increments the CI-local count and is not the seed.

## Claims

1. If certification requires `¬replay` and the only permitted
   acquisitions are the already-observed seed or far-band images, then
   the lease never certifies.
2. A min-mode probe is not a replay and increments the local count.
3. Certification on a changed local count (or on a completed min-mode
   probe) is live: one probe suffices to certify.
