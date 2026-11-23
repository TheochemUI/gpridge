# Cheap-potential prior benchmark specification

This document specifies a later benchmark campaign. It contains no timing
results and must not be used as evidence of performance.

## Protocol

- Run serially with `OPENBLAS_NUM_THREADS=1`.
- Use at least six recorded seeds per system and configuration.
- Stop each search at 600 s.
- Use a force convergence threshold of `0.0514 eV/Å`.
- Hold all non-prior search settings, starting geometries, engine versions and
  hardware fixed within each comparison.
- Record failed and timed-out searches rather than dropping them.

## Campaigns

1. Run `bench/elja/examples/hermes_nwchem` with the existing `gprd_zbl`
   profile and with a cheap-potential prior backed by either UMA-S or PET-MAD.
   The expensive oracle remains the campaign's NWChem oracle.
2. Run Baker-24 with UMA as the oracle. Compare the existing no-cheap-prior
   configuration with a tblite GFN2 cheap-potential prior.

The exact UMA-S/PET-MAD choice and all model hashes, tblite/GFN2 settings,
charge/spin settings, executable revisions, and input checksums must be written
to the campaign manifest before launch.

## Reported metrics

For every seed report:

- `oracle_calls_to_convergence`, counting only expensive-oracle evaluations;
- saddle hit/miss under the same geometry, force, and connectivity criteria;
- wall time in seconds.

Aggregate the saddle hit rate with its numerator and denominator. For
converged runs report the per-seed oracle-call and wall-time values plus robust
location and spread; keep timeout values visible. Cheap-prior evaluations must
not be included in `oracle_calls_to_convergence`.
