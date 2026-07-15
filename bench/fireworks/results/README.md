# Baker campaign records

Each `*.manifest.json` is generated from the per-cell FireWorks summaries by
`../scripts/summarize_launches.py`. It records the normalized full command,
common source/runtime/input provenance, cell summary hashes, endpoint hashes,
raw outcomes, and acceptance scores. The paired `*.score.txt` is the compact
human-readable view of the same results.

## `b24n_exact_all`

This pass establishes the exact archived PET-MAD input baseline for the
GP-OIE-OCINEB campaign:

- Source revision: `5850762682b107231fa03ae22bc119032ae4000d`
- Algorithm revision: `d5972f1113aca605e5054d76b59793ac2c1be409`
- rgpot revision: `caf0260dfbda81fcff4e0939077663a83bd290be`
- Runtime manifest: `8cb73393ce586ca54c69a05a2676166acc4e1d7f8185c294d2514b58717d2cce`
- Configuration: 8 images, raw PET-MAD, one orientation, strict provider
  determinism, MAP/SCG/LOO, HS-SVD, TPE acquisition, rho trust, measured
  fixed-point steps, MMF perturbation `0.05`, and no fixed-point or hook
  reparameterization
- Outcome: 8/24 declared converged and 0/24 met the combined barrier, wall-time,
  and force-call contract

The exact records are
[`b24n_exact_all.manifest.json`](b24n_exact_all.manifest.json) and
[`b24n_exact_all.score.txt`](b24n_exact_all.score.txt).

## Complete run ledger

[`baker_campaign_runs.json`](baker_campaign_runs.json) inventories every
launch directory associated with a canonical Baker label in the Terra campaign
store, independent of pass naming. It contains 1,710 attempts: 1,630 complete
summary records and 80 incomplete attempts. Complete records embed the exact
cell summary, including all provenance fields available when that run was
created. Every available summary and log artifact is identified by its relative
path, byte size, and SHA-256 hash.

The ledger SHA-256 is
`77432d6c3feb05cee3bf9ae72b110069c067effafbd92a41fcc11fd8e4797393`.
Regenerate it with `../scripts/index_campaign_runs.py`; the command and the
separate roles of run ledgers and acceptance manifests are documented in
[`../README.md`](../README.md).
