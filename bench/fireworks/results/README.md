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

## `relCPU` and `relGPU` (0.3.0 band-refinement passes)

These are the two passes behind the 0.3.0 changelog line "Baker-24 reaches 24/24
barriers on reference". Both score 24/24 converged with every barrier inside or
adjacent to the `baker_bench.csv` reference interval:

| Pass | Converged | Reference barriers | Accepted | Mean oracle calls | Median | Mean wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| `relCPU` | 24/24 | 24/24 | 0/24 | 69.2 | 59 | 24.2 |
| `relGPU` | 24/24 | 24/24 | 0/24 | 76.0 | 63 | 34.2 |

`accepted=0/24` is the full `BAKER24_CONTRACT.org` verdict, which also demands a
wall time below the faster eOn row and an oracle-call count below Marks--Gomes
`TOTAL_RIC`. Against the call target 22 of 24 systems are over budget
(`12_ethane_h2_abstraction` and `13_hf_abstraction` are under); against the wall
target 13 of 24 are inside.

The two `*.score.txt` files carry no paired manifest because the per-cell
summaries hold only `bar`, `conv`, `device`, `label`, `nimages`, `np`, `oracle`,
`pass_id`, `rc`, and `wall`. There is no recorded argv, model hash, endpoint
hash, or source revision, and both passes record `device: cuda`, so the pass
names are the only record of the CPU/GPU split. Like the `pass*` rows below,
these do not meet the archived-input acceptance contract; `b24n_exact_all`
remains the only fully provenanced manifest.

## `baker24_v0.3.0_canonical.csv` (reproduced from the documented command)

Unlike every other record here, this one was produced by running the argv now
documented in the repository README, directly, cell by cell, on a single host:
PET-MAD v1.1.0, eight images, `gprd_zbl`, max-variance acquisition, one band
refinement, `--metatomic-deterministic true` with `CUBLAS_WORKSPACE_CONFIG` set
and the tensor runtime resolved from a single pixi environment.

**24/24 converged**, mean 76.2 oracle calls, median 63. Spot-checked against
the `relGPU` pass on three cells: `01_hcn` 2.9162/34 vs 2.9162/34, `02_hcch`
0.213058/36 vs 0.213058/36, `15_hocl` 2.1215/42 vs 2.1215/42.

The point of this file is that the README command and the recorded board now
agree. They did not before: the previously documented cell omitted about twenty
flags, including `--spring-constant 9.72` against a CLI default of `0.1`, and
named `pet-mad-s-v1.5.0.pt` where the acceptance contract pins v1.1.0. Run that
way, `02_hcch` returns 2.27 eV against a 0.209-0.210 reference interval --- a
barrier that is wrong without looking obviously wrong.

## Complete run ledger

[`baker_campaign_runs.json.gz`](baker_campaign_runs.json.gz) (gzip; see `.sha256`) inventories every
launch directory associated with a canonical Baker label in the Terra campaign
store, independent of pass naming. It contains 1,714 attempts: 1,634 complete
summary records and 80 incomplete attempts. Complete records embed the exact
cell summary, including all provenance fields available when that run was
created. Every available summary and log artifact is identified by its relative
path, byte size, and SHA-256 hash.

The ledger SHA-256 is
`5a11791c8ae69efb1630ecfcdd2cb4599f09bbf7004f3977e3b9052c26e1ee6d`.
Regenerate the uncompressed JSON with `../scripts/index_campaign_runs.py`, then `gzip -n -9 baker_campaign_runs.json` and refresh the `.sha256` sidecar; the command and the
separate roles of run ledgers and acceptance manifests are documented in
[`../README.md`](../README.md).

## Legacy convergence counts

Legacy `pass*` summaries report declared convergence but do not satisfy the
archived PET-MAD v1.1.0 acceptance contract:

| Passes | Declared | Reference barriers | Accepted | Recorded configuration |
|---|---:|---:|---:|---|
| `passC`, `passD` | 23/24 | 0/24 | 0/24 | PET-MAD-S v1.5.0, external fixtures, 18 images, force tolerance `0.0514221` |
| `passH` | 23/24 | 0/24 | 0/24 | 18 images; argv and input provenance absent |
| `passJ`, `passWM`, `passUY` | 20/24 | 0/24 | 0/24 | 18 images; argv and input provenance absent |
| `b24n_exact_all` | 8/24 | 1/24 | 0/24 | Archived PET-MAD v1.1.0 inputs and full provenance |

The legacy counts are not matched regressions: the recorded `passC` and
`passD` argv select `pet-mad-s-v1.5.0.pt` and endpoints under
`baker_neb_fixtures`, whereas the acceptance campaign pins the archived
`pet-mad-v1.1.0.pt` artifact and its endpoint hashes. The ledger retains all
records, but only a homogeneous exact-input manifest supports cross-revision
algorithm comparisons.
