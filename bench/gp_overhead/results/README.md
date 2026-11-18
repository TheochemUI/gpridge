# GP overhead benchmark results

## Run identity

- benchmark SHA: `d715acb8d1e7de67db27cb1cce37649810400d1c`
- Zenodo archive SHA-256: `d34a9b057e8c4eeb818b1feaae129d08f05924f8eaf439d41c1697700c52e2d4`
- UMA checkpoint SHA-256: `07068e9c76702ca173d13155095f2117c1b327ec228557e64cd2709c777b824a`
- canonical argv SHA-256: `790c213d0faf04134e431832847e3e9bd45aa50c34f5c654a7551818912738b0`
- CPU model: `Intel(R) Xeon(R) Processor`
- C++ compiler: `g++ 13.3.0`
- BLAS/LAPACK links: `none listed by ldd`

## Control gate

- required line: `cells 44/44 calls 1881/1881 differing 0`
- observed gate pass: `False`
- Grignard control timeout observed: `True`
- mismatch explanation: The Grignard search path is deterministic: both controls have 48 calls and the same band hash. Both IRC certifications reached the 600 s wall limit; their timeout-limited IRC records contain different reverse-call counts, which causes the record-hash mismatch.

## Acceptance criteria verdict

- final acceptance verdict: `False`
- wall criterion pass: `False` (median base-optin search delta = 101.197s; default range = 590.393s; optin range = 204.118s)
- saddle criterion pass: `True` (264/264)
- certificate criterion pass: `False`
- calls criterion pass: `True` (default total = 11763, opt-in total = 11389)
- timeout/crash/missing-artifact criterion pass: `False`

## Pooled statistical tests

| Quantity | Default median | Opt-in median | Test | p-value |
|---|---:|---:|---|---:|
| success | 263/264 | 264/264 | Fisher two-sided | 1 |
| force calls | 39 | 39 | Mann-Whitney (tie-corrected, two-sided) | 0.988158 |
| GP phase time (s) | 2.01516 | 1.74924 | Mann-Whitney (tie-corrected, two-sided) | 0.104267 |
| potential/oracle time (s) | 1.07782 | 1.07873 | Mann-Whitney (tie-corrected, two-sided) | 0.973376 |
| wall time (s) | 8.9 | 8.7 | Mann-Whitney (tie-corrected, two-sided) | 0.661061 |

Per-cell test rows and U statistics are in `verdict_table.csv`; all run records are in `records/*.csv`.
