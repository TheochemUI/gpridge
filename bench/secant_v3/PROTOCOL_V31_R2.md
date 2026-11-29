# Secant v3.1 r2 analysis clause

The arm matrix, ABBA order, six systems, six seeds, force tolerance,
wall limit, certification rule, system-level median rule, gross-savings
rule, net-savings rule, and one-sided rank test are unchanged.

A null band energy is a typed `null_band_energy` outcome. The row is a
failure for its arm and contributes positive infinity to the rank test.
Each such row is one replacement for reporting purposes. A system and
arm with more than two replacements is `INCONCLUSIVE` under every rule.
Null outcomes are reported by arm and system.

A wall-limit outcome or nonzero exit remains inconclusive and cannot
produce a win. A certified outcome requires saddle index one.

Peak anonymous resident memory is the only memory gate. It is sampled
inside each timed process from that process's own status record.
Maximum resident set size and the high-water virtual-memory report are
descriptive only.

## Pre-registered median rule

The pre-registered text:

- An enabled arm is a win only when it does not reduce the number of
  certified convergences and its paired median true-force-call delta is
  below zero.
- Report the consistency arm on its own. Its extra HVP call is justified
  only when the calls saved later exceed the probes spent.

Amendment. The following paragraph was added after the panel had
been measured. Recomputed verdicts are unchanged. The CSV files and
`results.md` are unchanged.

Timeouts count as misses ranked at +inf (equivalent to budget+1 for
MWU). A row with timeout 1 is a miss even when its band energy is
null. Two misses are a tie: their call delta is 0, not the
indeterminate gap of +inf minus +inf.

## Archive hashes

`raw_solver_output_sha256` is the hash of solver stdout before path
scrubbing. `scrubbed_log_sha256.csv` is the hash of each scrubbed
stdout, stderr, command, and band file in the log archive.

The build-B revision is identified in
`bench/secant_v3_1/session-r2-full/BUILD_IDENTITY.md`.
