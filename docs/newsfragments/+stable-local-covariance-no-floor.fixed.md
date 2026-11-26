The local HS-SVD posterior covariance no longer runs the certified Schur floor
when `--stable-posterior-variance` is on. The stable reduction marks an entry
it cannot certify with NaN for its caller to refuse, and the floor had turned
that NaN into `+inf` and counted it in the process-wide floor totals before the
refusal.
