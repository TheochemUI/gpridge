Both search drivers use the same posterior variance calculation. The GP
retains small positive variances and checks the sign of each diagonal before
reporting uncertainty. Remove `--stable-posterior-variance` and the
`stable_posterior_variance` TOML key from input files. The wire schema
reserves the field number.
