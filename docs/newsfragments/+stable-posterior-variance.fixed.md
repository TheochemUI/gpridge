Added opt-in `--stable-posterior-variance` support so posterior energy,
derivative, and directional variances can use bordered Cholesky pivots or
nonnegative stable-basis eigenmode sums with a local rounding floor that does
not grow with the number of training observations. Default behaviour is
unchanged when the flag is not enabled.
