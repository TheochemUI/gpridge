SLATE host tasks use the configured numerical thread budget, bounded by CPU affinity. Each task keeps one BLAS worker to avoid nested oversubscription.

Cholesky inversion uses zero lookahead so panel broadcasts follow dependency order.
