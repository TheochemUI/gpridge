Cholesky likelihood fits assemble the inverse-distance kernel blocks owned by
each ScaLAPACK or SLATE process. This avoids replicating the full covariance
matrix during assembly. The blocks include the kernel nugget, likelihood noise,
and numerical jitter; the constant covariance enters through a rank-one update.
