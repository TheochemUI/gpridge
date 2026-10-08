For training sets with energy and all Cartesian derivatives, distributed
Cholesky likelihood fits assemble inverse-distance kernel blocks on the ranks
that own them. The fit stores those blocks without replicating the full
covariance matrix. The blocks include the kernel nugget, likelihood noise and
numerical jitter; the constant covariance enters through a rank-one update.
