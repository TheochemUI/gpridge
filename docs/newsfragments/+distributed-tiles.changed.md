Distributed Cholesky solves, inverse products and incremental updates use the same tile order on every process grid. Inverse operations reuse the stored factor and avoid a full copy of it.
