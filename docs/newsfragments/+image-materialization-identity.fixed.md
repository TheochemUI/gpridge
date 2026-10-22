Per-image GP materialization uses the same exact hyperparameter identity as
the global model. Matching infinite log parameters retain a valid cache,
while every finite parameter change and every NaN invalidate reuse.
