Define `GPR_HAVE_OPENBLAS` when statically linking `libopenblas.a` (in-process
UMA/metatomic builds) so `configureLinalgThreads` clamps the hidden OpenBLAS
worker pool to one thread instead of spinning against `libgomp`. Also default
`GOMP_SPINCOUNT=0` and `OMP_WAIT_POLICY=PASSIVE` before dynamically loading
engine plugins, and clamp an engine's `RTLD_LOCAL` OpenBLAS pool when `libgomp`
was already loaded without passive waiting.
