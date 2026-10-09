`gprn` and `gprd` can select Scheme II matrix products during Cholesky and HS-SVD training
with `--training-product-library`. The GEMMul8 adapter keeps binary64 inputs
and outputs, reuses device buffers, and limits its modular workspace.
