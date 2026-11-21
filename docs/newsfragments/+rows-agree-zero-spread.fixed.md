Unbounded evidence no longer turns `gpr_model_rows_agree_checked` (and the
Python, R, Julia, Rust and Fortran `rows_agree`) unmeasurable. An error above
a zero posterior standard deviation, an error whose squared ratio to its
spread overflows, or a running total that overflows makes the total `+inf`;
the next call used to refuse that total and report `GPR_ROWS_UNMEASURABLE`
(an `InvalidArgumentError` in Python) on every later call until a refit. An
infinite total is now a valid budget: the rows stay `GPR_ROWS_CONTRADICTED`
with a total of `+inf` until a fit resets it. The Python core `rows_agree`
accepts an `evidence_spent` of `+inf` and refuses only a NaN or negative one.
A finite force error too large for its norm to be finite now contradicts the
posterior with a total of `+inf` instead of making the rows unmeasurable.
