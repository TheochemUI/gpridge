The noise floor report (`tryBorderedNoiseReport`,
`gpr_model_get_noise_floor_report`) rejects an output scale that cannot
convert training units to `gpr_model_get_sigma2` units: one that is not
finite and positive, or whose square overflows or falls below the normal
binary64 range. It used to fall back to a scale of 1 there and return the
training-unit noise, floor and certificate gap as physical values. The C API
returns `GPR_ERR_INVALID_ARG` for it. A scale of exactly 1, disabled output
normalization, is still reported in the training units, which then coincide
with the physical ones.
