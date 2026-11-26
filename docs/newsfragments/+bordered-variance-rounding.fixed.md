The bordered variance certificate is rigorous where rounding hid error. The
condition floor is stored rounded up. The Gram, symmetry, eigen and QR
residual bounds add a gamma times the sum of absolute values of the terms to
the computed norm, so a sum that cancels to zero still carries a positive
bound. The `eps_K` margin counts the operations of the norm of the factor and
adds the rounding of the factor's own entries. The noise report scales by the
outward enclosure of `y_scale^2`, in the units of `gpr_model_get_sigma2`, a
scaled bound beyond binary64 is `+inf` instead of NaN, an underflowed outward
product no longer reports a lower bound below zero, and rounding a NaN or a
double-double with a non-finite limb to binary64 raises an error. The design
variance forms its cross covariance in the working type.
