Both band optimizers use rgmin's L-BFGS pair store and curvature checks.
A nonfinite block stays visible to the full-pair check. A length mismatch
returns the fallback inverse scale without reading past either input.
